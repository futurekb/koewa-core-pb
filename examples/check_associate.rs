//! 連想（#105 Stage 2）を、本物の LLM（Ollama）と ruri-v3-30m で確かめる。GPU は Ollama が使う（koewa は使わない）。
//!
//! テストセット（examples/data/associate_eval.json。人工の会話）で、連想なし（ベクトルだけ）と連想ありを比べる:
//!   cargo run --release --example check_associate -- eval <ruri-v3-30m のフォルダ> <新しく作る DB> <Ollama のモデル> [テストセット]
//! 実データ（DB は書き換えるので必ず写しを渡す）で、新しい方から n 往復の概念を取り出して、問いごとの連想を出す:
//!   cargo run --release --example check_associate -- real <ruri-v3-30m のフォルダ> <DB の写し> <声> <Ollama のモデル> <n> "問い1" ...
//! 語彙の成長（#105 Stage 4）: 実データの写しで n 往復の概念を取り出し、文字起こしに足す語・呼び方・口癖を出す:
//!   cargo run --release --example check_associate -- vocab <DB の写し> <声> <Ollama のモデル> <n>

use anyhow::{Context, Result, bail};
use koewa_core::llm::chat::ChatRequest;
use koewa_core::llm::concepts::{CONCEPT_BATCH_TURNS, CONCEPTS_MAX_TOKENS, KNOWN_SHOWN_MAX, concepts_messages, parse_concepts, turn_is_readable};
use koewa_core::llm::http::CancelToken;
use koewa_core::llm::memory::{JSON_TEMPERATURE, Turn, parse_json_object};
use koewa_core::llm::ollama::OllamaClient;
use koewa_core::llm::prompt::Recalled;
use koewa_core::recall::embed::Embedder;
use koewa_core::recall::{Recall, RecallConfig};
use koewa_core::storage::Store;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const OLLAMA_URL: &str = "http://127.0.0.1:11434";
const AI_NAME: &str = "ひより";
const EVAL_VOICE: &str = "eval";
/// テストセットの最初の往復の日時（2026-03-01 09:00 JST）。1 往復ごとに 1 日ずらす
const EVAL_START: f64 = 1_772_323_200.0;
const DAY: f64 = 86_400.0;

#[derive(Deserialize)]
struct EvalSet {
    exchanges: Vec<(String, String)>,
    queries: Vec<EvalQuery>,
}

#[derive(Deserialize)]
struct EvalQuery {
    text: String,
    expect: Vec<usize>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("eval") if args.len() >= 4 => {
            let data = args.get(4).map_or("examples/data/associate_eval.json", String::as_str);
            eval(Path::new(&args[1]), Path::new(&args[2]), &args[3], Path::new(data))
        }
        Some("real") if args.len() >= 6 => {
            let n: usize = args[5].parse().context("n は数")?;
            real(Path::new(&args[1]), Path::new(&args[2]), &args[3], &args[4], n, &args[6..])
        }
        Some("vocab") if args.len() >= 5 => {
            let n: usize = args[4].parse().context("n は数")?;
            vocab(Path::new(&args[1]), &args[2], &args[3], n)
        }
        _ => bail!("usage: check_associate vocab <db copy> <voice> <ollama model> <n> | eval <embedding_dir> <new db> <ollama model> [data] | real <embedding_dir> <db copy> <voice> <ollama model> <n> <query>..."),
    }
}

/// 新しい方から max_turns 往復まで、アプリと同じ手順で概念を取り出す（AI と相手の名前は DB の人格から。無ければ AI_NAME）
fn extract(store: &mut Store, voice: &str, model: &str, max_turns: usize) -> Result<()> {
    let backend = OllamaClient::new(OLLAMA_URL)?;
    let profile = store.profile(voice)?.unwrap_or_default();
    let ai_name = if profile.ai_name.is_empty() { AI_NAME.to_string() } else { profile.ai_name.clone() };
    let exclude = [ai_name.as_str(), profile.user_name.as_str(), profile.user_call.as_str()];
    let mut done = 0;
    let mut secs = Vec::new();
    while done < max_turns {
        let pending = store.pending_concept_turns(voice, CONCEPT_BATCH_TURNS.min(max_turns - done))?;
        if pending.is_empty() {
            break;
        }
        let ids: Vec<i64> = pending.iter().map(|(id, _)| *id).collect();
        done += ids.len();
        let turns: Vec<(i64, Turn)> = pending.into_iter().filter(|(_, t)| turn_is_readable(t)).collect();
        let hint: String = turns.iter().map(|(_, t)| format!("{}\n{}\n", t.user, t.reply)).collect();
        let known = store.known_concepts(voice, &hint, KNOWN_SHOWN_MAX)?;
        let plain: Vec<Turn> = turns.iter().map(|(_, t)| t.clone()).collect();
        let messages = concepts_messages(&known, &plain, &ai_name);
        let t = Instant::now();
        let req = ChatRequest { model, messages: &messages, max_tokens: CONCEPTS_MAX_TOKENS, temperature: JSON_TEMPERATURE, repeat_penalty: None, json: true, slot: None, stop: &[] };
        let out = backend.stream_chat(&req, &CancelToken::new(), &mut |_| Ok(()))?;
        secs.push(t.elapsed().as_secs_f64());
        let x = match parse_json_object(&out.text) {
            Ok(r) => parse_concepts(&r, &turns, &known, &exclude, &std::collections::HashMap::new()),
            Err(e) => {
                println!("  答えを読めない: {e:#}");
                Default::default()
            }
        };
        let saved = store.save_concepts(voice, &x, &ids)?;
        println!(
            "取り出し: {} 往復 → 概念 {} 個（新しく {}・まとめた {}）・関係 {} 本（{:.1} 秒・出力 {} トークン）",
            ids.len(),
            x.concepts.len(),
            saved.added,
            saved.merged,
            saved.relations,
            secs.last().copied().unwrap_or_default(),
            out.eval_count
        );
    }
    if !secs.is_empty() {
        let mean = secs.iter().sum::<f64>() / secs.len() as f64;
        println!("取り出し: {done} 往復・{} 回・1 回平均 {mean:.1} 秒", secs.len());
    }
    Ok(())
}

/// ベクトルの埋め戻しを終える
fn backfill(cfg: &RecallConfig) -> Result<()> {
    let model_id = Embedder::load(&cfg.embedding_dir)?.model_id;
    let recall = Recall::spawn(cfg.clone())?;
    recall.set_may_index(true);
    let store = Store::open(&cfg.db_path)?;
    let t = Instant::now();
    while !store.pending_embeddings(&model_id, &cfg.voice, 1)?.is_empty() {
        std::thread::sleep(Duration::from_millis(500));
    }
    // 最後の探し直しで索引に入るのを待つ
    std::thread::sleep(Duration::from_secs(6));
    println!("埋め戻し: {:.0} 秒", t.elapsed().as_secs_f64());
    Ok(())
}

/// 1 つの問いを、新しく立てた思い出しのスレッドで（連想の間隔の数え方を問いごとに初めからにする）
fn ask(cfg: &RecallConfig, q: &str) -> Result<(Option<Recalled>, f64)> {
    let mut recall = Recall::spawn(cfg.clone())?;
    let started = Instant::now();
    loop {
        let t = Instant::now();
        if let Some(r) = recall.wait(q, 0, Duration::from_millis(1_000)) {
            return Ok((Some(r), t.elapsed().as_secs_f64() * 1e3));
        }
        if started.elapsed() > Duration::from_secs(30) {
            return Ok((None, 0.0));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn eval(embedding_dir: &Path, db: &Path, model: &str, data: &Path) -> Result<()> {
    if db.exists() {
        bail!("{} はもうある（新しく作る DB のパスを渡す）", db.display());
    }
    let set: EvalSet = serde_json::from_str(&std::fs::read_to_string(data)?)?;
    let mut store = Store::open(db)?;
    for (i, (u, r)) in set.exchanges.iter().enumerate() {
        store.add_exchange(EVAL_VOICE, u, r, EVAL_START + i as f64 * DAY)?;
    }
    extract(&mut store, EVAL_VOICE, model, usize::MAX)?;
    let g = store.concept_graph(EVAL_VOICE)?;
    let name = |id: i64| g.concepts.iter().find(|c| c.id == id).map_or("?".to_string(), |c| c.name.clone());
    println!("概念: {}", g.concepts.iter().map(|c| format!("{}{}", c.name, if c.merged_into.is_some() { "（まとめた）" } else { "" })).collect::<Vec<_>>().join("、"));
    for r in g.relations.iter().filter(|r| r.kind != "co") {
        println!("  関係: {} -{}-> {}（{:.2}）", name(r.src), r.kind, name(r.dst), r.weight);
    }
    let base = |associate: bool| RecallConfig {
        embedding_dir: embedding_dir.to_path_buf(),
        db_path: PathBuf::from(db),
        voice: EVAL_VOICE.into(),
        recall_exchanges: 2,
        min_score: 0.5,
        associate,
    };
    backfill(&base(false))?;
    let number = |user: &str| set.exchanges.iter().position(|(u, _)| u == user).map_or(0, |i| i + 1);
    for associate in [false, true] {
        println!("\n== 連想{} ==", if associate { "あり" } else { "なし（ベクトルだけ）" });
        let (mut hit, mut want, mut right, mut wrong, mut quiet_ok, mut quiet) = (0, 0, 0, 0, 0, 0);
        let mut ms = Vec::new();
        for q in &set.queries {
            let (r, took) = ask(&base(associate), &q.text)?;
            let r = r.context("思い出しが答えない")?;
            ms.push(took);
            let got: Vec<(usize, Option<String>)> = r.episodes.iter().map(|e| (number(&e.user), e.via.clone())).collect();
            let ok = got.iter().filter(|(n, _)| q.expect.contains(n)).count();
            let ng = got.len() - ok;
            if q.expect.is_empty() {
                quiet += 1;
                quiet_ok += usize::from(got.is_empty() && r.associations.is_empty());
            } else {
                want += 1;
                hit += usize::from(ok > 0);
            }
            (right, wrong) = (right + ok, wrong + ng);
            let shown: Vec<String> = got.iter().map(|(n, via)| format!("{n}{}", via.as_ref().map(|v| format!("（{v}）")).unwrap_or_default())).collect();
            println!(
                "「{}」 → 往復 [{}]（正しい {ok}・違う {ng}）・つながり {:?}・{took:.1} ms",
                q.text,
                shown.join(", "),
                r.associations
            );
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "思い出せた問い {hit}/{want}・添えた往復のうち正しい {right}/{}・関係の無い問いで何も添えなかった {quiet_ok}/{quiet}・問いの時間 中央値 {:.1} ms",
            right + wrong,
            ms.get(ms.len() / 2).copied().unwrap_or_default()
        );
    }
    Ok(())
}

/// 語彙の成長: 取り出したあとの、文字起こしに足す語・呼び方・口癖と、読み出しの時間（起動のときに 1 回）
fn vocab(db: &Path, voice: &str, model: &str, n: usize) -> Result<()> {
    let mut store = Store::open(db)?;
    extract(&mut store, voice, model, n)?;
    let t = Instant::now();
    let hot = store.learned_hotwords(voice, koewa_core::stt::hotwords::LEARNED_MAX)?;
    let hot_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let v = store.vocabulary(voice)?;
    let vocab_ms = t.elapsed().as_secs_f64() * 1e3;
    let (all, added) = koewa_core::stt::hotwords::with_learned("", &hot);
    println!("文字起こしに足す語 {} 語（{} 文字・{hot_ms:.1} ms）: {all}", added.len(), all.chars().count());
    println!("呼び方 {} 個・口癖 {} 個・言い直された聞き違い {} 個（{vocab_ms:.1} ms）", v.terms.len(), v.phrases.len(), v.corrections.len());
    for t in &v.terms {
        println!("  呼び方: {}（{}）→「{}」", t.name, t.others.join("・"), t.said);
    }
    println!("  口癖: {}", v.phrases.join("・"));
    Ok(())
}

fn real(embedding_dir: &Path, db: &Path, voice: &str, model: &str, n: usize, queries: &[String]) -> Result<()> {
    let mut store = Store::open(db)?;
    extract(&mut store, voice, model, n)?;
    let g = store.concept_graph(voice)?;
    println!("概念 {} 個・関係 {} 本・出てきた所 {} 件", g.concepts.len(), g.relations.len(), g.mentions.len());
    let cfg = RecallConfig { embedding_dir: embedding_dir.to_path_buf(), db_path: db.to_path_buf(), voice: voice.into(), recall_exchanges: 2, min_score: 0.5, associate: true };
    backfill(&cfg)?;
    for q in queries {
        let (r, took) = ask(&cfg, q)?;
        println!("\n問い「{q}」（{took:.1} ms）");
        let Some(r) = r else {
            println!("  （思い出せなかった）");
            continue;
        };
        for f in r.facts_ranked.iter().take(4) {
            println!("  facts: {f}");
        }
        for e in &r.episodes {
            println!("  往復{}: {} 相手「{}」", e.via.as_ref().map(|v| format!("（{v}）")).unwrap_or_default(), e.date, e.user);
        }
        for c in &r.associations {
            println!("  つながり: {c}");
        }
    }
    Ok(())
}
