//! 記憶の強さと薄れ方（#105 Stage 3）を、実データの写しと ruri-v3-30m で確かめる。LLM は使わない。
//!
//! DB は書き換えるので必ず写しを渡す。版 6 に移したあと、facts の覚えた時を age_days 日前にずらして（時間がたったことにして）、
//! 普段の候補に残る数・薄れた数と、問いごとに「うろ覚え」で戻ってくる記憶・昔のあらすじを出す:
//!   cargo run --release --example check_strength -- <ruri-v3-30m のフォルダ> <DB の写し> <声> <age_days> "問い1" ...

use anyhow::{Context, Result, bail};
use koewa_core::llm::forgetting::VIVID_MIN;
use koewa_core::recall::embed::Embedder;
use koewa_core::recall::{Recall, RecallConfig};
use koewa_core::storage::{Store, now_secs};
use std::path::Path;
use std::time::{Duration, Instant};

/// 問いの答えを待つ長さ（モデルと索引を読むまで）
const ASK_TIMEOUT: Duration = Duration::from_secs(30);

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        bail!("usage: check_strength <embedding_dir> <db copy> <voice> <age_days> <query>...");
    }
    let (dir, db, voice) = (Path::new(&args[0]), Path::new(&args[1]), args[2].as_str());
    let age: f64 = args[3].parse().context("age_days は数")?;
    let t = Instant::now();
    let store = Store::open(db)?;
    println!("版 6 へ移した（{:.0} ms）", t.elapsed().as_secs_f64() * 1e3);
    let before = store.voice_fact_strengths(voice, now_secs())?;
    println!("facts {} 件・章 {:?}", before.len(), store.summary_chapters(voice)?);
    drop(store);
    {
        let c = rusqlite::Connection::open(db)?;
        c.execute("UPDATE facts SET learned_at = learned_at - ?1", [age * 86_400.0])?;
    }
    let store = Store::open(db)?;
    let now = now_secs();
    let all = store.voice_fact_strengths(voice, now)?;
    let faded = all.iter().filter(|(_, r)| *r < VIVID_MIN).count();
    println!("{age} 日たったことにすると: はっきり {} 件・うろ覚え {faded} 件（普段の候補は {} 件）", all.len() - faded, store.memory(voice)?.facts.len());
    let cfg = RecallConfig { embedding_dir: dir.to_path_buf(), db_path: db.to_path_buf(), voice: voice.into(), recall_exchanges: 2, min_score: 0.5, associate: true };
    backfill(&cfg)?;
    for q in &args[4..] {
        let mut recall = Recall::spawn(cfg.clone())?;
        let started = Instant::now();
        let r = loop {
            if let Some(r) = recall.wait(q, 0, Duration::from_millis(1_000)) {
                break Some(r);
            }
            if started.elapsed() > ASK_TIMEOUT {
                break None;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        println!("\n問い「{q}」");
        let Some(r) = r else {
            println!("  （思い出せなかった）");
            continue;
        };
        for f in r.facts_ranked.iter().take(3) {
            println!("  facts: {f}");
        }
        for f in &r.faded {
            println!("  うろ覚え: {f}");
        }
        for c in &r.chapters {
            println!("  章: {c}");
        }
    }
    Ok(())
}

/// まだベクトルの無い記憶（あらすじの章を含む）を埋め戻す
fn backfill(cfg: &RecallConfig) -> Result<()> {
    let model_id = Embedder::load(&cfg.embedding_dir)?.model_id;
    let recall = Recall::spawn(cfg.clone())?;
    recall.set_may_index(true);
    let store = Store::open(&cfg.db_path)?;
    let t = Instant::now();
    while !store.pending_embeddings(&model_id, &cfg.voice, 1)?.is_empty() {
        std::thread::sleep(Duration::from_millis(500));
    }
    std::thread::sleep(Duration::from_secs(6));
    println!("埋め戻し: {:.0} 秒", t.elapsed().as_secs_f64());
    Ok(())
}
