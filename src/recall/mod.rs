//! 記憶の思い出し（意味の近さ。#105 Stage 1）。facts と昔の往復をベクトルにして、相手の発言に近いものを探す。
//!
//! - 専用のスレッドで動く（crossbeam。tokio は入れない）。ベクトル化は CPU の 1 スレッド（embed.rs）。GPU は使わない。
//! - 問いは返答の依頼より先に頼み（begin）、依頼を作るときに受け取る（wait）。間に合わなければ従来の思い出し方（select_facts）にする。
//! - まだベクトルの無い記憶の埋め戻しは、会話が止まっている間（set_may_index）だけ、1 件ずつする。相手が話し始めたら次の 1 件で止まる。
//! - ベクトルは SQLite の embeddings 表に置く派生データ（正本は facts・exchanges）。秘密らしい往復はベクトルにせず、思い出しもしない。
//! - associate なら、概念と関係のネットワーク（graph.rs。#105 Stage 2）もメモリに載せ、発言の概念から連想をたどる。
//!   連想した昔の往復と、つながり（「桜 → 母 → 静岡」）は ASSOC_GAP 回に 1 回までしか添えない（毎回話を飛ばさない）。
//! - 薄れた facts（忘却曲線。#105 Stage 3）は、意味か連想がはっきり近いときだけ「うろ覚え」で返す。
//!   あらすじの章（summary_entries）もベクトルにして、いまのあらすじから溢れた昔の話を思い出す。

pub mod embed;
pub mod graph;
pub mod index;

use crate::llm::forgetting::{VIVID_MIN, period_label};
use crate::llm::memory::{fact_date, looks_secret};
use crate::llm::prompt::{Episode, Recalled, is_stage_mark};
use crate::storage::{PendingItem, Store, now_secs};
use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use embed::{DOC_PREFIX, Embedder, QUERY_PREFIX};
use graph::Graph;
use index::{BruteForce, ItemKey, ItemKind, VectorIndex};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// 埋め戻しをしてよくなるまで待つ間隔
const IDLE_POLL: Duration = Duration::from_millis(200);
/// まだベクトルの無い記憶を探し直す間隔
const SCAN_EVERY: Duration = Duration::from_secs(5);
/// 1 回の探し直しで取ってくる数
const SCAN_BATCH: usize = 64;
/// 問いに近い facts を何件まで並べて返すか（select_facts の枠 12 件より多めに）
const FACTS_RANKED_MAX: usize = 24;
/// 関係しそうな facts とみなす類似度（中心化した cos）の下限。これ未満なら、select_facts で一致が無いときと同じく新しい順で埋める。
/// 作ったテストセットで、正解の facts は下から 1 割でも 0.25 だった（#105）
const FACTS_MIN_SCORE: f32 = 0.2;
/// ネットワークが変わったかを見る間隔
const GRAPH_CHECK_EVERY: Duration = Duration::from_secs(2);
/// 意味の近さで思い出した往復に出てくる概念に与える活性（発言に出てきた概念は 1）
const SEED_FROM_VECTOR: f32 = 0.5;
/// 連想した往復を添える点の下限（入口の概念 1 つ・出てくる往復 1 件で 1.0。1 段先の強い関係でおよそ 0.2〜0.4）
const ASSOC_ITEM_MIN: f32 = 0.2;
/// つながりを添える活性の下限と、添える数
const CHAIN_MIN: f32 = 0.15;
const CHAINS_MAX: usize = 2;
/// 連想を添えたら、次の ASSOC_GAP - 1 回の問いには添えない
const ASSOC_GAP: usize = 3;
/// 連想から並べる facts の上限（よく出る概念の facts が、意味の近い facts を押し出さないように）
const ASSOC_FACTS_MAX: usize = 3;
/// 同じ往復を続けて連想しないよう覚えておく数
const RECENT_ASSOC_MAX: usize = 8;
/// 連想で添える往復の、相手の発言の長さの下限（文字）。「そうそう。」のような相づちだけの往復は、添えても話の手掛かりにならない
const ASSOC_USER_MIN_CHARS: usize = 8;
/// 薄れた facts を「うろ覚え」で思い出す、意味の近さの下限（はっきりした facts の FACTS_MIN_SCORE より高い。Stage 3）
const FADED_MIN_SCORE: f32 = 0.4;
/// 薄れた facts を連想で思い出す、連想の点の下限（ASSOC_ITEM_MIN より高い）
const FADED_ASSOC_MIN: f32 = 0.5;
/// 1 回に思い出す薄れた facts の数
const FADED_MAX: usize = 1;
/// 昔のあらすじの章を思い出す、意味の近さの下限と数
const CHAPTER_MIN_SCORE: f32 = 0.35;
const CHAPTERS_MAX: usize = 1;

/// recall の設定
#[derive(Debug, Clone)]
pub struct RecallConfig {
    pub embedding_dir: PathBuf,
    pub db_path: PathBuf,
    pub voice: String,
    /// 思い出して返す昔の往復の上限
    pub recall_exchanges: usize,
    /// 昔の往復を思い出す類似度の下限
    pub min_score: f32,
    /// 概念と関係のネットワークで連想する（#105 Stage 2）
    pub associate: bool,
}

enum Job {
    Query { ticket: u64, text: String, exclude_recent: usize },
}

struct Answer {
    ticket: u64,
    recalled: Option<Recalled>,
}

/// 会話のスレッドから使う口
pub struct Recall {
    tx: Sender<Job>,
    rx: Receiver<Answer>,
    may_index: Arc<AtomicBool>,
    /// モデルと索引を読み終えた（それまでは頼まず、待たない）
    ready: Arc<AtomicBool>,
    /// スレッドが止まった（もう頼まない）
    dead: bool,
    next_ticket: u64,
    /// 頼んで、まだ受け取っていない問い（チケット・問い・除いた新しい往復の数）
    asked: Option<(u64, String, usize)>,
}

impl Recall {
    /// スレッドを立てる（モデルと DB はスレッドの中で読む。読めなければログに出して、問いには何も返さない）
    pub fn spawn(cfg: RecallConfig) -> Result<Self> {
        let (tx, job_rx) = crossbeam_channel::unbounded();
        let (answer_tx, rx) = crossbeam_channel::unbounded();
        let may_index = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(AtomicBool::new(false));
        let (flag, ready_flag) = (may_index.clone(), ready.clone());
        std::thread::Builder::new()
            .name("recall".into())
            .spawn(move || {
                if let Err(e) = run(cfg, job_rx, answer_tx, flag, ready_flag) {
                    tracing::error!("記憶の思い出し（ベクトル）が止まった: {e:#}");
                }
            })
            .context("思い出しのスレッドを立てられない")?;
        Ok(Self { tx, rx, may_index, ready, dead: false, next_ticket: 0, asked: None })
    }

    /// 埋め戻しをしてよいか（会話が止まっている間だけ true にする）
    pub fn set_may_index(&self, on: bool) {
        self.may_index.store(on, Ordering::Relaxed);
    }

    /// 問いを頼む（返答の依頼を作る前に。exclude_recent: 履歴の窓に入っている新しい往復の数。思い出しから除く）
    pub fn begin(&mut self, text: &str, exclude_recent: usize) {
        if self.dead || !self.ready.load(Ordering::Acquire) {
            return;
        }
        self.next_ticket += 1;
        let ticket = self.next_ticket;
        if self.tx.send(Job::Query { ticket, text: text.to_string(), exclude_recent }).is_ok() {
            self.asked = Some((ticket, text.to_string(), exclude_recent));
        }
    }

    /// text の問いの答えを、timeout まで待って受け取る。頼んでいなければ今頼む。間に合わない・失敗したら None
    pub fn wait(&mut self, text: &str, exclude_recent: usize, timeout: Duration) -> Option<Recalled> {
        if self.dead || !self.ready.load(Ordering::Acquire) {
            return None;
        }
        // 頼んだ後に履歴の窓が動いた（前の返答が履歴に入った・取り消された）ら、除く数を合わせて頼み直す
        if self.asked.as_ref().is_none_or(|(_, t, e)| t != text || *e != exclude_recent) {
            self.begin(text, exclude_recent);
        }
        let (ticket, _, _) = self.asked.take()?;
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(a) if a.ticket == ticket => return a.recalled,
                Ok(_) => continue, // 前の問いの答え（もう要らない）
                Err(RecvTimeoutError::Disconnected) => {
                    tracing::warn!("思い出しのスレッドが止まっている（従来の思い出し方にする）");
                    self.dead = true;
                    return None;
                }
                Err(RecvTimeoutError::Timeout) => {
                    tracing::info!("思い出しが {} ms に間に合わなかった（従来の思い出し方にする）", timeout.as_millis());
                    return None;
                }
            }
        }
    }
}

/// スレッドの中身
struct Worker {
    cfg: RecallConfig,
    store: Store,
    embedder: Embedder,
    index: BruteForce,
    pending: Vec<PendingItem>,
    scanned_at: Option<Instant>,
    /// 前の探し直しで取り切れなかった（まだ残っている）。それなら待たずに探し直す
    more: bool,
    /// まとめての埋め戻し（1 回の探し直しで取り切れなかったとき）: 数えた件数と始めた時刻。始めと終わりだけログに出す
    backfill: Option<(usize, Instant)>,
    /// ベクトルにできなかった記憶（この起動の間は飛ばす。同じものが先頭に来て、ほかが進まなくなるので）
    failed: HashSet<ItemKey>,
    /// facts の文 → ベクトル（記憶の整理は facts を消して入れ直し、id が変わる。同じ文なら計算し直さない）
    fact_cache: HashMap<String, Vec<f32>>,
    /// 概念と関係のネットワーク（associate のときだけ読む）
    graph: Graph,
    /// 読んだときのネットワークの印（Store::concept_rev）と、最後に見た時刻
    graph_rev: Option<(i64, i64, i64, i64)>,
    graph_checked: Option<Instant>,
    /// 最後に連想を添えてからの問いの数
    since_assoc: usize,
    /// 最近連想した往復
    recent_assoc: VecDeque<i64>,
}

fn run(cfg: RecallConfig, jobs: Receiver<Job>, answers: Sender<Answer>, may_index: Arc<AtomicBool>, ready: Arc<AtomicBool>) -> Result<()> {
    let t = Instant::now();
    let embedder = Embedder::load(&cfg.embedding_dir).with_context(|| format!("{} のモデルを読めない", cfg.embedding_dir.display()))?;
    let store = Store::open(&cfg.db_path)?;
    let mut w = Worker {
        cfg,
        store,
        embedder,
        index: BruteForce::default(),
        pending: Vec::new(),
        scanned_at: None,
        more: false,
        backfill: None,
        failed: HashSet::new(),
        fact_cache: HashMap::new(),
        graph: Graph::default(),
        graph_rev: None,
        graph_checked: None,
        since_assoc: ASSOC_GAP,
        recent_assoc: VecDeque::new(),
    };
    w.reload_index()?;
    w.refresh_graph()?;
    tracing::info!("思い出し（ベクトル）の準備ができた: {}・{} 件（{:.0} ms）", w.embedder.model_id, w.index.len(), t.elapsed().as_secs_f64() * 1e3);
    ready.store(true, Ordering::Release);
    loop {
        let idle = may_index.load(Ordering::Relaxed);
        let wait = if idle && w.has_work() { Duration::ZERO } else { IDLE_POLL };
        match jobs.recv_timeout(wait) {
            Ok(Job::Query { mut ticket, mut text, mut exclude_recent }) => {
                // 溜まった問いは一番新しいものだけ答える（前のターンの問いは、もう待たれていない）
                while let Ok(Job::Query { ticket: t, text: x, exclude_recent: e }) = jobs.try_recv() {
                    (ticket, text, exclude_recent) = (t, x, e);
                }
                let recalled = match w.query(&text, exclude_recent) {
                    Ok(r) => Some(r),
                    Err(e) => {
                        tracing::warn!("思い出せなかった: {e:#}");
                        None
                    }
                };
                if answers.send(Answer { ticket, recalled }).is_err() {
                    return Ok(());
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => {
                if w.graph_checked.is_none_or(|t| t.elapsed() >= GRAPH_CHECK_EVERY)
                    && let Err(e) = w.refresh_graph()
                {
                    tracing::warn!("連想のネットワークを読めなかった: {e:#}");
                }
                if may_index.load(Ordering::Relaxed)
                    && let Err(e) = w.index_one()
                {
                    tracing::warn!("記憶をベクトルにできなかった: {e:#}");
                }
            }
        }
    }
}

impl Worker {
    /// 埋め戻すものがある（か、探し直す頃）
    fn has_work(&self) -> bool {
        !self.pending.is_empty() || self.more || self.scanned_at.is_none_or(|t| t.elapsed() >= SCAN_EVERY)
    }

    /// DB のベクトルで索引を作り直す（facts の文 → ベクトルも覚え直す）
    fn reload_index(&mut self) -> Result<()> {
        self.index = BruteForce::default();
        let rows = self.store.embeddings(&self.embedder.model_id, &self.cfg.voice)?;
        let fact_ids: Vec<i64> = rows.iter().filter(|(k, _)| k.0 == ItemKind::Fact).map(|(k, _)| k.1).collect();
        let texts: HashMap<i64, String> = self.store.fact_texts(&fact_ids)?.into_iter().collect();
        for (key, v) in rows {
            if let Some(t) = texts.get(&key.1).filter(|_| key.0 == ItemKind::Fact) {
                self.fact_cache.insert(t.clone(), v.clone());
            }
            self.index.insert(key, v);
        }
        Ok(())
    }

    /// ネットワークか facts が変わっていたら読み直す（associate でなければ何もしない）
    fn refresh_graph(&mut self) -> Result<()> {
        if !self.cfg.associate {
            return Ok(());
        }
        self.graph_checked = Some(Instant::now());
        let rev = self.store.concept_rev()?;
        if self.graph_rev == Some(rev) {
            return Ok(());
        }
        let t = Instant::now();
        let mut rows = self.store.concept_graph(&self.cfg.voice)?;
        // 訂正された聞き違いの概念は、連想に使わない（消さない。確かめられたら、次の読み直しで戻る）
        let pairs = self.store.misheard_pairs(&self.cfg.voice)?;
        let misheard: Vec<String> = pairs.iter().map(|(w, _)| w.clone()).collect();
        let dropped = rows.drop_forms(&misheard);
        if dropped > 0 {
            tracing::info!("聞き違いと訂正された概念 {dropped} 個を連想に使わない");
        }
        // 同じ聞き違いがまた起きても、言い直した語の概念から連想する（#105 Stage 4）
        let aliased = rows.alias_corrections(&pairs);
        if aliased > 0 {
            tracing::info!("聞き違いの言い方 {aliased} 個を、言い直した語の別名として連想に使う");
        }
        let facts = self.store.voice_facts(&self.cfg.voice)?;
        self.graph = Graph::build(&rows, &facts);
        self.graph_rev = Some(rev);
        tracing::info!("連想のネットワークを読んだ: 概念 {} 個・関係 {} 本・出てきた所 {} 件（{:.1} ms）", self.graph.len(), rows.relations.len(), rows.mentions.len(), t.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }

    /// まだベクトルの無い記憶を探し直す
    fn scan(&mut self) -> Result<()> {
        self.scanned_at = Some(Instant::now());
        let dropped = self.store.drop_stale_embeddings(&self.embedder.model_id)?;
        if dropped > 0 {
            // 消えた記憶（整理で入れ直した facts・消した往復・前のモデルのベクトル）を外す
            self.reload_index()?;
            tracing::info!("消えた記憶のベクトルを {dropped} 件外した");
        }
        let mut pending = self.store.pending_embeddings(&self.embedder.model_id, &self.cfg.voice, SCAN_BATCH + self.failed.len())?;
        self.more = pending.len() >= SCAN_BATCH + self.failed.len();
        pending.retain(|p| !self.failed.contains(&(p.kind, p.id)));
        for p in &pending {
            // 文が書き換わった（返答を聞こえた所までにした）ものは、古いベクトルで思い出さないよう先に外す
            self.index.remove((p.kind, p.id));
        }
        self.pending = pending;
        let n = self.pending.len();
        if n > 0 {
            // 取り切れないぶんは 64 件ずつ探し直すので、毎回ログに出すと同じ行が続く（2026-12-06 の会話で 15 行）
            match &mut self.backfill {
                Some((total, _)) => *total += n,
                None if self.more => {
                    tracing::info!("ベクトルにする記憶: {n} 件以上（会話が止まっている間に 1 件ずつ）");
                    self.backfill = Some((n, Instant::now()));
                }
                None => tracing::debug!("ベクトルにする記憶: {n} 件"),
            }
        } else {
            self.finish_backfill();
        }
        Ok(())
    }

    /// 1 件だけベクトルにする（無ければ探し直す）
    fn index_one(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            if self.more || self.scanned_at.is_none_or(|t| t.elapsed() >= SCAN_EVERY) {
                self.scan()?;
            }
            return Ok(());
        }
        let item = self.pending.remove(0);
        let key = (item.kind, item.id);
        let done = self.embed_item(&item);
        if done.is_err() {
            self.failed.insert(key);
        }
        if self.pending.is_empty() && !self.more {
            self.finish_backfill();
        }
        done
    }

    /// まとめての埋め戻しが終わった（最後の探し直しが 0 件のときも）
    fn finish_backfill(&mut self) {
        if let Some((total, since)) = self.backfill.take() {
            tracing::info!("記憶をベクトルにし終えた: {total} 件（{:.0} 秒）", since.elapsed().as_secs_f64());
        }
    }

    fn embed_item(&mut self, item: &PendingItem) -> Result<()> {
        let key = (item.kind, item.id);
        let model = self.embedder.model_id.clone();
        // 秘密らしいもの・舞台の印（koewa-suite から取り込んだ「（相手はしばらく黙っています）」など）は入れない
        let stage = item.kind == ItemKind::Exchange && item.text.lines().next().is_some_and(is_stage_mark);
        if looks_secret(&item.text) || stage {
            self.store.put_embedding(key, &model, None)?;
            self.index.remove(key);
            return Ok(());
        }
        let cached = (item.kind == ItemKind::Fact).then(|| self.fact_cache.get(&item.text).cloned()).flatten();
        let v = match cached {
            Some(v) => v,
            None => self.embedder.embed(DOC_PREFIX, &item.text)?,
        };
        // 計算している間に文が書き換わっていたら、書かずに次の探し直しで拾う（古い文のベクトルを済みにしない）
        if self.store.item_text(key)?.as_deref() != Some(item.text.as_str()) {
            return Ok(());
        }
        self.store.put_embedding(key, &model, Some(&v))?;
        if item.kind == ItemKind::Fact {
            self.fact_cache.insert(item.text.clone(), v.clone());
        }
        self.index.insert(key, v);
        Ok(())
    }

    /// 問いに近い facts（順に）と、昔の往復（下限以上・履歴の窓の外）
    fn query(&mut self, text: &str, exclude_recent: usize) -> Result<Recalled> {
        let t = Instant::now();
        let q = self.embedder.embed(QUERY_PREFIX, text)?;
        let embed_ms = t.elapsed().as_secs_f64() * 1e3;
        let mut facts = self.index.search(&q, ItemKind::Fact, FACTS_RANKED_MAX, &|_| false);
        let candidates: Vec<String> = facts.iter().take(6).map(|(id, s)| format!("{id}:{s:.3}")).collect();
        facts.retain(|(_, s)| *s >= FACTS_MIN_SCORE);
        let ids: Vec<i64> = facts.iter().map(|f| f.0).collect();
        let texts = self.store.fact_texts(&ids)?;
        let mut facts_ranked: Vec<String> = ids.iter().filter_map(|id| texts.iter().find(|(i, _)| i == id).map(|(_, t)| t.clone())).collect();
        let now = now_secs();
        let vivid = self.store.fact_vividness(&ids, now)?;
        // 薄れた facts は普段の候補（Memory.facts）に無い。意味がはっきり近いときだけ「うろ覚え」で出す
        let mut faded: Vec<String> = facts
            .iter()
            .filter(|(id, s)| *s >= FADED_MIN_SCORE && vivid.get(id).is_some_and(|r| *r < VIVID_MIN))
            .filter_map(|(id, _)| texts.iter().find(|(i, _)| i == id).map(|(_, t)| t.clone()))
            .take(FADED_MAX)
            .collect();
        let (chapters, chapter_scores) = self.chapters(&q)?;
        let mut episodes = Vec::new();
        let mut scores = Vec::new();
        let recent: HashSet<i64> = self.store.recent_exchange_ids(&self.cfg.voice, exclude_recent)?.into_iter().collect();
        let mut kept: Vec<i64> = Vec::new();
        if self.cfg.recall_exchanges > 0 {
            let found = self.index.search(&q, ItemKind::Exchange, self.cfg.recall_exchanges, &|id| recent.contains(&id));
            scores = found.iter().map(|(id, s)| format!("{id}:{s:.3}")).collect();
            kept = found.iter().filter(|(_, s)| *s >= self.cfg.min_score).map(|(id, _)| *id).collect();
            for x in self.store.exchanges_by_ids(&kept)? {
                if looks_secret(&format!("{}\n{}", x.user_text, x.reply)) {
                    continue;
                }
                episodes.push(Episode { date: fact_date(x.created_at), user: x.user_text, reply: x.reply, via: None });
            }
        }
        let mut associations = Vec::new();
        let mut assoc_log = String::new();
        if self.cfg.associate && !self.graph.is_empty() {
            let a = self.associate(text, &kept, &recent)?;
            facts_ranked = interleave(facts_ranked, a.facts);
            if faded.len() < FADED_MAX
                && let Some(f) = a.faded.filter(|f| !faded.contains(f))
            {
                faded.push(f);
            }
            if let Some(e) = a.episode {
                episodes.push(e);
            }
            associations = a.chains;
            assoc_log = a.log;
        }
        tracing::info!(
            "思い出し: 問いのベクトル化 {embed_ms:.1} ms・全体 {:.1} ms・facts 上位 {:?}（下限 {FACTS_MIN_SCORE}。残った {} 件）・往復の候補 [{}]（下限 {:.2}）・添える往復 {} 件・うろ覚え {} 件・昔のあらすじ {} 件 [{chapter_scores}]（下限 {CHAPTER_MIN_SCORE}）・索引 {} 件{assoc_log}",
            t.elapsed().as_secs_f64() * 1e3,
            candidates,
            facts.len(),
            scores.join(", "),
            self.cfg.min_score,
            episodes.len(),
            faded.len(),
            chapters.len(),
            self.index.len()
        );
        Ok(Recalled { facts_ranked, episodes, associations, faded, chapters })
    }

    /// 問いに近い、昔のあらすじの章の文（いまのあらすじに入っているものは除く）。「2026年10月ごろ: …」の形
    fn chapters(&self, q: &[f32]) -> Result<(Vec<String>, String)> {
        let found = self.index.search(q, ItemKind::Summary, CHAPTERS_MAX + 2, &|_| false);
        let log = found.iter().map(|(id, s)| format!("{id}:{s:.3}")).collect::<Vec<_>>().join(", ");
        let ids: Vec<i64> = found.iter().filter(|(_, s)| *s >= CHAPTER_MIN_SCORE).map(|(id, _)| *id).collect();
        if ids.is_empty() {
            return Ok((Vec::new(), log));
        }
        let live = self.store.live_summary(&self.cfg.voice)?;
        let rows = self.store.summary_entries(&ids)?;
        let lines = ids
            .iter()
            .filter_map(|id| rows.iter().find(|(i, _, _)| i == id))
            .filter(|(_, _, t)| !live.contains(t.as_str()) && !looks_secret(t))
            .take(CHAPTERS_MAX)
            .map(|(_, p, t)| format!("{}ごろのあらすじ: {t}", period_label(p)))
            .collect();
        Ok((lines, log))
    }

    /// 連想: 発言の概念と、思い出した往復の概念から流し、facts の並び・連想した往復 1 件・つながりを返す
    fn associate(&mut self, text: &str, kept: &[i64], recent: &HashSet<i64>) -> Result<Association> {
        let t = Instant::now();
        let said = self.graph.seeds_in(text);
        let mut seeds: Vec<(i64, f32)> = said.iter().map(|&c| (c, 1.0)).collect();
        for &id in kept {
            for &c in self.graph.concepts_of((ItemKind::Exchange, id)) {
                if !seeds.iter().any(|(s, _)| *s == c) {
                    seeds.push((c, SEED_FROM_VECTOR));
                }
            }
        }
        let act = self.graph.spread(&seeds);
        let fact_scores = self.graph.score_items(&act, ItemKind::Fact, &|_| false);
        let fact_ids: Vec<i64> = fact_scores.iter().take(ASSOC_FACTS_MAX).map(|s| s.id).collect();
        let texts = self.store.fact_texts(&fact_ids)?;
        let facts: Vec<String> = fact_ids.iter().filter_map(|id| texts.iter().find(|(i, _)| i == id).map(|(_, t)| t.clone())).collect();
        // 薄れた facts は、連想がはっきり強いときだけ（普段の候補に無いので、facts の並びに入れても出ない）
        let strong: Vec<i64> = fact_scores.iter().filter(|s| s.score >= FADED_ASSOC_MIN).map(|s| s.id).collect();
        let vivid = self.store.fact_vividness(&strong, now_secs())?;
        let faded_id = strong.iter().find(|id| vivid.get(id).is_some_and(|r| *r < VIVID_MIN));
        let faded = match faded_id {
            Some(id) => self.store.fact_texts(&[*id])?.pop().map(|(_, t)| t),
            None => None,
        };
        let offer = self.since_assoc + 1 >= ASSOC_GAP;
        let mut out = Association { facts, faded, ..Association::default() };
        let mut picked = None;
        if offer {
            let skip = |id: i64| recent.contains(&id) || kept.contains(&id) || self.recent_assoc.contains(&id);
            let ranked = self.graph.score_items(&act, ItemKind::Exchange, &skip);
            for s in ranked.iter().filter(|s| s.score >= ASSOC_ITEM_MIN).take(3) {
                let Some(x) = self.store.exchanges_by_ids(&[s.id])?.pop() else { continue };
                if x.user_text.chars().count() < ASSOC_USER_MIN_CHARS || looks_secret(&format!("{}\n{}", x.user_text, x.reply)) || is_stage_mark(&x.user_text) {
                    continue;
                }
                // 相手が言った概念そのものから来たときは添えない（言葉が同じで分かる）。それ以外は、どこから来たかを添える
                // （意味の近さで思い出した往復の概念から来たときは、その概念の名前だけになる）
                let via = (!said.contains(&s.via)).then(|| self.graph.path(&act, s.via).join(" → "));
                out.episode = Some(Episode { date: fact_date(x.created_at), user: x.user_text, reply: x.reply, via });
                picked = Some((s.id, s.score));
                break;
            }
            let mut far: Vec<(i64, f32)> = act.iter().filter(|(_, a)| a.hop > 0 && a.act >= CHAIN_MIN).map(|(id, a)| (*id, a.act)).collect();
            far.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            out.chains = far.iter().take(CHAINS_MAX).map(|(id, _)| self.graph.path(&act, *id).join(" → ")).collect();
        }
        if out.episode.is_some() || !out.chains.is_empty() {
            self.since_assoc = 0;
        } else {
            self.since_assoc += 1;
        }
        if let Some((id, _)) = picked {
            self.recent_assoc.push_back(id);
            if self.recent_assoc.len() > RECENT_ASSOC_MAX {
                self.recent_assoc.pop_front();
            }
        }
        let hops = act.values().filter(|a| a.hop > 0).count();
        out.log = format!(
            "・連想 {:.1} ms（入口 {} 個・広がった概念 {hops} 個・facts {} 件・往復 {}・つながり {} 本{}）",
            t.elapsed().as_secs_f64() * 1e3,
            seeds.len(),
            out.facts.len(),
            picked.map_or("なし".to_string(), |(id, s)| format!("{id}:{s:.2}")),
            out.chains.len(),
            if offer { "" } else { "。間を空けるので添えない" }
        );
        Ok(out)
    }
}

/// 連想の結果
#[derive(Default)]
struct Association {
    facts: Vec<String>,
    /// 連想がはっきり強かった、薄れた facts（1 件）
    faded: Option<String>,
    episode: Option<Episode>,
    chains: Vec<String>,
    log: String,
}

/// 意味の近さの順（a）と連想の順（b）を交互に並べる（重なりは先に出た方だけ）
fn interleave(a: Vec<String>, b: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let (mut a, mut b) = (a.into_iter(), b.into_iter());
    loop {
        let (x, y) = (a.next(), b.next());
        if x.is_none() && y.is_none() {
            return out;
        }
        for s in [x, y].into_iter().flatten() {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_alternates_and_drops_repeats() {
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(interleave(v(&["a", "b", "c"]), v(&["b", "x"])), v(&["a", "b", "x", "c"]));
        assert_eq!(interleave(v(&[]), v(&["x"])), v(&["x"]));
    }
}
