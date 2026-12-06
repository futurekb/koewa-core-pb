//! LLM のスレッド。返答の依頼と先読みを 1 つずつ頼む。
//! - 生成（先読みも、プロンプトを GPU で読む）の間は gen_lock を分け合って持つ（read）。TTS と同時に生成しない（gpu.rs を参照）。
//! - 記憶の整理は、もう 1 つの LlmWorker（記憶の枠）で走らせると、会話の先読みと並べられる。止めたら書いた所までを返し、続きから書かせる。
//! - 気持ちの振り返り（psyche）と概念の取り出し（concepts）も記憶の枠で走らせる。止めたら初めから頼み直す（答えが入れ子の JSON で、閉じかっこで止める続け方が使えない。短いので足りる）。
//! - 取り消し（cancel）は、いま頼んでいる依頼の接続を切る。サーバの生成も止まる。
//! - 返答は最後まで受けてから返す（koewa-suite と同じく、全文が分かってから合成のかたまりに分ける）。
//!   split なら（koewa-core だけ）、最初の文を書いたところで自分で止めて Head を返す。会話のスレッドがそれを合成してから
//!   Continue を頼み、続きを書かせる（llama-server は最後の AI の発言の続きを書く）。生成と合成を同時にしないまま、最初の音を早める。

use super::text::first_sentence_end;
use crate::llm::chat::{CHAT_TEMPERATURE, ChatBackend, ChatRequest, Finish, Message, PrefillStats, Role};
use crate::llm::llama_server::{CONVERSATION_SLOT, MEMORY_SLOT};
use crate::llm::memory::{JSON_TEMPERATURE, MEMORY_MAX_TOKENS};
use crate::llm::concepts::CONCEPTS_MAX_TOKENS;
use crate::llm::memory::CHECK_MAX_TOKENS;
use crate::llm::own_day::OWN_DAY_MAX_TOKENS;
use crate::llm::psyche::REFLECT_MAX_TOKENS;
use crate::llm::http::CancelToken;
use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, Sender};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

pub enum LlmJob {
    /// 読ませるだけ（相手が話している間）
    Prefill { messages: Vec<Message> },
    /// split なら最初の文で止めて Head を返す
    Generate { generation: u64, messages: Vec<Message>, split: bool },
    /// Head の続きを書かせる（messages は Generate と同じもの。head は AI の発言として後ろに置く）
    Continue { generation: u64, messages: Vec<Message>, head: String },
    /// 記憶の整理（JSON で答えさせる。記憶の枠があればそちらで）。partial が空でなければ、そこから続きを書かせる
    Glean { messages: Vec<Message>, partial: String },
    /// 記憶の整理で落ちかけた候補が相手の話かを確かめる（JSON。記憶の枠があればそちらで）
    Check { messages: Vec<Message> },
    /// 気持ちの振り返り（JSON。記憶の枠があればそちらで）
    Reflect { messages: Vec<Message> },
    /// 自分の一日を書く（JSON。記憶の枠があればそちらで）
    OwnDay { messages: Vec<Message> },
    /// 概念と関係を取り出す（JSON。記憶の枠があればそちらで。#105 Stage 2）
    Associate { messages: Vec<Message> },
}

/// 記憶の整理の結果
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GleanOut {
    /// 書き終えた答え（続きから書かせたときは、前の分とつないだもの）
    Done(String),
    /// 止めた。ここまで書いた（次はこの続きから）
    Paused(String),
}

/// 1 回の返答のトークンの数
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tokens {
    /// 新しく読んだ依頼
    pub prompt: u64,
    /// キャッシュから使い回した依頼
    pub cached: u64,
    /// 出した返答
    pub eval: u64,
}

pub enum LlmEvent {
    /// 返答の全文（Continue のときは head とつないだもの）
    Done { generation: u64, text: String, first_piece: Option<Duration>, elapsed: Duration, tokens: Tokens },
    /// 最初の文（split。ここで止めた）
    /// tokens は最初の依頼で読んだ量（最初の断片に付いて届く）
    Head { generation: u64, text: String, first_piece: Option<Duration>, elapsed: Duration, tokens: Tokens },
    Cancelled { generation: u64 },
    /// done は読み終えたときの量（取り消し・失敗は None）
    Prefilled { done: Option<PrefillStats>, elapsed: Duration },
    Error { generation: Option<u64>, what: String },
    /// 記憶の整理の答え。失敗は Err
    Gleaned { out: Result<GleanOut, String>, elapsed: Duration },
    /// 確認の答え。止めたら Ok(None)、失敗は Err
    Checked { out: Result<Option<String>, String>, elapsed: Duration },
    /// 気持ちの振り返りの答え。止めたら Ok(None)、失敗は Err
    Reflected { out: Result<Option<String>, String>, elapsed: Duration },
    /// 自分の一日の答え。止めたら Ok(None)、失敗は Err
    OwnDayWritten { out: Result<Option<String>, String>, elapsed: Duration },
    /// 概念の取り出しの答え。止めたら Ok(None)、失敗は Err
    Associated { out: Result<Option<String>, String>, elapsed: Duration },
}

/// 依頼ごとに変わらない設定
struct Settings {
    model: String,
    max_tokens: u32,
    repeat_penalty: Option<f64>,
    /// 会話と記憶の整理を別の枠にする（llama-server を -np 2 で起動したとき）
    memory_slot: bool,
}

impl Settings {
    fn slot(&self, memory: bool) -> Option<u32> {
        match (self.memory_slot, memory) {
            (false, _) => None,
            (true, false) => Some(CONVERSATION_SLOT),
            (true, true) => Some(MEMORY_SLOT),
        }
    }
}

/// 続きから書かせた記憶の整理を止める文字列（答えのオブジェクトの閉じかっこ。止めた文字列は返ってこない）
const RESUME_STOP: &str = "}";
/// 上限で切れたときの終わりの理由（llama-server・Ollama）
const LENGTH_REASON: &str = "length";

/// 書いた所と、その続き（サーバが書いた所も含めて返したときは、そのまま）
fn join_partial(partial: &str, text: &str) -> String {
    if partial.is_empty() || text.starts_with(partial) { text.to_string() } else { format!("{partial}{text}") }
}

pub struct LlmWorker {
    tx: Option<Sender<LlmJob>>,
    pub events: Receiver<LlmEvent>,
    /// いま頼んでいる依頼の取り消し
    active: Arc<Mutex<Option<CancelToken>>>,
    /// 立ったら、待っている依頼も頼まずに抜ける（終了のとき）
    closed: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LlmWorker {
    /// current: 生きている返答の生成（gpu.rs と同じもの）。鍵を取ったあとに見て、古い返答は頼まない
    pub fn spawn(
        backend: Box<dyn ChatBackend>,
        model: String,
        max_tokens: u32,
        repeat_penalty: Option<f64>,
        memory_slot: bool,
        gen_lock: Arc<RwLock<()>>,
        current: Arc<AtomicU64>,
    ) -> Result<Self> {
        let (tx, rx) = crossbeam_channel::unbounded::<LlmJob>();
        let (ev_tx, events) = crossbeam_channel::unbounded();
        let active: Arc<Mutex<Option<CancelToken>>> = Arc::new(Mutex::new(None));
        let closed = Arc::new(AtomicBool::new(false));
        let (act, done) = (active.clone(), closed.clone());
        let settings = Settings { model, max_tokens, repeat_penalty, memory_slot };
        let handle = std::thread::Builder::new().name("llm".into()).spawn(move || {
            for job in rx.iter() {
                if done.load(Ordering::SeqCst) {
                    return;
                }
                // 後ろに依頼が待っていれば、先読みは古い（読ませても使われない）
                if matches!(job, LlmJob::Prefill { .. }) && !rx.is_empty() {
                    if ev_tx.send(LlmEvent::Prefilled { done: None, elapsed: Duration::ZERO }).is_err() {
                        return;
                    }
                    continue;
                }
                // 記憶の整理も、後ろに依頼が待っていれば後回し（相手が話し始めた。取り消しは走っている依頼にしか届かない）
                if let LlmJob::Glean { partial, .. } = &job
                    && !rx.is_empty()
                {
                    if ev_tx.send(LlmEvent::Gleaned { out: Ok(GleanOut::Paused(partial.clone())), elapsed: Duration::ZERO }).is_err() {
                        return;
                    }
                    continue;
                }
                if matches!(job, LlmJob::Check { .. }) && !rx.is_empty() {
                    if ev_tx.send(LlmEvent::Checked { out: Ok(None), elapsed: Duration::ZERO }).is_err() {
                        return;
                    }
                    continue;
                }
                if matches!(job, LlmJob::Reflect { .. }) && !rx.is_empty() {
                    if ev_tx.send(LlmEvent::Reflected { out: Ok(None), elapsed: Duration::ZERO }).is_err() {
                        return;
                    }
                    continue;
                }
                if matches!(job, LlmJob::OwnDay { .. }) && !rx.is_empty() {
                    if ev_tx.send(LlmEvent::OwnDayWritten { out: Ok(None), elapsed: Duration::ZERO }).is_err() {
                        return;
                    }
                    continue;
                }
                if matches!(job, LlmJob::Associate { .. }) && !rx.is_empty() {
                    if ev_tx.send(LlmEvent::Associated { out: Ok(None), elapsed: Duration::ZERO }).is_err() {
                        return;
                    }
                    continue;
                }
                let cancel = CancelToken::new();
                *act.lock().unwrap_or_else(|e| e.into_inner()) = Some(cancel.clone());
                let ev = handle_job(&*backend, &settings, &gen_lock, &current, job, &cancel);
                *act.lock().unwrap_or_else(|e| e.into_inner()) = None;
                if ev_tx.send(ev).is_err() {
                    return;
                }
            }
        })?;
        Ok(Self { tx: Some(tx), events, active, closed, handle: Some(handle) })
    }

    pub fn send(&self, job: LlmJob) -> Result<()> {
        self.tx.as_ref().ok_or_else(|| anyhow!("LLM のスレッドが止まっている"))?.send(job).map_err(|_| anyhow!("LLM のスレッドが止まっている"))
    }

    /// いま頼んでいる依頼（返答でも先読みでも）を取り消す
    pub fn cancel_current(&self) {
        if let Some(c) = self.active.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            c.cancel();
        }
    }
}

impl Drop for LlmWorker {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        self.cancel_current();
        self.tx = None;
        if let Some(h) = self.handle.take()
            && h.join().is_err()
        {
            tracing::error!("LLM のスレッドが panic した");
        }
    }
}

fn handle_job(
    backend: &dyn ChatBackend,
    settings: &Settings,
    gen_lock: &RwLock<()>,
    current: &AtomicU64,
    job: LlmJob,
    cancel: &CancelToken,
) -> LlmEvent {
    let t = Instant::now();
    let Settings { model, max_tokens, repeat_penalty, .. } = settings;
    let (model, max_tokens, repeat_penalty) = (model.as_str(), *max_tokens, *repeat_penalty);
    match job {
        LlmJob::Prefill { messages } => {
            let r = ChatRequest { model, messages: &messages, max_tokens, temperature: CHAT_TEMPERATURE, repeat_penalty, json: false, slot: settings.slot(false), stop: &[] };
            let _gpu = gen_lock.read().unwrap_or_else(|e| e.into_inner());
            match backend.prefill(&r, cancel) {
                Ok(done) => LlmEvent::Prefilled { done, elapsed: t.elapsed() },
                Err(e) => {
                    // 先読みが失敗しても返答には響かない（読み直すだけ）
                    tracing::warn!("先読みが失敗した: {e:#}");
                    LlmEvent::Prefilled { done: None, elapsed: t.elapsed() }
                }
            }
        }
        LlmJob::Generate { generation, messages, split } => {
            let r = ChatRequest { model, messages: &messages, max_tokens, temperature: CHAT_TEMPERATURE, repeat_penalty, json: false, slot: settings.slot(false), stop: &[] };
            let _gpu = gen_lock.read().unwrap_or_else(|e| e.into_inner());
            // 待つ間に捨てられた返答は頼まない
            if current.load(Ordering::SeqCst) != generation {
                return LlmEvent::Cancelled { generation };
            }
            let (mut first, mut written, mut head) = (None, String::new(), None);
            let out = backend.stream_chat(&r, cancel, &mut |piece| {
                first.get_or_insert(t.elapsed());
                if split && head.is_none() {
                    written.push_str(piece);
                    if let Some(end) = first_sentence_end(&written) {
                        // 最初の文で止める（接続を切るとサーバも書くのをやめる）
                        head = Some(written[..end].to_string());
                        cancel.cancel();
                    }
                }
                Ok(())
            });
            match out {
                Ok(o) if o.finish == Finish::Cancelled => match head {
                    Some(text) => {
                        let tokens = Tokens { prompt: o.prompt_count, cached: o.cached_count, eval: o.eval_count };
                        LlmEvent::Head { generation, text, first_piece: first, elapsed: t.elapsed(), tokens }
                    }
                    None => LlmEvent::Cancelled { generation },
                },
                Ok(out) => {
                    let tokens = Tokens { prompt: out.prompt_count, cached: out.cached_count, eval: out.eval_count };
                    LlmEvent::Done { generation, text: out.text, first_piece: first, elapsed: t.elapsed(), tokens }
                }
                Err(e) => LlmEvent::Error { generation: Some(generation), what: format!("{e:#}") },
            }
        }
        LlmJob::Continue { generation, mut messages, head } => {
            messages.push(Message::new(Role::Assistant, head.clone()));
            let r = ChatRequest { model, messages: &messages, max_tokens, temperature: CHAT_TEMPERATURE, repeat_penalty, json: false, slot: settings.slot(false), stop: &[] };
            let _gpu = gen_lock.read().unwrap_or_else(|e| e.into_inner());
            if current.load(Ordering::SeqCst) != generation {
                return LlmEvent::Cancelled { generation };
            }
            match backend.stream_chat(&r, cancel, &mut |_| Ok(())) {
                Ok(o) if o.finish == Finish::Cancelled => LlmEvent::Cancelled { generation },
                Ok(o) => {
                    let tokens = Tokens { prompt: o.prompt_count, cached: o.cached_count, eval: o.eval_count };
                    LlmEvent::Done { generation, text: join_partial(&head, &o.text), first_piece: None, elapsed: t.elapsed(), tokens }
                }
                Err(e) => LlmEvent::Error { generation: Some(generation), what: format!("{e:#}") },
            }
        }
        LlmJob::Glean { mut messages, partial } => {
            // 続きから書かせるときは、書いた所を AI の発言として置く（llama-server はその続きを書く）。
            // JSON の制約は頭からしか掛けられないので外し、閉じかっこで止める（答えに入れ子のオブジェクトは無い）
            let resume = !partial.is_empty();
            if resume {
                messages.push(Message::new(Role::Assistant, partial.clone()));
            }
            let r = ChatRequest {
                model,
                messages: &messages,
                max_tokens: MEMORY_MAX_TOKENS,
                temperature: JSON_TEMPERATURE,
                repeat_penalty,
                json: !resume,
                slot: settings.slot(true),
                stop: if resume { &[RESUME_STOP] } else { &[] },
            };
            let _gpu = gen_lock.read().unwrap_or_else(|e| e.into_inner());
            let out = match backend.stream_chat(&r, cancel, &mut |_| Ok(())) {
                Ok(o) if o.finish == Finish::Cancelled => Ok(GleanOut::Paused(join_partial(&partial, &o.text))),
                // 上限で切れた答えは閉じていない（読めない）。失敗としてやり直す
                Ok(o) if matches!(&o.finish, Finish::Done { reason } if reason == LENGTH_REASON) => {
                    Err(format!("記憶の整理の答えがトークンの上限（{MEMORY_MAX_TOKENS}）で切れた"))
                }
                Ok(o) => {
                    let mut text = join_partial(&partial, &o.text);
                    if resume && !text.trim_end().ends_with(RESUME_STOP) {
                        text.push_str(RESUME_STOP);
                    }
                    Ok(GleanOut::Done(text))
                }
                Err(e) => Err(format!("{e:#}")),
            };
            LlmEvent::Gleaned { out, elapsed: t.elapsed() }
        }
        LlmJob::Check { messages } => {
            let out = json_answer(backend, settings, gen_lock, &messages, CHECK_MAX_TOKENS, "記憶の確認", cancel);
            LlmEvent::Checked { out, elapsed: t.elapsed() }
        }
        LlmJob::Reflect { messages } => {
            let out = json_answer(backend, settings, gen_lock, &messages, REFLECT_MAX_TOKENS, "気持ちの振り返り", cancel);
            LlmEvent::Reflected { out, elapsed: t.elapsed() }
        }
        LlmJob::OwnDay { messages } => {
            let out = json_answer(backend, settings, gen_lock, &messages, OWN_DAY_MAX_TOKENS, "自分の一日", cancel);
            LlmEvent::OwnDayWritten { out, elapsed: t.elapsed() }
        }
        LlmJob::Associate { messages } => {
            let out = json_answer(backend, settings, gen_lock, &messages, CONCEPTS_MAX_TOKENS, "概念の取り出し", cancel);
            LlmEvent::Associated { out, elapsed: t.elapsed() }
        }
    }
}

/// 空き時間の JSON の答え（記憶の枠があればそちらで）。止めたら Ok(None)、失敗・上限で切れたら Err
fn json_answer(
    backend: &dyn ChatBackend,
    settings: &Settings,
    gen_lock: &RwLock<()>,
    messages: &[Message],
    max_tokens: u32,
    what: &str,
    cancel: &CancelToken,
) -> Result<Option<String>, String> {
    let r = ChatRequest {
        model: &settings.model,
        messages,
        max_tokens,
        temperature: JSON_TEMPERATURE,
        repeat_penalty: settings.repeat_penalty,
        json: true,
        slot: settings.slot(true),
        stop: &[],
    };
    let _gpu = gen_lock.read().unwrap_or_else(|e| e.into_inner());
    match backend.stream_chat(&r, cancel, &mut |_| Ok(())) {
        Ok(o) if o.finish == Finish::Cancelled => Ok(None),
        Ok(o) if matches!(&o.finish, Finish::Done { reason } if reason == LENGTH_REASON) => Err(format!("{what}の答えがトークンの上限（{max_tokens}）で切れた")),
        Ok(o) => Ok(Some(o.text)),
        Err(e) => Err(format!("{e:#}")),
    }
}
