//! 返答を頼むときの共通の型と、LLM サーバの違い（Ollama・llama-server）を隠すトレイト。

use super::http::CancelToken;
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// 会話は少し揺らぎがある方が人らしい。上げすぎると記憶と違う作り話が増える（koewa-suite と同じ）
pub const CHAT_TEMPERATURE: f64 = 0.7;
/// koewa-suite が Ollama に渡す値（llama-server には渡していない）
pub const CHAT_REPEAT_PENALTY: f64 = 1.1;
/// 出すトークンの上限（koewa-suite の TALK_MAX_TOKENS）
pub const DEFAULT_MAX_TOKENS: u32 = 120;

/// 返答 1 回の依頼
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest<'a> {
    /// Ollama のモデル名（llama-server は読み込んだモデル 1 つだけなので使わない）
    pub model: &'a str,
    pub messages: &'a [Message],
    pub max_tokens: u32,
    pub temperature: f64,
    /// None なら渡さない（サーバの既定）
    pub repeat_penalty: Option<f64>,
    /// JSON のオブジェクトだけで答えさせる（記憶の整理）
    pub json: bool,
    /// llama-server の枠（None ならサーバが選ぶ）。会話と記憶の整理を別の枠にして、会話の読んだ所を追い出さない
    pub slot: Option<u32>,
    /// ここまで書いたら止める文字列（記憶の整理を続きから書かせるとき）
    pub stop: &'a [&'a str],
}

/// ストリームの終わり方
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finish {
    /// サーバが終わりを返した（理由: "stop"・"length" など）
    Done { reason: String },
    /// 取り消した
    Cancelled,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatOutcome {
    /// 受け取った断片をつないだもの
    pub text: String,
    pub finish: Finish,
    /// 出したトークンの数（サーバが返さなければ 0）
    pub eval_count: u64,
    /// 新しく読んだ依頼のトークンの数（キャッシュから使い回した分は含まない。サーバが返さなければ 0）
    pub prompt_count: u64,
    /// キャッシュから使い回した依頼のトークンの数（llama-server だけ）
    pub cached_count: u64,
}

impl ChatOutcome {
    pub fn cancelled(text: String) -> Self {
        Self { text, finish: Finish::Cancelled, eval_count: 0, prompt_count: 0, cached_count: 0 }
    }

    /// 取り消したが、それまでにサーバが知らせた読んだ量は残す（最初の文で止めた返答の、読み直しを後から見るため）
    pub fn cancelled_with_counts(text: String, eval_count: u64, prompt_count: u64, cached_count: u64) -> Self {
        Self { text, finish: Finish::Cancelled, eval_count, prompt_count, cached_count }
    }
}

/// 先読みで読んだ量（サーバが返さなければ 0）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillStats {
    /// 新しく読んだトークンの数
    pub read: u64,
    /// キャッシュから使い回したトークンの数
    pub cached: u64,
}

/// 返答を作るサーバ
pub trait ChatBackend: Send + Sync {
    /// ログに出す名前
    fn name(&self) -> String;

    /// 返答をストリームで受け、断片ごとに on_piece を呼ぶ。cancel されたら Finish::Cancelled で返す
    fn stream_chat(&self, req: &ChatRequest, cancel: &CancelToken, on_piece: &mut dyn FnMut(&str) -> Result<()>) -> Result<ChatOutcome>;

    /// 依頼を読ませるだけで答えさせない（相手が話している間の先読み）。次の依頼が同じ先頭を使い回す。
    /// 読み終えたら読んだ量。取り消した・対応していなければ None
    fn prefill(&self, _req: &ChatRequest, _cancel: &CancelToken) -> Result<Option<PrefillStats>> {
        Ok(None)
    }
}
