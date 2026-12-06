//! llama-server（llama.cpp）とのやりとり。koewa-suite の voice_suite/remote/llamacpp_chat.py と同じ依頼を送る。
//! - /v1/chat/completions をストリーム（SSE）で受け、返答の断片を生成順に渡す。
//! - 依頼には毎回 cache_prompt（前の依頼と同じ先頭を読み直さない）と enable_thinking: false を付ける。
//!   gemma4 は考える機能を切っても、本文の先頭に空の「<|channel>thought<channel|>」が付くので取り除く。
//! - prefill: 依頼を読ませるだけで答えさせない（max_tokens 0）。返答が終わった空き時間に次の依頼の前置きを読ませておくと、
//!   返答の依頼は残りだけを読めばよい（koewa-suite の計測で最初の言葉まで約 1 秒縮んだ）。
//!   llama-server を 1 つの枠（-np 1）で動かしておけば、後から来た依頼で読みかけの先読みを切っても、読んだ所までは使い回される。

use super::chat::{ChatBackend, ChatOutcome, ChatRequest, Finish, PrefillStats};
use super::http::{CancelToken, Endpoint, LinesEnd, for_each_line};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::time::Duration;

/// koewa-suite の TALK_LLAMACPP_PORT
pub const DEFAULT_LLAMA_PORT: u16 = 8092;
/// /health を待つ上限
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
/// 返答の次の行を待つ上限（長い依頼を読む間はデータが来ない）
const CHAT_TIMEOUT: Duration = Duration::from_secs(120);
const LABEL: &str = "llama-server";
const SSE_DATA: &str = "data:";
const SSE_DONE: &str = "[DONE]";
const THOUGHT_OPEN: &str = "<|channel>";
const THOUGHT_CLOSE: &str = "<channel|>";

/// /health の答え
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    /// 答えられる
    Ready,
    /// モデルを読み込み中（503）
    Loading,
    /// それ以外のステータス
    Other(u16),
}

#[derive(Debug, Clone)]
pub struct LlamaClient {
    endpoint: Endpoint,
}

impl LlamaClient {
    pub fn new(base_url: &str) -> Result<Self> {
        Ok(Self { endpoint: Endpoint::parse(base_url, LABEL)? })
    }

    pub fn base_url(&self) -> String {
        self.endpoint.base_url()
    }

    /// 動いていればその状態、つながらなければ Err
    pub fn health(&self) -> Result<Health> {
        let (status, body) = self.endpoint.get("/health", HEALTH_TIMEOUT)?;
        Ok(match status {
            200 if serde_json::from_str::<Value>(&body).ok().and_then(|v| v["status"].as_str().map(|s| s == "ok")) == Some(true) => Health::Ready,
            200 | 503 => Health::Loading,
            s => Health::Other(s),
        })
    }

    fn body(&self, req: &ChatRequest, max_tokens: u32) -> Value {
        let messages: Vec<Value> =
            req.messages.iter().map(|m| json!({"role": m.role.as_str(), "content": m.content})).collect();
        let mut body = json!({
            "model": req.model,
            "messages": messages,
            "stream": true,
            "cache_prompt": true,
            "chat_template_kwargs": {"enable_thinking": false},
            "max_tokens": max_tokens,
            "temperature": req.temperature,
            // 最初の断片にも読んだ量（prompt_n・cache_n）を付けさせる。最初の文で接続を切る返答は、最後の断片まで届かない
            "timings_per_token": true,
        });
        if let Some(p) = req.repeat_penalty {
            body["repeat_penalty"] = json!(p);
        }
        if req.json {
            body["response_format"] = json!({"type": "json_object"});
        }
        if let Some(slot) = req.slot {
            body["id_slot"] = json!(slot);
        }
        if !req.stop.is_empty() {
            body["stop"] = json!(req.stop);
        }
        body
    }

    /// SSE の data 行ごとに f を呼ぶ。[DONE] で止まる。返すのは終わり方と、[DONE] を見たか
    fn events(&self, body: &Value, cancel: &CancelToken, mut f: impl FnMut(&Value) -> Result<()>) -> Result<(LinesEnd, bool)> {
        if cancel.is_cancelled() {
            return Ok((LinesEnd::Cancelled, false));
        }
        let reader = match self.endpoint.post_json("/v1/chat/completions", body, CHAT_TIMEOUT, Some(cancel)) {
            Ok(r) => r,
            Err(_) if cancel.is_cancelled() => return Ok((LinesEnd::Cancelled, false)),
            Err(e) => return Err(e),
        };
        let mut done = false;
        let end = for_each_line(reader, cancel, LABEL, |line| {
            let Some(data) = line.strip_prefix(SSE_DATA).map(str::trim) else {
                return Ok(true); // 空行・コメント・event 行
            };
            if data == SSE_DONE {
                done = true;
                return Ok(false);
            }
            let v: Value = serde_json::from_str(data).with_context(|| format!("llama-server の応答を解釈できない: {data}"))?;
            if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
                let msg = e["message"].as_str().map(String::from).unwrap_or_else(|| e.to_string());
                bail!("llama-server: {msg}");
            }
            f(&v)?;
            Ok(true)
        })?;
        Ok((end, done))
    }

    pub fn stream_chat(&self, req: &ChatRequest, cancel: &CancelToken, on_piece: &mut dyn FnMut(&str) -> Result<()>) -> Result<ChatOutcome> {
        let mut text = String::new();
        let mut strip = ThoughtStripper::default();
        let (mut reason, mut eval_count, mut prompt_count, mut cached_count) = (None, 0u64, 0u64, 0u64);
        let mut emit = |piece: String, text: &mut String| -> Result<()> {
            if !piece.is_empty() {
                text.push_str(&piece);
                on_piece(&piece)?;
            }
            Ok(())
        };
        let events = self.events(&self.body(req, req.max_tokens), cancel, |v| {
            let choice = &v["choices"][0];
            if let Some(p) = choice["delta"]["content"].as_str() {
                emit(strip.feed(p), &mut text)?;
            }
            if let Some(r) = choice["finish_reason"].as_str() {
                reason = Some(r.to_string());
            }
            if let Some(n) = v["timings"]["predicted_n"].as_u64().or_else(|| v["usage"]["completion_tokens"].as_u64()) {
                eval_count = n;
            }
            if let Some(n) = v["timings"]["prompt_n"].as_u64() {
                prompt_count = n;
            }
            if let Some(n) = v["timings"]["cache_n"].as_u64() {
                cached_count = n;
            }
            Ok(())
        });
        let (end, done) = match events {
            Ok(x) => x,
            // 終わりの理由まで受けたあとで切れたなら、返答はそろっている
            Err(e) if reason.is_some() => {
                tracing::warn!("llama-server の応答が終わりの印の前に切れた（返答は受け終えている）: {e:#}");
                (LinesEnd::Eof, true)
            }
            Err(e) => return Err(e),
        };
        if end == LinesEnd::Cancelled {
            return Ok(ChatOutcome::cancelled_with_counts(text, eval_count, prompt_count, cached_count));
        }
        if !done && reason.is_none() {
            bail!("llama-server の応答が終わりの印の前に終わった（{} 文字まで受けた）", text.chars().count());
        }
        emit(strip.flush(), &mut text)?;
        Ok(ChatOutcome { text, finish: Finish::Done { reason: reason.unwrap_or_else(|| "stop".into()) }, eval_count, prompt_count, cached_count })
    }

    /// 依頼を読ませるだけで答えさせない（max_tokens 0）。読み終えたら読んだ量、取り消した・終わりの印が無かったら None
    pub fn prefill(&self, req: &ChatRequest, cancel: &CancelToken) -> Result<Option<PrefillStats>> {
        let mut stats = PrefillStats::default();
        let (end, done) = self.events(&self.body(req, 0), cancel, |v| {
            if let Some(n) = v["timings"]["prompt_n"].as_u64() {
                stats.read = n;
            }
            if let Some(n) = v["timings"]["cache_n"].as_u64() {
                stats.cached = n;
            }
            Ok(())
        })?;
        if end == LinesEnd::Eof && !done {
            tracing::warn!("llama-server の先読みが終わりの印の前に切れた");
        }
        Ok((end != LinesEnd::Cancelled && done).then_some(stats))
    }
}

impl ChatBackend for LlamaClient {
    fn name(&self) -> String {
        format!("llama-server（{}）", self.base_url())
    }
    fn stream_chat(&self, req: &ChatRequest, cancel: &CancelToken, on_piece: &mut dyn FnMut(&str) -> Result<()>) -> Result<ChatOutcome> {
        LlamaClient::stream_chat(self, req, cancel, on_piece)
    }
    fn prefill(&self, req: &ChatRequest, cancel: &CancelToken) -> Result<Option<PrefillStats>> {
        LlamaClient::prefill(self, req, cancel)
    }
}

/// 本文の先頭の「<|channel>…<channel|>」を取り除く（koewa-suite の ThoughtStripper）。印が断片の境目で分かれて届いてもよい
#[derive(Debug, Default)]
pub struct ThoughtStripper {
    head: String,
    done: bool,
}

impl ThoughtStripper {
    pub fn feed(&mut self, piece: &str) -> String {
        if self.done {
            return piece.to_string();
        }
        self.head.push_str(piece);
        let head = self.head.trim_start();
        if let Some(rest) = head.strip_prefix(THOUGHT_OPEN) {
            let Some(end) = rest.find(THOUGHT_CLOSE) else {
                return String::new(); // 印の終わりを待つ
            };
            let out = rest[end + THOUGHT_CLOSE.len()..].trim_start().to_string();
            self.done = true;
            self.head.clear();
            return out;
        }
        if THOUGHT_OPEN.starts_with(head) {
            return String::new(); // 印の始まりかもしれない（空白だけも含む）
        }
        self.done = true;
        std::mem::take(&mut self.head)
    }

    /// 終わりに残った分。閉じない考える過程は捨て、印になりきらなかった文字は返す
    pub fn flush(&mut self) -> String {
        self.done = true;
        let head = std::mem::take(&mut self.head);
        if head.trim_start().starts_with(THOUGHT_OPEN) {
            tracing::warn!("llama-server の返答が閉じない考える過程だけだった（{} 文字を捨てた）", head.chars().count());
            String::new()
        } else {
            head
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::chat::{CHAT_TEMPERATURE, Message, Role};
    use super::super::http::testing::*;
    use super::*;

    const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";

    fn sse(events: &[&str]) -> Vec<u8> {
        let mut s = String::new();
        for e in events {
            s.push_str(&format!("data: {e}\n\n"));
        }
        chunk(&s)
    }

    fn delta(content: &str) -> String {
        json!({"choices": [{"delta": {"content": content}, "finish_reason": null}]}).to_string()
    }

    #[test]
    fn streams_and_strips_the_empty_thought() -> Result<()> {
        let parts = vec![
            (HEAD.as_bytes().to_vec(), Duration::ZERO),
            (sse(&[&delta("<|chan"), &delta("nel>thought<chan"), &delta("nel|>こん")]), Duration::from_millis(5)),
            (sse(&[&delta("にちは"), &json!({"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"predicted_n": 4, "prompt_n": 12, "cache_n": 30}}).to_string(), "[DONE]"]), Duration::from_millis(5)),
            (b"0\r\n\r\n".to_vec(), Duration::ZERO),
        ];
        let (url, h) = fake_server(parts);
        let msgs = [Message::new(Role::User, "やあ")];
        let req = ChatRequest { model: "gemma4", messages: &msgs, max_tokens: 120, temperature: CHAT_TEMPERATURE, repeat_penalty: None, json: false, slot: None, stop: &[] };
        let mut got = Vec::new();
        let out = LlamaClient::new(&url)?.stream_chat(&req, &CancelToken::new(), &mut |p| {
            got.push(p.to_string());
            Ok(())
        })?;
        assert_eq!(got.concat(), "こんにちは");
        assert_eq!(out.text, "こんにちは");
        assert_eq!(out.finish, Finish::Done { reason: "stop".into() });
        assert_eq!((out.eval_count, out.prompt_count, out.cached_count), (4, 12, 30));
        let sent: Value = serde_json::from_str(&h.join().unwrap())?;
        assert_eq!(sent["cache_prompt"], true);
        assert_eq!(sent["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(sent["timings_per_token"], true);
        assert_eq!(sent["max_tokens"], 120);
        assert!(sent.get("repeat_penalty").is_none());
        Ok(())
    }

    #[test]
    fn prefill_asks_for_zero_tokens_and_reports_what_it_read() -> Result<()> {
        let last = json!({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"prompt_n": 12, "cache_n": 30}}).to_string();
        let (url, h) = fake_server(vec![(HEAD.as_bytes().to_vec(), Duration::ZERO), (sse(&[&last, "[DONE]"]), Duration::ZERO)]);
        let msgs = [Message::new(Role::User, "途中の")];
        let req = ChatRequest { model: "m", messages: &msgs, max_tokens: 120, temperature: CHAT_TEMPERATURE, repeat_penalty: None, json: false, slot: None, stop: &[] };
        let got = LlamaClient::new(&url)?.prefill(&req, &CancelToken::new())?;
        assert_eq!(got, Some(PrefillStats { read: 12, cached: 30 }));
        let sent: Value = serde_json::from_str(&h.join().unwrap())?;
        assert_eq!(sent["max_tokens"], 0);
        Ok(())
    }

    #[test]
    fn reports_error_events_and_loading_health() -> Result<()> {
        let err = json!({"error": {"code": 500, "message": "context full"}}).to_string();
        let (url, h) = fake_server(vec![(HEAD.as_bytes().to_vec(), Duration::ZERO), (sse(&[&err]), Duration::ZERO)]);
        let req = ChatRequest { model: "m", messages: &[], max_tokens: 1, temperature: CHAT_TEMPERATURE, repeat_penalty: None, json: false, slot: None, stop: &[] };
        let e = LlamaClient::new(&url)?.stream_chat(&req, &CancelToken::new(), &mut |_| Ok(())).unwrap_err();
        assert!(e.to_string().contains("context full"), "{e}");
        h.join().unwrap();

        let body = "{\"error\":{\"message\":\"Loading model\"}}";
        let resp = format!("HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let (url, h) = fake_server(vec![(resp.into_bytes(), Duration::ZERO)]);
        assert_eq!(LlamaClient::new(&url)?.health()?, Health::Loading);
        h.join().unwrap();
        let body = "{\"status\":\"ok\"}";
        let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let (url, h) = fake_server(vec![(resp.into_bytes(), Duration::ZERO)]);
        assert_eq!(LlamaClient::new(&url)?.health()?, Health::Ready);
        h.join().unwrap();
        Ok(())
    }

    #[test]
    fn thought_stripper_handles_splits_and_plain_text() {
        let mut s = ThoughtStripper::default();
        assert_eq!(s.feed(" <|chan"), "");
        assert_eq!(s.feed("nel>考え<channel|> 本文"), "本文");
        assert_eq!(s.feed("の続き"), "の続き");
        let mut s = ThoughtStripper::default();
        assert_eq!(s.feed("<"), "");
        assert_eq!(s.feed("あ"), "<あ");
        let mut s = ThoughtStripper::default();
        assert_eq!(s.feed("<|channel>終わらない"), "");
        assert_eq!(s.flush(), "");
        let mut s = ThoughtStripper::default();
        assert_eq!(s.feed("<|ch"), "");
        assert_eq!(s.flush(), "<|ch");
    }
}
