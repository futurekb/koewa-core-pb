//! Ollama（http://127.0.0.1:11434）とのやりとり。koewa-suite の voice_suite/remote/ollama_chat.py と同じ依頼を送る。
//! /api/chat をストリームで受け、返答の断片を生成順に渡す（1 行 1 つの JSON）。HTTP と取り消しは http.rs。

use super::chat::{ChatBackend, ChatOutcome, ChatRequest, Finish};
use super::http::{CancelToken, Endpoint, LinesEnd, for_each_line};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::Read;
use std::time::Duration;

pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";
/// 一覧など短い依頼の応答を待つ上限
const LIST_TIMEOUT: Duration = Duration::from_secs(3);
/// 返答の次の行を待つ上限（モデルの初回の読み込みを含む）
const CHAT_TIMEOUT: Duration = Duration::from_secs(120);
/// Ollama は既定で 5 分使われないとモデルを降ろし、次の返答が読み込み直しで 15 秒ほど遅れる。会話の合間に 5 分空くのはよくある
pub const DEFAULT_KEEP_ALIVE: &str = "60m";
const LABEL: &str = "Ollama";

#[derive(Debug, Clone)]
pub struct OllamaClient {
    endpoint: Endpoint,
    pub keep_alive: String,
    /// Ollama の think。false なら考える過程を返答に混ぜさせない（考える機能の無いモデルは無視する）
    pub think: Value,
    /// 依頼ごとの options に足す値（num_gpu・num_ctx など）
    pub options: serde_json::Map<String, Value>,
}

impl OllamaClient {
    /// base_url: "http://host:port"
    pub fn new(base_url: &str) -> Result<Self> {
        Ok(Self {
            endpoint: Endpoint::parse(base_url, LABEL)?,
            keep_alive: DEFAULT_KEEP_ALIVE.into(),
            think: Value::Bool(false),
            options: serde_json::Map::new(),
        })
    }

    pub fn base_url(&self) -> String {
        self.endpoint.base_url()
    }

    /// 入っているモデルの名前（昇順）
    pub fn list_models(&self) -> Result<Vec<String>> {
        let v = self.endpoint.get_json("/api/tags", LIST_TIMEOUT)?;
        let mut names: Vec<String> = v["models"]
            .as_array()
            .map(|a| a.iter().filter_map(|m| m["name"].as_str().map(String::from)).collect())
            .unwrap_or_default();
        names.sort();
        Ok(names)
    }

    /// モデルを先に読み込んでおく（メッセージ無しの /api/chat は読み込みだけ行う）
    pub fn warm(&self, model: &str) -> Result<()> {
        self.with_keep_alive(model, &self.keep_alive)
    }

    /// モデルを GPU から降ろす（keep_alive 0）
    pub fn unload(&self, model: &str) -> Result<()> {
        self.with_keep_alive(model, "0")
    }

    fn with_keep_alive(&self, model: &str, keep_alive: &str) -> Result<()> {
        let mut body = self.payload(json!({"model": model, "messages": [], "stream": false}));
        body["keep_alive"] = json!(keep_alive);
        let mut r = self.endpoint.post_json("/api/chat", &body, CHAT_TIMEOUT, None)?;
        let mut s = String::new();
        r.read_to_string(&mut s).context("Ollama の応答を読めない")?;
        Ok(())
    }

    /// 返答をストリームで受け、断片ごとに on_piece を呼ぶ。cancel されたら Finish::Cancelled で返す
    pub fn stream_chat(
        &self,
        req: &ChatRequest,
        cancel: &CancelToken,
        on_piece: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<ChatOutcome> {
        let messages: Vec<Value> =
            req.messages.iter().map(|m| json!({"role": m.role.as_str(), "content": m.content})).collect();
        let mut options = json!({"num_predict": req.max_tokens, "temperature": req.temperature});
        if let Some(p) = req.repeat_penalty {
            options["repeat_penalty"] = json!(p);
        }
        if !req.stop.is_empty() {
            options["stop"] = json!(req.stop);
        }
        let mut body = self.payload(json!({"model": req.model, "messages": messages, "stream": true, "options": options}));
        if req.json {
            body["format"] = json!("json");
        }
        let mut text = String::new();
        if cancel.is_cancelled() {
            return Ok(ChatOutcome::cancelled(text));
        }
        let reader = match self.endpoint.post_json("/api/chat", &body, CHAT_TIMEOUT, Some(cancel)) {
            Ok(r) => r,
            Err(_) if cancel.is_cancelled() => return Ok(ChatOutcome::cancelled(text)),
            Err(e) => return Err(e),
        };
        let mut done = None;
        let end = for_each_line(reader, cancel, LABEL, |line| {
            if line.trim().is_empty() {
                return Ok(true);
            }
            let v: Value = serde_json::from_str(line.trim()).with_context(|| format!("Ollama の応答を解釈できない: {}", line.trim()))?;
            if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
                bail!("Ollama: {}", e.as_str().map(String::from).unwrap_or_else(|| e.to_string()));
            }
            if let Some(piece) = v["message"]["content"].as_str().filter(|p| !p.is_empty()) {
                text.push_str(piece);
                on_piece(piece)?;
            }
            if v["done"].as_bool() == Some(true) {
                done = Some((
                    v["done_reason"].as_str().unwrap_or("stop").to_string(),
                    v["eval_count"].as_u64().unwrap_or(0),
                    v["prompt_eval_count"].as_u64().unwrap_or(0),
                ));
                return Ok(false);
            }
            Ok(true)
        })?;
        match (end, done) {
            (LinesEnd::Cancelled, _) => Ok(ChatOutcome::cancelled(text)),
            (_, Some((reason, eval_count, prompt_count))) => {
                Ok(ChatOutcome { text, finish: Finish::Done { reason }, eval_count, prompt_count, cached_count: 0 })
            }
            _ => bail!("Ollama の応答が done の前に終わった（{} 文字まで受けた）", text.chars().count()),
        }
    }

    /// keep_alive・think・options を足した依頼の本文
    fn payload(&self, mut body: Value) -> Value {
        body["keep_alive"] = json!(self.keep_alive);
        body["think"] = self.think.clone();
        if !self.options.is_empty() {
            if !body["options"].is_object() {
                body["options"] = json!({});
            }
            if let Some(m) = body["options"].as_object_mut() {
                m.extend(self.options.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
        }
        body
    }
}

impl ChatBackend for OllamaClient {
    fn name(&self) -> String {
        format!("Ollama（{}）", self.base_url())
    }
    fn stream_chat(&self, req: &ChatRequest, cancel: &CancelToken, on_piece: &mut dyn FnMut(&str) -> Result<()>) -> Result<ChatOutcome> {
        OllamaClient::stream_chat(self, req, cancel, on_piece)
    }
}

#[cfg(test)]
mod tests {
    use super::super::chat::{CHAT_REPEAT_PENALTY, CHAT_TEMPERATURE, Message, Role};
    use super::super::http::testing::*;
    use super::*;
    use std::io::{BufReader, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Instant;

    const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n";

    fn req<'a>(m: &'a [Message]) -> ChatRequest<'a> {
        ChatRequest { model: "test", messages: m, max_tokens: 120, temperature: CHAT_TEMPERATURE, repeat_penalty: Some(CHAT_REPEAT_PENALTY), json: false, slot: None, stop: &[] }
    }

    fn ok(_: &str) -> Result<()> {
        Ok(())
    }

    #[test]
    fn streams_pieces_split_across_chunks() -> Result<()> {
        let l1 = r#"{"message":{"role":"assistant","content":"こん"},"done":false}"#;
        let l2 = r#"{"message":{"role":"assistant","content":"にちは"},"done":false}"#;
        let l3 = r#"{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","eval_count":3}"#;
        let all = format!("{l1}\n{l2}\n\n{l3}\n");
        // 行の途中・文字の途中（UTF-8 の 1 文字の中）でかたまりを切る
        let (a, b) = all.as_bytes().split_at(l1.len() + 9);
        let (b, c) = b.split_at(40);
        let mut parts = vec![(HEAD.as_bytes().to_vec(), Duration::ZERO)];
        for p in [a, b, c] {
            let mut v = format!("{:x}\r\n", p.len()).into_bytes();
            v.extend_from_slice(p);
            v.extend_from_slice(b"\r\n");
            parts.push((v, Duration::from_millis(5)));
        }
        parts.push((b"0\r\n\r\n".to_vec(), Duration::ZERO));
        let (url, h) = fake_server(parts);
        let mut c = OllamaClient::new(&url)?;
        c.options.insert("num_ctx".into(), json!(4096));
        let msgs = [Message::new(Role::System, "sys"), Message::new(Role::User, "やあ")];
        let mut got = Vec::new();
        let out = c.stream_chat(&req(&msgs), &CancelToken::new(), &mut |p| {
            got.push(p.to_string());
            Ok(())
        })?;
        assert_eq!(got, vec!["こん", "にちは"]);
        assert_eq!(out.text, "こんにちは");
        assert_eq!(out.finish, Finish::Done { reason: "stop".into() });
        assert_eq!(out.eval_count, 3);
        let sent: Value = serde_json::from_str(&h.join().unwrap())?;
        assert_eq!(sent["keep_alive"], "60m");
        assert_eq!(sent["think"], false);
        assert_eq!(sent["stream"], true);
        assert_eq!(sent["options"]["num_predict"], 120);
        assert_eq!(sent["options"]["repeat_penalty"], 1.1);
        assert_eq!(sent["options"]["num_ctx"], 4096);
        assert_eq!(sent["messages"][1]["role"], "user");
        assert_eq!(sent["messages"][1]["content"], "やあ");
        Ok(())
    }

    #[test]
    fn reports_error_lines_and_http_errors() -> Result<()> {
        let (url, h) = fake_server(vec![(format!("{HEAD}{}", String::from_utf8(chunk("{\"error\":\"model not found\"}\n")).unwrap()).into_bytes(), Duration::ZERO)]);
        let e = OllamaClient::new(&url)?.stream_chat(&req(&[]), &CancelToken::new(), &mut ok).unwrap_err();
        assert!(e.to_string().contains("model not found"), "{e}");
        h.join().unwrap();

        let body = "{\"error\":\"no such model\"}";
        let resp = format!("HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let (url, h) = fake_server(vec![(resp.into_bytes(), Duration::ZERO)]);
        let e = OllamaClient::new(&url)?.stream_chat(&req(&[]), &CancelToken::new(), &mut ok).unwrap_err();
        assert!(e.to_string().contains("404") && e.to_string().contains("no such model"), "{e}");
        h.join().unwrap();
        Ok(())
    }

    #[test]
    fn stream_ending_without_done_is_an_error() -> Result<()> {
        let line = "{\"message\":{\"content\":\"途中\"},\"done\":false}\n";
        let (url, h) = fake_server(vec![(format!("{HEAD}{}0\r\n\r\n", String::from_utf8(chunk(line)).unwrap()).into_bytes(), Duration::ZERO)]);
        let e = OllamaClient::new(&url)?.stream_chat(&req(&[]), &CancelToken::new(), &mut ok).unwrap_err();
        assert!(e.to_string().contains("done の前に"), "{e}");
        h.join().unwrap();
        Ok(())
    }

    /// 次の行を待っている最中に取り消すと、待たずに抜ける
    #[test]
    fn cancel_interrupts_a_blocked_read() -> Result<()> {
        let first = "{\"message\":{\"content\":\"あ\"},\"done\":false}\n";
        let (url, h) = fake_server(vec![
            (format!("{HEAD}{}", String::from_utf8(chunk(first)).unwrap()).into_bytes(), Duration::ZERO),
            (chunk("{\"message\":{\"content\":\"い\"},\"done\":true}\n"), Duration::from_secs(5)),
        ]);
        let c = OllamaClient::new(&url)?;
        let cancel = CancelToken::new();
        let t = Instant::now();
        let out = c.stream_chat(&req(&[]), &cancel, &mut |_| {
            let c2 = cancel.clone();
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(50));
                c2.cancel();
            });
            Ok(())
        })?;
        assert_eq!(out.finish, Finish::Cancelled);
        assert_eq!(out.text, "あ");
        assert!(t.elapsed() < Duration::from_millis(500), "{:?}", t.elapsed());
        drop(h);
        Ok(())
    }

    /// 受け取り側がエラーで抜けても、接続を閉じる（Ollama に生成を続けさせない）
    #[test]
    fn closes_the_connection_when_the_caller_fails() -> Result<()> {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", l.local_addr()?);
        let h = thread::spawn(move || -> bool {
            let (mut s, _) = l.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            read_request(&mut r);
            let line = "{\"message\":{\"content\":\"あ\"},\"done\":false}\n";
            s.write_all(format!("{HEAD}{}", String::from_utf8(chunk(line)).unwrap()).as_bytes()).unwrap();
            // 相手が閉じれば 0 バイトで返る。閉じなければ 2 秒で待ち切れになる
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            matches!(std::io::Read::read(&mut r, &mut [0u8; 16]), Ok(0))
        });
        let cancel = CancelToken::new();
        let e = OllamaClient::new(&url)?.stream_chat(&req(&[]), &cancel, &mut |_| bail!("止める")).unwrap_err();
        assert!(e.to_string().contains("止める"));
        assert!(h.join().unwrap(), "接続が閉じられていない");
        drop(cancel);
        Ok(())
    }

    #[test]
    fn cancelled_before_start_does_not_connect() -> Result<()> {
        let cancel = CancelToken::new();
        cancel.cancel();
        // つながらない先でもエラーにならない
        let out = OllamaClient::new("http://127.0.0.1:9")?.stream_chat(&req(&[]), &cancel, &mut ok)?;
        assert_eq!(out.finish, Finish::Cancelled);
        Ok(())
    }
}
