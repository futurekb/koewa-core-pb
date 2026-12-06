//! 手元の LLM サーバ（Ollama・llama-server）との HTTP/1.1。標準の TcpStream で書く（https は扱わない）。
//! - 取り消し（CancelToken::cancel）は、読み込みを短い間隔（POLL_INTERVAL）で区切って印を見て抜ける。
//!   Windows では別のスレッドからソケットを shutdown しても、待っている recv は起きないため。
//! - 本文を読み終えた・エラーで抜けた・取り消した、どの場合も手放すときに接続を閉じる。
//!   接続が切れるとサーバ側の生成も止まる（GPU がすぐ空く）。
//! - 相手は手元のサーバだけで、取り消しのためにソケットを直接持ちたいので、HTTP のライブラリは使わない。

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// 接続を待つ上限
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// エラーの本文を見せる長さ（文字）
const ERROR_DETAIL_CHARS: usize = 200;
/// 応答のヘッダの上限（バイト）。これより長いのは相手が違う
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// エラーの応答の本文を読む上限（バイト）
const MAX_ERROR_BODY_BYTES: u64 = 4096;
/// URL にポートが無いとき
const HTTP_PORT: u16 = 80;
/// 取り消しを見る間隔（読み込みをこの長さで区切る）
const POLL_INTERVAL: Duration = Duration::from_millis(50);

/// 返答の取り消し。複製して別のスレッドから cancel() する。1 回の依頼ごとに新しく作る
#[derive(Clone, Default)]
pub struct CancelToken(Arc<CancelInner>);

#[derive(Default)]
struct CancelInner {
    cancelled: AtomicBool,
    socket: Mutex<Option<TcpStream>>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    /// 取り消す。接続を閉じてサーバに生成をやめさせる。読み込み中の依頼は POLL_INTERVAL 以内に抜ける
    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::SeqCst);
        if let Some(s) = self.0.socket.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            && let Err(e) = s.shutdown(Shutdown::Both)
        {
            // もう閉じていれば NotConnected になる。それ以外は知らせておく
            if e.kind() != std::io::ErrorKind::NotConnected {
                tracing::warn!("LLM サーバの接続を閉じられない: {e}");
            }
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    /// 読み込みに使うソケットを預ける（cancel で接続を閉じられるように）
    fn attach(&self, s: &TcpStream) -> Result<()> {
        *self.0.socket.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.try_clone()?);
        Ok(())
    }
}

/// 相手のサーバ（http://host:port）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub host: String,
    pub port: u16,
    /// エラーの文に出す名前（"Ollama" など）
    pub label: &'static str,
}

impl Endpoint {
    /// "http://host[:port][/]"。localhost は 127.0.0.1 に読み替える
    /// （Ollama・llama-server は IPv4 で待つが、Windows は localhost を先に ::1 に解決し、つながらずに 2 秒ほど待ってから IPv4 に戻る）
    pub fn parse(url: &str, label: &'static str) -> Result<Self> {
        let (host, port) = parse_base_url(url)?;
        Ok(Self { host, port, label })
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    /// GET して (ステータス, 本文)。200 以外もエラーにしない（/health の 503 を見るため）
    pub fn get(&self, path: &str, timeout: Duration) -> Result<(u16, String)> {
        let req = format!("GET {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n", self.host, self.port);
        let (status, mut body) = self.request(req.as_bytes(), timeout, None)?;
        let mut s = String::new();
        body.read_to_string(&mut s).with_context(|| format!("{} の応答を読めない（{path}）", self.label))?;
        Ok((status, s))
    }

    /// GET して JSON を返す（200 以外はエラー）
    pub fn get_json(&self, path: &str, timeout: Duration) -> Result<Value> {
        let (status, s) = self.get(path, timeout)?;
        if status != 200 {
            bail!("{} がエラーを返した（{status}・{path}）: {}", self.label, detail(&s));
        }
        serde_json::from_str(&s).with_context(|| format!("{} の応答を解釈できない（{path}）", self.label))
    }

    /// JSON を POST し、200 なら本文を読むものを返す。timeout は次のデータを待つ上限
    pub fn post_json(&self, path: &str, body: &Value, timeout: Duration, cancel: Option<&CancelToken>) -> Result<Box<dyn Read + Send>> {
        let body = body.to_string();
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            body.len()
        );
        let mut req = head.into_bytes();
        req.extend_from_slice(body.as_bytes());
        let (status, body) = self.request(&req, timeout, cancel)?;
        if status != 200 {
            let mut s = String::new();
            if let Err(e) = body.take(MAX_ERROR_BODY_BYTES).read_to_string(&mut s) {
                tracing::warn!("{} のエラーの本文を読めない: {e}", self.label);
            }
            bail!("{} がエラーを返した（{status}）: {}", self.label, detail(&s));
        }
        Ok(body)
    }

    /// 依頼を送り、ステータスと本文を読むもの（chunked なら解いて）を返す
    fn request(&self, req: &[u8], timeout: Duration, cancel: Option<&CancelToken>) -> Result<(u16, Box<dyn Read + Send>)> {
        let (url, label) = (self.base_url(), self.label);
        let addr = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .with_context(|| format!("{label} の場所を引けない（{url}）"))?
            .next()
            .ok_or_else(|| anyhow!("{label} の場所を引けない（{url}）"))?;
        let mut s = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
            .with_context(|| format!("{label} に接続できない（{url}）。起動しているか確認する"))?;
        s.set_read_timeout(Some(POLL_INTERVAL))?;
        s.set_nodelay(true)?;
        if let Some(c) = cancel {
            c.attach(&s)?;
        }
        s.write_all(req).with_context(|| format!("{label} に送れない（{url}）"))?;
        let mut r = BufReader::new(Polled { s, cancel: cancel.cloned(), timeout, label });
        let (status, headers) = read_head(&mut r, label)?;
        let chunked = headers.iter().any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));
        let length = headers.iter().find(|(k, _)| k == "content-length").and_then(|(_, v)| v.trim().parse::<u64>().ok());
        let body: Box<dyn Read + Send> = match (chunked, length) {
            (true, _) => Box::new(Chunked::new(r)),
            (false, Some(n)) => Box::new(r.take(n)),
            (false, None) => Box::new(r),
        };
        Ok((status, body))
    }
}

/// 行の読み込みの終わり方
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinesEnd {
    /// f が false を返した（終わりの印を見た）
    Stopped,
    /// 取り消した
    Cancelled,
    /// 本文が終わった（終わりの印の前に）
    Eof,
}

/// 本文を 1 行ずつ（末尾の改行を除いて）f に渡す。空の行も渡す。f が false を返したら止める
pub fn for_each_line(
    body: Box<dyn Read + Send>,
    cancel: &CancelToken,
    label: &str,
    mut f: impl FnMut(&str) -> Result<bool>,
) -> Result<LinesEnd> {
    let mut r = BufReader::new(body);
    let mut line = String::new();
    loop {
        line.clear();
        let n = match r.read_line(&mut line) {
            Ok(n) => n,
            Err(_) if cancel.is_cancelled() => return Ok(LinesEnd::Cancelled),
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => bail!("{label} の応答が UTF-8 ではない: {e}"),
            Err(e) => bail!("{label} の応答が途切れた: {e}"),
        };
        if cancel.is_cancelled() {
            return Ok(LinesEnd::Cancelled);
        }
        if n == 0 {
            return Ok(LinesEnd::Eof);
        }
        if !f(line.trim_end_matches(['\r', '\n']))? {
            return Ok(LinesEnd::Stopped);
        }
    }
}

fn detail(s: &str) -> String {
    s.chars().take(ERROR_DETAIL_CHARS).collect::<String>().trim().to_string()
}

/// 読み込みを POLL_INTERVAL ごとに区切り、取り消しと待ち時間を見るソケット。
/// 待ち時間切れのときは何も読んでいないので、読み直しても本文はずれない
struct Polled {
    s: TcpStream,
    cancel: Option<CancelToken>,
    /// 次のデータを待つ上限
    timeout: Duration,
    label: &'static str,
}

/// どの抜け方（読み終えた・エラー・取り消し）でも、手放すときに接続を閉じる。
/// CancelToken がソケットの複製を持っているので、drop だけでは FIN が送られず、サーバが生成を続けてしまう
impl Drop for Polled {
    fn drop(&mut self) {
        if let Err(e) = self.s.shutdown(Shutdown::Both)
            && e.kind() != std::io::ErrorKind::NotConnected
        {
            tracing::warn!("{} の接続を閉じられない: {e}", self.label);
        }
    }
}

impl Read for Polled {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        use std::io::{Error, ErrorKind};
        let start = std::time::Instant::now();
        loop {
            if self.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
                return Err(Error::other("取り消した"));
            }
            match self.s.read(buf) {
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                    if start.elapsed() >= self.timeout {
                        return Err(Error::new(ErrorKind::TimedOut, format!("{} が {} 秒応答しない", self.label, self.timeout.as_secs())));
                    }
                }
                r => return r,
            }
        }
    }
}

/// "http://host[:port][/]" → (host, port)。localhost は 127.0.0.1 に
fn parse_base_url(url: &str) -> Result<(String, u16)> {
    let rest = url.trim().trim_end_matches('/');
    let rest = match rest.split_once("://") {
        Some(("http", r)) => r,
        Some((scheme, _)) => bail!("LLM サーバの URL は http だけ（{scheme} は未対応）: {url}"),
        None => rest,
    };
    if rest.contains('/') {
        bail!("LLM サーバの URL にパスは付けない: {url}");
    }
    // IPv6 の [::1] 形式は扱わない（手元のサーバは IPv4 で待つ）
    let (host, port) = match rest.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse::<u16>().with_context(|| format!("LLM サーバの URL のポートが読めない: {url}"))?),
        None => (rest.to_string(), HTTP_PORT),
    };
    if host.is_empty() {
        bail!("LLM サーバの URL にホストが無い: {url}");
    }
    let host = if host.eq_ignore_ascii_case("localhost") { "127.0.0.1".to_string() } else { host };
    Ok((host, port))
}

/// ステータス行とヘッダを読む。ヘッダ名は小文字にする
fn read_head(r: &mut impl BufRead, label: &str) -> Result<(u16, Vec<(String, String)>)> {
    let mut line = String::new();
    let mut total = 0;
    let mut next = |line: &mut String| -> Result<()> {
        line.clear();
        let n = r.read_line(line).with_context(|| format!("{label} の応答を読めない"))?;
        total += n;
        if n == 0 {
            bail!("{label} の応答がヘッダの途中で終わった");
        }
        if total > MAX_HEADER_BYTES {
            bail!("{label} の応答のヘッダが長すぎる");
        }
        Ok(())
    };
    next(&mut line)?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("HTTP の応答ではない: {}", line.trim()))?;
    let mut headers = Vec::new();
    loop {
        next(&mut line)?;
        let l = line.trim_end();
        if l.is_empty() {
            return Ok((status, headers));
        }
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
}

/// Transfer-Encoding: chunked の本文を解く
struct Chunked<R> {
    r: R,
    /// いまのかたまりの残り
    left: u64,
    done: bool,
}

impl<R: BufRead> Chunked<R> {
    fn new(r: R) -> Self {
        Self { r, left: 0, done: false }
    }
}

impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        use std::io::{Error, ErrorKind};
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            let mut size = String::new();
            if self.r.read_line(&mut size)? == 0 {
                return Err(Error::new(ErrorKind::UnexpectedEof, "chunked の本文が途中で終わった"));
            }
            let hex = size.trim().split(';').next().unwrap_or("");
            self.left = u64::from_str_radix(hex, 16)
                .map_err(|_| Error::new(ErrorKind::InvalidData, format!("chunked の大きさが読めない: {:?}", size.trim())))?;
            if self.left == 0 {
                // 後ろのヘッダ（あれば）と最後の空行を読み捨てる
                let mut l = String::new();
                while self.r.read_line(&mut l)? > 0 && !l.trim().is_empty() {
                    l.clear();
                }
                self.done = true;
                return Ok(0);
            }
        }
        let want = buf.len().min(self.left as usize);
        let n = self.r.read(&mut buf[..want])?;
        if n == 0 {
            return Err(Error::new(ErrorKind::UnexpectedEof, "chunked の本文が途中で終わった"));
        }
        self.left -= n as u64;
        if self.left == 0 {
            let mut crlf = [0u8; 2];
            self.r.read_exact(&mut crlf)?;
            if &crlf != b"\r\n" {
                return Err(Error::new(ErrorKind::InvalidData, "chunked のかたまりの後ろに CRLF が無い"));
            }
        }
        Ok(n)
    }
}

/// テスト用の偽のサーバ（Ollama・llama-server のテストで使う）
#[cfg(test)]
pub(crate) mod testing {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    /// 1 回だけ受けて、依頼の本文を返し、parts を順に（待ってから）書く
    pub fn fake_server(parts: Vec<(Vec<u8>, Duration)>) -> (String, thread::JoinHandle<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let h = thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let body = read_request(&mut r);
            for (p, wait) in parts {
                thread::sleep(wait);
                if s.write_all(&p).is_err() {
                    break;
                }
                let _ = s.flush();
            }
            body
        });
        (url, h)
    }

    /// 依頼のヘッダを読み飛ばして本文を返す
    pub fn read_request(r: &mut impl BufRead) -> String {
        let mut len = 0usize;
        loop {
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            if l.trim().is_empty() {
                break;
            }
            if let Some((k, v)) = l.split_once(':')
                && k.trim().eq_ignore_ascii_case("content-length")
            {
                len = v.trim().parse().unwrap();
            }
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body).unwrap();
        String::from_utf8(body).unwrap()
    }

    pub fn chunk(s: &str) -> Vec<u8> {
        format!("{:x}\r\n{s}\r\n", s.len()).into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use std::time::Instant;

    #[test]
    fn parses_base_urls() -> Result<()> {
        assert_eq!(parse_base_url("http://localhost:11434/")?, ("127.0.0.1".into(), 11434));
        assert_eq!(parse_base_url("192.168.1.5:8080")?, ("192.168.1.5".into(), 8080));
        assert_eq!(parse_base_url("http://ollama.lan")?, ("ollama.lan".into(), 80));
        assert!(parse_base_url("https://x:1").is_err());
        assert!(parse_base_url("http://x:1/api").is_err());
        assert!(parse_base_url("http://x:port").is_err());
        Ok(())
    }

    #[test]
    fn decodes_chunked_with_extensions_and_trailers() -> Result<()> {
        let raw = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: a\r\n\r\n";
        let mut s = String::new();
        Chunked::new(&raw[..]).read_to_string(&mut s)?;
        assert_eq!(s, "hello world");
        let mut bad = String::new();
        assert!(Chunked::new(&b"5\r\nhelloXX0\r\n\r\n"[..]).read_to_string(&mut bad).is_err());
        Ok(())
    }

    #[test]
    fn get_returns_non_200_status() -> Result<()> {
        let body = "{\"error\":{\"message\":\"Loading model\"}}";
        let resp = format!("HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        let (url, h) = fake_server(vec![(resp.into_bytes(), Duration::ZERO)]);
        let (status, s) = Endpoint::parse(&url, "test")?.get("/health", Duration::from_secs(2))?;
        assert_eq!((status, s.as_str()), (503, body));
        h.join().unwrap();
        Ok(())
    }

    /// 次のデータを待っている最中に取り消すと、待たずに抜ける
    #[test]
    fn cancel_interrupts_a_blocked_read() -> Result<()> {
        let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        let (url, h) = fake_server(vec![(head.as_bytes().to_vec(), Duration::ZERO), (chunk("x"), Duration::from_secs(5))]);
        let cancel = CancelToken::new();
        let mut body = Endpoint::parse(&url, "test")?.post_json("/", &serde_json::json!({}), Duration::from_secs(60), Some(&cancel))?;
        let c2 = cancel.clone();
        thread_cancel(c2, Duration::from_millis(50));
        let t = Instant::now();
        assert!(body.read(&mut [0u8; 4]).is_err());
        assert!(t.elapsed() < Duration::from_millis(500), "{:?}", t.elapsed());
        drop(h);
        Ok(())
    }

    fn thread_cancel(c: CancelToken, after: Duration) {
        std::thread::spawn(move || {
            std::thread::sleep(after);
            c.cancel();
        });
    }
}
