//! CLI で会話する（マイクで話しかけ、スピーカーで返事を聞く）。止めるときは Ctrl+C。
//! cargo run --release --features cudnn --example talk -- [--config koewa.toml] [--device cuda]
//! 設定ファイルの見本は koewa.example.toml。llama-server はこのプロセスと一緒に止まる。
use anyhow::{Result, bail};
use koewa_core::audio::output::Volume;
use koewa_core::config::Config;
use koewa_core::conversation::talk::{TalkEvent, run};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(std::io::stderr)
        .init();
    let (mut config, mut device) = (PathBuf::from("koewa.toml"), "cuda".to_string());
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--config" => config = val()?.into(),
            "--device" => device = val()?,
            _ => bail!("使い方: talk [--config koewa.toml] [--device cuda]"),
        }
    }
    let cfg = Config::load(&config)?;
    let t0 = Instant::now();
    let stop = Arc::new(AtomicBool::new(false));
    run(&cfg, &device, stop, Volume::default(), &mut |ev| {
        let t = t0.elapsed().as_secs_f64();
        match ev {
            TalkEvent::Ready { gpu_mib } => {
                let mem = gpu_mib.map(|m| format!("（GPU 使用 {m} MiB）")).unwrap_or_default();
                println!("[{t:7.1}] 準備できた{mem}。話しかけてください");
            }
            TalkEvent::State(s) => tracing::debug!("状態: {s:?}"),
            TalkEvent::User(text) => println!("[{t:7.1}] あなた: {text}"),
            TalkEvent::Dropped { text, reason } => println!("[{t:7.1}] （捨てた: {text:?}・{reason}）"),
            TalkEvent::Reply(text) => println!("[{t:7.1}] AI    : {text}"),
            TalkEvent::Interrupted { heard } => println!("[{t:7.1}] （遮られた。聞こえたところまで: {heard:?}）"),
            TalkEvent::Timing(line) => println!("[{t:7.1}]   {line}"),
            TalkEvent::Info(i) => println!("[{t:7.1}] {i}"),
            TalkEvent::Warning(w) => println!("[{t:7.1}] 警告: {w}"),
        }
    })
}
