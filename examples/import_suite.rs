//! koewa-suite の記憶と履歴を取り込む（元のファイルは書き換えない。コピーを読む）。
//! cargo run --release --example import_suite -- <koewa-suite のフォルダ> [--config koewa.toml]
//! koewa-suite を閉じてから実行する（動いている間は、書きかけのファイルをコピーすることがある）。
use anyhow::{Result, anyhow, bail};
use koewa_core::config::Config;
use koewa_core::storage::import::import_into;
use std::path::PathBuf;

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).with_writer(std::io::stderr).init();
    let (mut config, mut suite) = (PathBuf::from("koewa.toml"), None);
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        match x.as_str() {
            "--config" => config = it.next().ok_or_else(|| anyhow!("--config の値が無い"))?.into(),
            _ if suite.is_none() && !x.starts_with("--") => suite = Some(PathBuf::from(x)),
            _ => bail!("使い方: import_suite <koewa-suite> [--config koewa.toml]"),
        }
    }
    let suite = suite.ok_or_else(|| anyhow!("使い方: import_suite <koewa-suite> [--config koewa.toml]"))?;
    let cfg = Config::load(&config)?;
    let r = import_into(&cfg, &suite)?;
    println!("{}", r.summary());
    println!("コピーの場所: {}", r.copy_dir.display());
    if let Some(b) = &r.backup {
        println!("取り込む前の DB: {}", b.display());
    }
    println!("DB: {}", cfg.db_path().display());
    Ok(())
}
