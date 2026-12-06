//! 記憶の思い出し（ベクトル。#105）を、本物の重みと DB で確かめる。DB は書き換える（版 4 への移行とベクトル）ので、必ず写しを渡す。
//!
//! cargo run --release --example check_recall -- <ruri-v3-30m のフォルダ> <DB の写し> <声> "問い1" "問い2" ...
//!
//! 埋め戻しが終わるまで待ってから、問いごとに思い出したもの（facts と昔の往復）と時間を出す。

use anyhow::{Context, Result};
use koewa_core::recall::{Recall, RecallConfig};
use koewa_core::storage::Store;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// 返答の依頼のときと同じ、思い出しから除く新しい往復の数
const EXCLUDE_RECENT: usize = 16;

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).init();
    let mut args = std::env::args().skip(1);
    let usage = "usage: check_recall <embedding_dir> <db copy> <voice> <query>...";
    let embedding_dir = PathBuf::from(args.next().context(usage)?);
    let db_path = PathBuf::from(args.next().context(usage)?);
    let voice = args.next().context(usage)?;
    let queries: Vec<String> = args.collect();
    let model_id = koewa_core::recall::embed::Embedder::load(&embedding_dir)?.model_id;
    let mut recall = Recall::spawn(RecallConfig { embedding_dir, db_path: db_path.clone(), voice: voice.clone(), recall_exchanges: 2, min_score: 0.5, associate: false })?;
    recall.set_may_index(true);
    let t = Instant::now();
    let store = Store::open(&db_path)?;
    loop {
        std::thread::sleep(Duration::from_secs(2));
        let left = store.pending_embeddings(&model_id, &voice, 1_000_000)?.len();
        println!("埋め戻し: 残り {left} 件（{:.0} 秒）", t.elapsed().as_secs_f64());
        if left == 0 {
            break;
        }
    }
    // 最後の探し直しで索引に入るのを待つ
    std::thread::sleep(Duration::from_secs(6));
    recall.set_may_index(false);
    for q in &queries {
        let t = Instant::now();
        recall.begin(q, EXCLUDE_RECENT);
        let r = recall.wait(q, EXCLUDE_RECENT, Duration::from_millis(1_000));
        println!("\n問い「{q}」（{:.1} ms）", t.elapsed().as_secs_f64() * 1e3);
        match r {
            Some(r) => {
                for f in r.facts_ranked.iter().take(6) {
                    println!("  facts: {f}");
                }
                for e in &r.episodes {
                    println!("  往復: {} 相手「{}」 自分「{}」", e.date, e.user, e.reply);
                }
            }
            None => println!("  （思い出せなかった）"),
        }
    }
    Ok(())
}
