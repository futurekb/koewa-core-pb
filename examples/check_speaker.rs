//! 声紋のモデル（#120）の Python 版との一致を確かめる。
//! tools/dump_speaker_ref.py が書いた音（16 kHz にしたもの）から、フィルタバンクとベクトルを作り、差の最大値を出す。
//! cargo run --release --example check_speaker -- <model.onnx> <ref.safetensors>

use anyhow::{Context, Result};
use koewa_core::speaker::embed::{Embed, Embedder, dot};
use safetensors::SafeTensors;

fn floats(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("{name} が無い"))?;
    Ok(t.data().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "使い方: check_speaker <model.onnx> <ref.safetensors>");
    let bytes = std::fs::read(&args[2])?;
    let st = SafeTensors::deserialize(&bytes)?;
    let audio = floats(&st, "audio")?;
    let mut emb = Embedder::load(args[1].as_ref())?;

    let ours: Vec<f32> = emb.features(&audio).into_iter().flatten().collect();
    let theirs = floats(&st, "fbank")?;
    anyhow::ensure!(ours.len() == theirs.len(), "フレーム数が違う: {} と {}", ours.len() / 80, theirs.len() / 80);
    println!("fbank: {} フレーム・差の最大 {:.2e}", ours.len() / 80, max_diff(&ours, &theirs));

    let t0 = std::time::Instant::now();
    let e = emb.embed(&audio)?;
    let took = t0.elapsed();
    let r = floats(&st, "embedding")?;
    println!("ベクトル: 差の最大 {:.2e}・一致 {:.6}・{:.1} ms（{:.1} 秒の音）", max_diff(&e, &r), dot(&e, &r), took.as_secs_f64() * 1e3, audio.len() as f64 / 16_000.0);
    for sec in [0.5, 1.0, 2.0] {
        let n = ((sec * 16_000.0) as usize).min(audio.len());
        let t0 = std::time::Instant::now();
        emb.embed(&audio[..n])?;
        println!("  {sec:.1} 秒の音のベクトル: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}
