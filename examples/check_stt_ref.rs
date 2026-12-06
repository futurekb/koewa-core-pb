//! tools/dump_stt_ref.py が書いた値（koewa-suite の前処理と faster-whisper のメル）と、candle 版を比べる。
//! cargo run --release --example check_stt_ref -- <ref.safetensors>
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use koewa_core::stt::mel::MelExtractor;
use koewa_core::stt::preprocess::{PrepareOptions, prepare};

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn vec1(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).ok_or_else(|| anyhow::anyhow!("使い方: check_stt_ref <ref.safetensors>"))?;
    let r = candle_core::safetensors::load(&path, &Device::Cpu)?;
    let get = |k: &str| r.get(k).ok_or_else(|| anyhow::anyhow!("{path}: {k} が無い"));
    let audio = vec1(get("audio")?)?;
    let want_prep = vec1(get("prepared")?)?;
    let want_mel = get("mel")?;
    let (n_mels, frames) = want_mel.dims2()?;

    let prep = prepare(&audio, 16_000, &PrepareOptions::default());
    println!("前処理: 長さ {} / {}、差の最大 {:.3e}", prep.len(), want_prep.len(), max_diff(&prep, &want_prep));

    let ex = MelExtractor::new(n_mels);
    println!("フィルタ: 差の最大 {:.3e}", max_diff(ex.filters(), &vec1(get("filters")?)?));
    // 前処理の差を混ぜないよう、メルは koewa-suite の前処理の結果から作る
    let mel = ex.compute(&want_prep)?;
    let want = vec1(want_mel)?;
    let d = max_diff(&mel.data, &want);
    let mean = mel.data.iter().zip(&want).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / want.len() as f64;
    println!("メル: {} × {} / {} × {}、差の最大 {d:.3e}・平均 {mean:.3e}", mel.n_mels, mel.frames, n_mels, frames);
    Ok(())
}
