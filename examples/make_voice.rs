//! 参照音声（モノラル 16 bit PCM の WAV）から声（.speaker.safetensors）を作る。
//! CPU で動かす（12 秒の参照で 10 秒ほど）。
//! cargo run --release --example make_voice -- [--check ref.safetensors]
//!     <model.safetensors> <dacvae_encoder.safetensors> <参照.wav> <出力.speaker.safetensors>
//! --check は tools/export_dacvae_encoder.py が書いた PyTorch の参照と比べる。
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use koewa_core::audio::wav;
use koewa_core::tts::codec::DacvaeEncoder;
use koewa_core::tts::model::{ModelConfig, RfDit};
use koewa_core::tts::reference;
use koewa_core::tts::voice::{VOICE_FILE_SUFFIX, save};
use std::path::Path;

/// RoPE の表の長さ（参照は最大 30 秒 = 750 フレーム）
const MAX_SEQ: usize = 4096;

fn meta(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let buf = std::fs::read(path)?;
    let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
    Ok(m.metadata().clone().unwrap_or_default())
}

/// 差の最大と平均を出す（形が違えば長さも出す）
fn report(name: &str, got: &Tensor, want: &Tensor) -> Result<()> {
    if got.dims() != want.dims() {
        bail!("{name}: 形が違う {:?} と {:?}", got.dims(), want.dims());
    }
    let d = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?.abs()?;
    println!("{name}: 差の最大 {:.2e}・平均 {:.2e}", d.max_all()?.to_scalar::<f32>()?, d.mean_all()?.to_scalar::<f32>()?);
    Ok(())
}

fn main() -> Result<()> {
    let mut check = None;
    let mut files = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--check" => check = Some(val()?),
            _ if x.starts_with("--") => bail!("知らない引数: {x}"),
            _ => files.push(x),
        }
    }
    if files.len() != 4 {
        bail!("使い方: make_voice [--check ref.safetensors] <model> <encoder> <参照.wav> <出力{VOICE_FILE_SUFFIX}>");
    }
    if !files[3].ends_with(VOICE_FILE_SUFFIX) {
        bail!("出力の名前は *{VOICE_FILE_SUFFIX}: {}", files[3]);
    }
    let out = Path::new(&files[3]);
    if out.exists() {
        bail!("すでにある（上書きしない）: {}", out.display());
    }
    let dev = Device::Cpu;
    let model_meta = meta(&files[0])?;
    let config = model_meta.get("config_json").ok_or_else(|| anyhow::anyhow!("{} に config_json が無い（TTS のモデルを指定する）", files[0]))?;
    let cfg = ModelConfig::from_json(config)?;
    // SAFETY: 読み込み中に重みのファイルを書き換えない
    let model = RfDit::new(cfg, unsafe { VarBuilder::from_mmaped_safetensors(&[&files[0]], DType::F32, &dev)? }, MAX_SEQ)?;
    // SAFETY: 同上
    let encoder = DacvaeEncoder::new(unsafe { VarBuilder::from_mmaped_safetensors(&[&files[1]], DType::F32, &dev)? }, &meta(&files[1])?)?;

    let (samples, rate) = wav::decode_mono16(&std::fs::read(&files[2])?)?;
    let prepared = reference::prepare(&samples, rate, encoder.sample_rate)?;
    let latent = encoder.encode(&prepared)?;
    let mask = Tensor::ones((1, latent.dim(1)?), DType::U8, &dev)?;
    let (state, _) = model.encode_speaker(&latent, &mask)?;

    if let Some(path) = check {
        let want = candle_core::safetensors::load(&path, &dev)?;
        let wav_t = Tensor::from_vec(prepared.clone(), prepared.len(), &dev)?;
        report("前処理した波形", &wav_t, &want["wav"])?;
        report("潜在", &latent, &want["latent"])?;
        report("話者の状態", &state, &want["speaker_state"])?;
    }
    save(out, &state)?;
    println!("参照 {:.1} 秒 → {}（トークン {}）", prepared.len() as f64 / encoder.sample_rate as f64, out.display(), state.dim(1)?);
    Ok(())
}
