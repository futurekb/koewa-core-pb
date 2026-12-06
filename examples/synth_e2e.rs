//! koewa-suite が作ったサンプラーへの入力（tools/dump_e2e_ref.py）から candle 版で合成し、WAV に書く。
//! cargo run --release --example synth_e2e -- <model.safetensors> <dacvae_decoder.safetensors> <e2e_ref.safetensors> <出力.wav>
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use koewa_core::tts::codec::DacvaeDecoder;
use koewa_core::tts::model::{EncodedConditions, ModelConfig, RfDit};
use koewa_core::tts::sampler::{SamplerConfig, sample_euler_rf_cfg};

fn meta(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let buf = std::fs::read(path)?;
    let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
    Ok(m.metadata().clone().unwrap_or_default())
}

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    Ok((a - b)?.abs()?.max_all()?.to_scalar::<f32>()?)
}

fn write_wav(path: &str, wav: &Tensor, sr: u32) -> Result<()> {
    let s: Vec<f32> = wav.flatten_all()?.to_vec1()?;
    let mut out = Vec::with_capacity(44 + s.len() * 2);
    let data_len = u32::try_from(s.len() * 2).ok().filter(|n| n.checked_add(36).is_some())
        .ok_or_else(|| anyhow::anyhow!("WAV が長すぎる（4GB を超える）"))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for x in s {
        out.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dev = Device::Cpu;
    let cfg = ModelConfig::from_json(&meta(&a[1])?["config_json"])?;
    let model = RfDit::new(cfg, unsafe { VarBuilder::from_mmaped_safetensors(&[&a[1]], DType::F32, &dev)? }, 4096)?;
    let dec = DacvaeDecoder::new(unsafe { VarBuilder::from_mmaped_safetensors(&[&a[2]], DType::F32, &dev)? }, &meta(&a[2])?)?;
    let r = candle_core::safetensors::load(&a[3], &dev)?;

    let t0 = std::time::Instant::now();
    let text_mask = r["text_mask"].clone();
    let text_state = model.encode_text(&r["ids"].to_dtype(DType::U32)?, &text_mask)?;
    let (speaker_state, speaker_mask) = model.encode_speaker(&r["ref"], &r["ref_mask"])?;
    let c = EncodedConditions { text_state, text_mask, speaker_state, speaker_mask };
    let t1 = t0.elapsed();
    let lat = sample_euler_rf_cfg(&model, &c, &r["x0"], &SamplerConfig::default())?;
    let t2 = t0.elapsed();
    let wav = dec.decode(&model.cfg.unpatchify(&lat)?)?;
    let t3 = t0.elapsed();
    println!("latent max|diff|={}  wav max|diff|={}", max_diff(&lat, &r["latent"])?, max_diff(&wav, &r["wav"])?);
    println!("条件 {:?} / サンプリング {:?} / デコード {:?}（CPU・fp32）", t1, t2 - t1, t3 - t2);
    write_wav(&a[4], &wav, dec.sample_rate)?;
    println!("wrote {} ({:.2} 秒)", a[4], wav.dim(2)? as f32 / dec.sample_rate as f32);
    Ok(())
}
