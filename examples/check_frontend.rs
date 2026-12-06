//! 正規化・トークン化・長さの予測が koewa-suite と同じ値になるかを確かめる（tools/dump_frontend_ref.py の出力と比べる）。
//! CPU・fp32 で動かす。
//! cargo run --release --example check_frontend -- <model.safetensors> <dacvae_decoder.safetensors> <tokenizer のフォルダ>
//!     <声.speaker.safetensors> <frontend_ref.json> <frontend_ref.safetensors>
use anyhow::{Result, bail};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use koewa_core::tts::codec::DacvaeDecoder;
use koewa_core::tts::frontend::{TextTokenizer, prepare_text};
use koewa_core::tts::model::{ModelConfig, RfDit};
use koewa_core::tts::synth::{SynthOptions, Synthesizer};
use koewa_core::tts::voice::Voice;
use std::path::Path;

fn meta(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let buf = std::fs::read(path)?;
    let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
    Ok(m.metadata().clone().unwrap_or_default())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 7 {
        bail!("使い方: check_frontend <model> <decoder> <tokenizer のフォルダ> <声> <ref.json> <ref.safetensors>");
    }
    let dev = Device::Cpu;
    let cfg = ModelConfig::from_json(&meta(&a[1])?["config_json"])?;
    let model = RfDit::new(cfg, unsafe { VarBuilder::from_mmaped_safetensors(&[&a[1]], DType::F32, &dev)? }, 4096)?;
    let dec = DacvaeDecoder::new(unsafe { VarBuilder::from_mmaped_safetensors(&[&a[2]], DType::F32, &dev)? }, &meta(&a[2])?)?;
    let tok = TextTokenizer::from_dir(Path::new(&a[3]))?;
    let voice = Voice::load(Path::new(&a[4]), model.cfg.speaker_dim, DType::F32, &dev)?;
    let syn = Synthesizer::new(model, dec, tok)?;

    let refj: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[5])?)?;
    let r = candle_core::safetensors::load(&a[6], &dev)?;
    let ids = r["ids"].to_dtype(DType::I64)?.to_vec2::<i64>()?;
    let masks = r["mask"].to_vec2::<u8>()?;
    let log_frames = r["log_frames"].to_vec1::<f32>()?;
    let max_len = refj["max_text_len"].as_u64().unwrap_or(0) as usize;
    if max_len != syn.model.cfg.max_text_len {
        bail!("max_text_len が違う: ref {max_len} / candle {}", syn.model.cfg.max_text_len);
    }

    let opt = SynthOptions::default();
    let (mut bad_text, mut bad_ids, mut bad_steps) = (0, 0, 0);
    let mut max_log_diff = 0f32;
    let rows = refj["sentences"].as_array().ok_or_else(|| anyhow::anyhow!("ref.json に sentences が無い"))?;
    for (i, row) in rows.iter().enumerate() {
        let raw = row["raw"].as_str().unwrap_or_default();
        let want_norm = row["normalized"].as_str().unwrap_or_default();
        let norm = prepare_text(raw)?;
        if norm != want_norm {
            bad_text += 1;
            println!("[{i}] 正規化が違う: {raw:?} → candle {norm:?} / python {want_norm:?}");
        }
        let enc = syn.tokenizer.encode(&norm, max_len)?;
        let want_ids: Vec<u32> = ids[i].iter().map(|&x| x as u32).collect();
        if enc.ids != want_ids || enc.mask != masks[i] {
            bad_ids += 1;
            let n = masks[i].iter().filter(|&&m| m == 1).count();
            println!("[{i}] トークンが違う: {norm:?}\n  candle {:?}\n  python {:?}", &enc.ids[..n.min(20)], &want_ids[..n.min(20)]);
        }
        let (_, cond) = syn.encode(raw, &voice)?;
        let dp = syn.model.duration.as_ref().unwrap();
        let got = dp.predict_log_frames(&cond.text_state, &cond.text_mask, Some(&cond.speaker_state))?.to_vec1::<f32>()?[0];
        let d = (got - log_frames[i]).abs();
        max_log_diff = max_log_diff.max(d);
        let steps = syn.latent_steps(&cond, &opt)?;
        let want_steps = row["latent_steps"].as_u64().unwrap_or(0) as usize;
        if steps != want_steps {
            bad_steps += 1;
            println!("[{i}] フレーム数が違う: {norm:?} candle {steps} / python {want_steps}（log の差 {d:.2e}）");
        }
    }
    println!(
        "{} 文: 正規化の違い {bad_text} / トークンの違い {bad_ids} / フレーム数の違い {bad_steps} / log フレーム数の差の最大 {max_log_diff:.2e}",
        rows.len()
    );
    Ok(())
}
