//! candle 版 RF-DiT と PyTorch 版の出力を比べる。
//! cargo run --release --example check_rfdit -- <model.safetensors> <rfdit_ref.safetensors>
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use koewa_core::tts::model::{EncodedConditions, ModelConfig, RfDit};
use koewa_core::tts::sampler::{SamplerConfig, sample_euler_rf_cfg};

fn max_diff(a: &Tensor, b: &Tensor) -> Result<(f32, f32)> {
    let d = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?.abs()?;
    let scale = b.abs()?.mean_all()?.to_scalar::<f32>()?;
    Ok((d.max_all()?.to_scalar::<f32>()?, scale))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dev = Device::Cpu;
    let meta = {
        let buf = std::fs::read(&args[1])?;
        let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
        m.metadata().as_ref().unwrap()["config_json"].clone()
    };
    let cfg = ModelConfig::from_json(&meta)?;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&args[1]], DType::F32, &dev)? };
    let model = RfDit::new(cfg, vb, 4096)?;
    let r = candle_core::safetensors::load(&args[2], &dev)?;
    let ids = r["ids"].to_dtype(DType::U32)?;
    let tmask = &r["text_mask"];
    let ts = model.encode_text(&ids, tmask)?;
    let (ss, sm) = model.encode_speaker(&r["ref"], &r["ref_mask"])?;
    println!("text_state    max|diff|={:?}", max_diff(&ts, &r["text_state"])?);
    println!("speaker_state max|diff|={:?}", max_diff(&ss, &r["speaker_state"])?);
    let c = EncodedConditions { text_state: ts, text_mask: tmask.clone(), speaker_state: ss, speaker_mask: sm };
    let kv = model.build_context_kv(&c)?;
    let t0 = std::time::Instant::now();
    let v = model.forward(&r["x_t"], &r["t"], &c, &kv, None, None)?;
    println!("v             max|diff|={:?}  ({:?})", max_diff(&v, &r["v"])?, t0.elapsed());
    let t0 = std::time::Instant::now();
    let lat = sample_euler_rf_cfg(&model, &c, &r["x0"], &SamplerConfig::default())?;
    println!("latent(8step) max|diff|={:?}  ({:?})", max_diff(&lat, &r["latent"])?, t0.elapsed());
    if args.len() > 3 {
        let buf = std::fs::read(&args[3])?;
        let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
        let meta = m.metadata().clone().ok_or_else(|| anyhow::anyhow!("{} に metadata が無い", args[3]))?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&args[3]], DType::F32, &dev)? };
        let dec = koewa_core::tts::codec::DacvaeDecoder::new(vb, &meta)?;
        let t0 = std::time::Instant::now();
        let need = |k: &str| r.get(k).ok_or_else(|| anyhow::anyhow!(
            "参照に {k} が無い。dump_rfdit_ref.py の後に export_dacvae_decoder.py を参照つきで実行し直す"));
        let wav = dec.decode(need("dec_latent")?)?;
        println!("wav {:?}      max|diff|={:?}  ({:?})", wav.dims(), max_diff(&wav, need("wav")?)?, t0.elapsed());
    }
    Ok(())
}
