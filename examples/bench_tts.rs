//! TTS の速度・VRAM・PyTorch 版との差を測る（RTX 3060 の実機向け）。
//!
//! cargo run --release --features cuda --example bench_tts -- \
//!     --device cuda --dtype bf16 --runs 5 \
//!     model.safetensors dacvae_decoder.safetensors e2e_ref.safetensors outputs/bench.wav
//!
//! e2e_ref.safetensors は tools/dump_e2e_ref.py で作る（文と参照音声は koewa-suite 側で決める）。
//! 差は fp32 の PyTorch 版（CPU）との比較。bf16 では差が大きくなるので、数字と音の両方で見る。
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use koewa_core::device::{gpu_memory, parse_device, parse_dtype};
use koewa_core::tts::codec::DacvaeDecoder;
use koewa_core::tts::model::{EncodedConditions, ModelConfig, RfDit};
use koewa_core::tts::sampler::{SamplerConfig, sample_euler_rf_cfg};
use std::time::{Duration, Instant};

struct Args {
    device: String,
    dtype: String,
    codec_dtype: String,
    runs: usize,
    steps: usize,
    files: Vec<String>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        device: "cuda".into(),
        dtype: "bf16".into(),
        codec_dtype: "f32".into(),
        runs: 5,
        steps: 8,
        files: vec![],
    };
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--device" => a.device = val()?,
            "--dtype" => a.dtype = val()?,
            "--codec-dtype" => a.codec_dtype = val()?,
            "--runs" => a.runs = val()?.parse()?,
            "--steps" => a.steps = val()?.parse()?,
            _ if x.starts_with("--") => bail!("知らない引数: {x}"),
            _ => a.files.push(x),
        }
    }
    if a.files.len() != 4 {
        bail!("使い方: bench_tts [--device cuda] [--dtype bf16] [--codec-dtype f32] [--runs 5] [--steps 8] \
               <model.safetensors> <dacvae_decoder.safetensors> <e2e_ref.safetensors> <出力.wav>");
    }
    Ok(a)
}

fn meta(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let buf = std::fs::read(path)?;
    let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
    Ok(m.metadata().clone().unwrap_or_default())
}

/// 差の（最大, 平均）
fn diff(a: &Tensor, b: &Tensor) -> Result<(f32, f32)> {
    let a = a.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let b = b.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let d = (a - b)?.abs()?;
    Ok((d.max_all()?.to_scalar::<f32>()?, d.mean_all()?.to_scalar::<f32>()?))
}

fn mib(dev: &Device) -> String {
    match gpu_memory(dev) {
        Some((used, total)) => format!("{} / {} MiB", used >> 20, total >> 20),
        None => "-".into(),
    }
}

fn timed<T>(dev: &Device, f: impl FnOnce() -> Result<T>) -> Result<(T, Duration)> {
    dev.synchronize()?;
    let t = Instant::now();
    let r = f()?;
    dev.synchronize()?;
    Ok((r, t.elapsed()))
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let dev = parse_device(&a.device)?;
    let dtype = parse_dtype(&a.dtype)?;
    let codec_dtype = parse_dtype(&a.codec_dtype)?;
    println!("device={} dtype={} codec={} steps={}", a.device, a.dtype, a.codec_dtype, a.steps);
    println!("VRAM 読み込み前: {}", mib(&dev));

    let cfg = ModelConfig::from_json(&meta(&a.files[0])?["config_json"])?;
    let ((model, dec), t_load) = timed(&dev, || {
        let model = RfDit::new(cfg, unsafe { VarBuilder::from_mmaped_safetensors(&[&a.files[0]], dtype, &dev)? }, 4096)?;
        let dec = DacvaeDecoder::new(
            unsafe { VarBuilder::from_mmaped_safetensors(&[&a.files[1]], codec_dtype, &dev)? },
            &meta(&a.files[1])?,
        )?;
        Ok((model, dec))
    })?;
    println!("VRAM 読み込み後: {}（読み込み {:.0} ms）", mib(&dev), ms(t_load));

    let r = candle_core::safetensors::load(&a.files[2], &dev)?;
    let ids = r["ids"].to_dtype(DType::U32)?;
    let scfg = SamplerConfig { num_steps: a.steps, ..SamplerConfig::default() };

    let mut rows = Vec::new();
    let mut last = None;
    // 1回目は CUDA のカーネル読み込みなどが入るので、表とは別に出す
    for run in 0..=a.runs {
        let (c, t_cond) = timed(&dev, || {
            let text_mask = r["text_mask"].clone();
            let text_state = model.encode_text(&ids, &text_mask)?;
            let (speaker_state, speaker_mask) = model.encode_speaker(&r["ref"], &r["ref_mask"])?;
            Ok(EncodedConditions { text_state, text_mask, speaker_state, speaker_mask })
        })?;
        let (lat, t_samp) = timed(&dev, || sample_euler_rf_cfg(&model, &c, &r["x0"], &scfg))?;
        let (wav, t_dec) = timed(&dev, || dec.decode(&model.cfg.unpatchify(&lat)?))?;
        let audio_s = wav.dim(2)? as f64 / dec.sample_rate as f64;
        let total = t_cond + t_samp + t_dec;
        let line = format!(
            "条件 {:7.1} ms | サンプリング {:7.1} ms | デコード {:7.1} ms | 計 {:7.1} ms | RTF {:.3}",
            ms(t_cond), ms(t_samp), ms(t_dec), ms(total), total.as_secs_f64() / audio_s
        );
        if run == 0 {
            println!("1回目（温め）: {line}");
        } else {
            println!("{run:>2}: {line}");
            rows.push(total);
        }
        last = Some((lat, wav, audio_s));
    }
    let (lat, wav, audio_s) = last.unwrap();
    if !rows.is_empty() {
        rows.sort();
        let n = rows.len();
        let median = if n % 2 == 1 { ms(rows[n / 2]) } else { (ms(rows[n / 2 - 1]) + ms(rows[n / 2])) / 2.0 };
        println!("中央値 {median:.1} ms（音声 {audio_s:.2} 秒）");
    }
    println!("VRAM 合成後: {}", mib(&dev));
    if a.steps == 8 {
        let (lm, la) = diff(&lat, &r["latent"])?;
        let (wm, wa) = diff(&wav, &r["wav"])?;
        println!("PyTorch fp32 との差（最大/平均）: 潜在 {lm:.2e}/{la:.2e} 波形 {wm:.2e}/{wa:.2e}");
        if dtype != DType::F32 {
            // PyTorch 版でも bf16 にすると潜在は fp32 から大きく離れる（CPU で潜在の差 最大7.4・平均0.74）。
            // koewa-suite も RTX 3060 では bf16 を既定にしている。良し悪しは聞いて判断する。
            println!("  ※ {} では差が大きくなるのが普通（PyTorch の bf16 でも同じ）。一致の確認は --dtype f32 で行う", a.dtype);
        }
    }
    write_wav(&a.files[3], &wav.to_device(&Device::Cpu)?, dec.sample_rate)?;
    println!("wrote {}", a.files[3]);
    Ok(())
}

fn write_wav(path: &str, wav: &Tensor, sr: u32) -> Result<()> {
    let s: Vec<f32> = wav.flatten_all()?.to_vec1()?;
    let data_len = u32::try_from(s.len() * 2)
        .ok()
        .filter(|n| n.checked_add(36).is_some())
        .ok_or_else(|| anyhow::anyhow!("WAV が長すぎる（4GB を超える）"))?;
    let mut out = Vec::with_capacity(44 + s.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    for v in [1u16, 1] {
        out.extend_from_slice(&v.to_le_bytes()); // PCM, mono
    }
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    for v in [2u16, 16] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for x in s {
        out.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}
