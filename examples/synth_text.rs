//! 文と声（.speaker.safetensors）から合成して WAV に書く。Python の入力は要らない。
//! cargo run --release --features cudnn --example synth_text -- [--device cuda] [--dtype bf16] [--seed N] [--runs N]
//!     <model.safetensors> <dacvae_decoder.safetensors> <tokenizer のフォルダ> <声.speaker.safetensors> <文> <出力.wav>
//! --runs を 2 以上にすると、同じ文を繰り返して 2 回目以降の時間も出す（1 回目は GPU のカーネル読み込みなどが入る）。
use anyhow::{Result, bail};
use candle_core::DType;
use candle_nn::VarBuilder;
use koewa_core::audio::wav;
use koewa_core::device::{parse_device, parse_dtype};
use koewa_core::tts::codec::DacvaeDecoder;
use koewa_core::tts::frontend::TextTokenizer;
use koewa_core::tts::model::{ModelConfig, RfDit};
use koewa_core::tts::synth::{DEFAULT_SEED, SynthOptions, Synthesizer};
use koewa_core::tts::voice::Voice;
use std::path::Path;

/// RoPE の表の長さ（潜在の最大 30 秒 = 750 フレームより十分長く）
const MAX_SEQ: usize = 4096;

fn meta(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let buf = std::fs::read(path)?;
    let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
    Ok(m.metadata().clone().unwrap_or_default())
}

fn main() -> Result<()> {
    let (mut device, mut dtype, mut seed, mut runs) = ("cuda".to_string(), "bf16".to_string(), DEFAULT_SEED, 1usize);
    let mut files = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--device" => device = val()?,
            "--dtype" => dtype = val()?,
            "--seed" => seed = val()?.parse()?,
            "--runs" => runs = val()?.parse()?,
            _ if x.starts_with("--") => bail!("知らない引数: {x}"),
            _ => files.push(x),
        }
    }
    if files.len() != 6 {
        bail!("使い方: synth_text [--device cuda] [--dtype bf16] [--seed N] [--runs N] <model> <decoder> <tokenizer のフォルダ> <声> <文> <出力.wav>");
    }
    let dev = parse_device(&device)?;
    let dtype = parse_dtype(&dtype)?;
    let cfg = ModelConfig::from_json(&meta(&files[0])?["config_json"])?;
    let model = RfDit::new(cfg, unsafe { VarBuilder::from_mmaped_safetensors(&[&files[0]], dtype, &dev)? }, MAX_SEQ)?;
    // デコーダは koewa-suite と同じく f32
    let dec = DacvaeDecoder::new(unsafe { VarBuilder::from_mmaped_safetensors(&[&files[1]], DType::F32, &dev)? }, &meta(&files[1])?)?;
    let tok = TextTokenizer::from_dir(Path::new(&files[2]))?;
    let voice = Voice::load(Path::new(&files[3]), model.cfg.speaker_dim, dtype, &dev)?;
    let syn = Synthesizer::new(model, dec, tok)?;
    let opt = SynthOptions { seed, ..SynthOptions::default() };

    let mut last = None;
    for run in 1..=runs.max(1) {
        let t = std::time::Instant::now();
        let s = syn.synthesize(&files[4], &voice, &opt)?;
        let total = t.elapsed();
        let audio_s = s.samples.len() as f64 / s.sample_rate as f64;
        let tm = &s.timings;
        println!(
            "{run}: 文 {:6.1} ms | 長さ {:5.1} ms | サンプリング {:6.1} ms | デコード {:6.1} ms | 計 {:7.1} ms | 音声 {audio_s:.2} 秒（{} フレーム）",
            tm.text.as_secs_f64() * 1e3,
            tm.duration.as_secs_f64() * 1e3,
            tm.sampling.as_secs_f64() * 1e3,
            tm.decode.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e3,
            s.latent_steps,
        );
        last = Some(s);
    }
    let s = last.expect("runs >= 1");
    println!("文: {:?}", s.text);
    wav::write_mono16(Path::new(&files[5]), &s.samples, s.sample_rate)?;
    println!("wrote {}", files[5]);
    Ok(())
}
