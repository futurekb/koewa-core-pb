//! WAV を文字起こしする。manifest（1 行 1 つの JSON: {"audio": "wav/x.wav", "text": "正解"}）を渡すと全部を順に処理して JSONL に書く。
//! cargo run --release --features cudnn --example transcribe -- [--device cuda] [--dtype bf16] [--first-only] [--limit N] [--out 結果.jsonl]
//!     <whisper のフォルダ> <音声.wav | manifest.jsonl>
//! 文字誤り率は tools/stt_cer.py で出す（faster-whisper の結果と並べられる）。
use anyhow::{Result, bail};
use candle_core::DType;
use koewa_core::audio::{resample::resample, wav};
use koewa_core::device::{gpu_memory, parse_device};
use koewa_core::stt::mel::SAMPLE_RATE;
use koewa_core::stt::transcribe::{SttOptions, Transcriber};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MIB: usize = 1 << 20;

fn read_wav16k(path: &Path) -> Result<Vec<f32>> {
    let (x, rate) = wav::decode_mono16(&std::fs::read(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?)?;
    resample(&x, rate, SAMPLE_RATE)
}

fn parse_dtype(s: &str) -> Result<DType> {
    // Whisper は f16 で学習されているので f16 も使える（TTS の parse_dtype は f16 を受け付けない）。
    // CUDA の融合した演算は bf16 / f32 だけなので、速いのは bf16（文字誤り率は f16 と同じだった）
    Ok(match s {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "f32" => DType::F32,
        _ => bail!("精度は f16 / bf16 / f32 のどれか: {s}"),
    })
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_writer(std::io::stderr).init();
    let (mut device, mut dtype, mut first_only, mut limit, mut out) =
        ("cuda".to_string(), "bf16".to_string(), false, usize::MAX, None::<PathBuf>);
    let mut files = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--device" => device = val()?,
            "--dtype" => dtype = val()?,
            "--first-only" => first_only = true,
            "--limit" => limit = val()?.parse()?,
            "--out" => out = Some(val()?.into()),
            _ if x.starts_with("--") => bail!("知らない引数: {x}"),
            _ => files.push(PathBuf::from(x)),
        }
    }
    let [dir, input] = &files[..] else {
        bail!("使い方: transcribe [--device cuda] [--dtype bf16] [--first-only] [--limit N] [--out 結果.jsonl] <whisper のフォルダ> <wav | manifest.jsonl>");
    };
    let dev = parse_device(&device)?;
    let t = Instant::now();
    let stt = Transcriber::load(dir, "ja", parse_dtype(&dtype)?, &dev)?;
    let mem = gpu_memory(&dev).map(|(u, _)| format!("・GPU 使用 {} MiB", u / MIB)).unwrap_or_default();
    eprintln!("読み込み {:.1} 秒{mem}", t.elapsed().as_secs_f64());
    let mut opt = SttOptions::default();
    if first_only {
        opt.retry = None;
    }

    // (音声, 正解)
    let rows: Vec<(PathBuf, String)> = if input.extension().is_some_and(|e| e == "jsonl") {
        let base = input.parent().unwrap_or(Path::new("."));
        std::fs::read_to_string(input)?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .take(limit)
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l)?;
                let audio = v["audio"].as_str().ok_or_else(|| anyhow::anyhow!("manifest に audio が無い: {l}"))?;
                Ok((base.join(audio), v["text"].as_str().unwrap_or("").to_string()))
            })
            .collect::<Result<_>>()?
    } else {
        vec![(input.clone(), String::new())]
    };

    let mut sink: Option<Box<dyn Write>> = match &out {
        Some(p) => Some(Box::new(std::io::BufWriter::new(std::fs::File::create(p)?))),
        None => None,
    };
    let (mut audio_sec, mut busy_sec, mut retries) = (0f64, 0f64, 0usize);
    let mut times = Vec::new();
    for (i, (path, reference)) in rows.iter().enumerate() {
        let audio = read_wav16k(path)?;
        let dur = audio.len() as f64 / SAMPLE_RATE as f64;
        let r = stt.transcribe(&audio, &opt)?;
        let el = r.elapsed.as_secs_f64();
        // 1 つ目は GPU のカーネルの読み込みなどが入るので、時間の集計から外す
        if i > 0 || rows.len() == 1 {
            audio_sec += dur;
            busy_sec += el;
            times.push(el);
        }
        retries += usize::from(r.passes > 1);
        println!(
            "{} {:.2}s → {:.0} ms（エンコーダ {:.0} ms）信頼度 {:.2}{}: {}",
            path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
            dur,
            el * 1000.0,
            r.best.encode_elapsed.as_secs_f64() * 1000.0,
            r.confidence(),
            if r.passes > 1 { if r.chose_retry { "（2 回目）" } else { "（2 回目は不採用）" } } else { "" },
            r.text()
        );
        if let Some(w) = sink.as_mut() {
            let b = &r.best;
            let row = serde_json::json!({
                "audio": path.file_name().map(|n| n.to_string_lossy().to_string()),
                "reference": reference,
                "hypothesis": b.text,
                "confidence": b.confidence,
                "avg_logprob": b.avg_logprob,
                "no_speech_prob": b.no_speech_prob,
                "compression_ratio": b.compression_ratio,
                "passes": r.passes,
                "chose_retry": r.chose_retry,
                "truncated": b.truncated,
                "uncertain": b.uncertain.iter().map(|u| serde_json::json!({"word": u.word, "prob": u.prob})).collect::<Vec<_>>(),
                "duration": dur,
                "elapsed": el,
            });
            writeln!(w, "{row}")?;
        }
    }
    if let Some(w) = sink.as_mut() {
        w.flush()?;
    }
    times.sort_by(f64::total_cmp);
    if !times.is_empty() {
        let mem = gpu_memory(&dev).map(|(u, _)| format!("・GPU 使用 {} MiB", u / MIB)).unwrap_or_default();
        println!(
            "{} 件: 音声 {:.1} 秒を {:.1} 秒（RTF {:.3}）・中央値 {:.0} ms・最大 {:.0} ms・2 回目 {} 件{mem}",
            rows.len(),
            audio_sec,
            busy_sec,
            busy_sec / audio_sec.max(1e-9),
            times[times.len() / 2] * 1000.0,
            times[times.len() - 1] * 1000.0,
            retries
        );
    }
    Ok(())
}
