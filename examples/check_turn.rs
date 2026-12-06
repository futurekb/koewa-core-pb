//! tools/dump_turn_ref.py が書いた koewa-suite の結果（言い終わりの判定・返答の分け方・区切り器）と、src/turn/ を比べる。
//! cargo run --release --example check_turn -- <turn_ref.json> <turn_ref.wav>
use anyhow::{Result, bail};
use koewa_core::turn::chunking::{CHUNK_MAX_CHARS, plan_known_text_chunks};
use koewa_core::turn::endpoint::Endpointer;
use koewa_core::turn::segmenter::{SegmenterConfig, SpeechSegmenter};
use serde_json::Value;

/// 区間の値の差の許し（dB）。フィルタの節の分け方が scipy と違うので、丸めの差が出る
const DB_TOLERANCE: f64 = 0.01;
/// 16 bit PCM を [-1, 1) にする
const PCM16_SCALE: f32 = 32768.0;

/// 32 bit float か 16 bit PCM のモノラル WAV
fn read_wav(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    let mut i = 12;
    let (mut fmt, mut data) = (None, None);
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into()?) as usize;
        let body = &b[i + 8..(i + 8 + n).min(b.len())];
        if id == b"fmt " {
            fmt = Some(body);
        } else if id == b"data" {
            data = Some(body);
        }
        i += 8 + n + (n & 1);
    }
    let (Some(fmt), Some(data)) = (fmt, data) else { bail!("{path}: WAV ではない") };
    if fmt.len() < 16 {
        bail!("{path}: fmt チャンクが短い");
    }
    let (tag, bits) = (u16::from_le_bytes([fmt[0], fmt[1]]), u16::from_le_bytes([fmt[14], fmt[15]]));
    Ok(match (tag, bits) {
        (3, 32) => data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        (1, 16) => data.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / PCM16_SCALE).collect(),
        _ => bail!("{path}: 形式 {tag}・{bits} bit は未対応"),
    })
}

/// 比べる例（無ければ、比べずに成功に見えないようエラーにする）
fn cases_of(r: &Value, key: &str) -> Result<Vec<Value>> {
    let v = r[key].as_array().cloned().unwrap_or_default();
    if v.is_empty() {
        bail!("{key} の例が無い（tools/dump_turn_ref.py の出力か確かめる）");
    }
    Ok(v)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [json, wav] = &args[..] else { bail!("使い方: check_turn <turn_ref.json> <turn_ref.wav>") };
    let r: Value = serde_json::from_str(&std::fs::read_to_string(json)?)?;
    let mut bad = 0;

    let ep = Endpointer::new();
    let cases = cases_of(&r, "endpoint")?;
    let mut miss = 0;
    for c in &cases {
        let (text, want) = (c["text"].as_str().unwrap_or(""), c["want"].as_str().unwrap_or(""));
        let got = ep.judge(text).as_str();
        if got != want {
            miss += 1;
            if miss <= 10 {
                println!("言い終わり: {text:?} → {got}（koewa-suite は {want}）");
            }
        }
    }
    println!("言い終わりの判定: {} / {} 件が一致", cases.len() - miss, cases.len());
    bad += miss;

    let cases = cases_of(&r, "chunks")?;
    let mut miss = 0;
    for c in &cases {
        let text = c["text"].as_str().unwrap_or("");
        let want: Vec<String> = c["want"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect();
        let got: Vec<String> = plan_known_text_chunks(text, CHUNK_MAX_CHARS, true).into_iter().map(|c| c.text).collect();
        if got != want {
            miss += 1;
            if miss <= 5 {
                println!("分け方: {text:?}\n  got : {got:?}\n  want: {want:?}");
            }
        }
    }
    println!("返答の分け方: {} / {} 件が一致", cases.len() - miss, cases.len());
    bad += miss;

    let audio = read_wav(wav)?;
    let cfg = SegmenterConfig::default();
    let block = cfg.block_samples();
    let mut seg = SpeechSegmenter::new(cfg)?;
    let (mut got, mut levels) = (Vec::new(), Vec::new());
    for (bi, b) in audio.chunks_exact(block).enumerate() {
        for s in seg.push(b) {
            got.push((bi, s));
        }
        levels.push(seg.level_db());
    }
    let want_levels: Vec<f64> = r["levels"].as_array().into_iter().flatten().filter_map(|x| x.as_f64()).collect();
    let level_diff = levels.iter().zip(&want_levels).filter(|(_, w)| **w > -100.0).map(|(g, w)| (g - w).abs()).fold(0.0, f64::max);
    println!("ブロックの音量: {} ブロック、差の最大 {level_diff:.2e} dB", levels.len().min(want_levels.len()));
    let want = cases_of(&r, "segments")?;
    let mut miss = usize::from(got.len() != want.len());
    for ((bi, s), w) in got.iter().zip(&want) {
        let same = w["block"].as_u64() == Some(*bi as u64)
            && w["samples"].as_u64() == Some(s.audio.len() as u64)
            && (w["speech_sec"].as_f64().unwrap_or(0.0) - s.speech_sec).abs() < 1e-6
            && (w["peak_db"].as_f64().unwrap_or(0.0) - s.peak_db).abs() < DB_TOLERANCE
            && (w["floor_db"].as_f64().unwrap_or(0.0) - s.noise_floor_db).abs() < DB_TOLERANCE;
        if !same {
            miss += 1;
            println!("区間: got ブロック {bi}・{} サンプル・声 {:.3} 秒・{:.2} dB / want {w}", s.audio.len(), s.speech_sec, s.peak_db);
        }
    }
    println!("区切り: {} 区間（koewa-suite は {}）、違う区間 {miss}", got.len(), want.len());
    bad += miss;
    if bad > 0 {
        bail!("{bad} 件が koewa-suite と違う");
    }
    println!("すべて一致");
    Ok(())
}
