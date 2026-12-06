//! 相づちの判定と、クリップの形を整える処理を koewa-suite と比べる。
//! python -I tools/dump_backchannel_ref.py <koewa-suite> backchannel_ref.json [--turns talk_turns.jsonl]
//! cargo run --release --example check_backchannel -- backchannel_ref.json
use anyhow::{Context, Result, bail};
use koewa_core::audio::stretch::{time_stretch, trim_edge_silence};
use koewa_core::turn::backchannel::{BackchannelConfig, BackchannelInput, BackchannelPolicy, speech_chars};
use koewa_core::turn::endpoint::Completeness;
use serde_json::Value;

/// 違いを見せる数
const SHOW: usize = 10;

fn completeness(s: &str) -> Result<Completeness> {
    Ok(match s {
        "complete" => Completeness::Complete,
        "incomplete" => Completeness::Incomplete,
        "neutral" => Completeness::Neutral,
        "unknown" => Completeness::Unknown,
        _ => bail!("言い終わりの値 {s:?} を知らない"),
    })
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect()).unwrap_or_default()
}

/// (長さが同じか, 差の最大値)
fn compare(a: &[f32], b: &[f32]) -> (bool, f32) {
    (a.len() == b.len(), a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max))
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("使い方: check_backchannel <backchannel_ref.json>")?;
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let mut policy = BackchannelPolicy::new(BackchannelConfig::default());
    let steps = r["steps"].as_array().context("steps が無い")?;
    let (mut bad, mut reacts) = (0, 0);
    for s in steps {
        let text = s["text"].as_str().unwrap_or_default();
        let inp = BackchannelInput {
            now: s["now"].as_f64().unwrap_or_default(),
            turn_id: s["turn_id"].as_u64().unwrap_or_default(),
            holding: true,
            silence: s["silence"].as_f64().unwrap_or_default(),
            threshold: s["threshold"].as_f64(),
            pause_started: s["pause_started"].as_f64().unwrap_or_default(),
            segment_open: false,
            transcript_fresh: true,
            text,
            completeness: completeness(s["completeness"].as_str().unwrap_or_default())?,
            voiced_sec: s["voiced_sec"].as_f64().unwrap_or_default(),
        };
        let got = policy.decide(&inp).map(|d| (d.kind.as_str().to_string(), d.reason));
        let again = policy.decide(&inp).is_some();
        let want = s["want"].as_object().map(|w| (w["kind"].as_str().unwrap_or_default().to_string(), w["reason"].as_str().unwrap_or_default().to_string()));
        reacts += usize::from(got.as_ref().is_some_and(|(k, _)| k != "none"));
        if got != want || again != s["again"].as_bool().unwrap_or_default() {
            bad += 1;
            if bad <= SHOW {
                println!("違う: {text:?}\n  Rust:   {got:?}\n  Python: {want:?}");
            }
        }
    }
    println!("判定: {} 回の間のうち {bad} 回が違う（相づち {reacts} 回）", steps.len());

    let mut chars_bad = 0;
    for c in r["speech_chars"].as_array().context("speech_chars が無い")? {
        let text = c["text"].as_str().unwrap_or_default();
        if speech_chars(text) as u64 != c["want"].as_u64().unwrap_or_default() {
            chars_bad += 1;
            if chars_bad <= SHOW {
                println!("話した文字の数が違う: {text:?} Rust {} / Python {}", speech_chars(text), c["want"]);
            }
        }
    }
    println!("話した文字の数: {chars_bad} 件が違う");

    let signal = floats(&r["signal"]);
    let sr = r["sample_rate"].as_u64().context("sample_rate が無い")? as u32;
    let mut shape_bad = 0;
    for st in r["stretch"].as_array().context("stretch が無い")? {
        let rate = st["rate"].as_f64().unwrap_or(1.0);
        let (same_len, diff) = compare(&time_stretch(&signal, rate, sr), &floats(&st["want"]));
        println!("縮める x{rate:.4}: 長さ {}・差の最大 {diff:.2e}", if same_len { "同じ" } else { "違う" });
        shape_bad += usize::from(!same_len);
    }
    let (same_len, diff) = compare(&trim_edge_silence(&signal, sr), &floats(&r["trim"]));
    println!("無音を削る: 長さ {}・差の最大 {diff:.2e}", if same_len { "同じ" } else { "違う" });
    shape_bad += usize::from(!same_len);

    if bad + chars_bad + shape_bad > 0 {
        bail!("koewa-suite と違う");
    }
    Ok(())
}
