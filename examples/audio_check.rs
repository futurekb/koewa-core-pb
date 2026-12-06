//! マイクとスピーカーを実機で確かめる。
//! cargo run --release --example audio_check -- devices
//! cargo run --release --example audio_check -- play <in.wav> [--out <名前の一部>]
//! cargo run --release --example audio_check -- record <秒> <out.wav> [--in <名前の一部>]
//! cargo run --release --example audio_check -- latency [--in ..] [--out ..]
//!   latency: 短い音を鳴らしながら録り、鳴らすよう積んでから録音に現れるまでの時間（往復の遅延）を測る。
//!   スピーカーの音がマイクに入る状態で行う（ヘッドホンでは測れない）。
//! cargo run --release --example audio_check -- aec <in.wav> [--in ..] [--out ..] [--save <dir>]
//!   aec: wav を鳴らしながら録り、回り込みの除去の前後（推定した遅延・クロックのずれ・減衰・処理時間）を比べる。
//!   前後の音声を <dir>（既定 outputs/aec）に書き出す。
use anyhow::{Result, bail};
use koewa_core::audio::aec::{EchoFilter, delay_of};
use koewa_core::audio::devices::{self, Direction};
use koewa_core::audio::input::{MicStream, STT_SAMPLE_RATE};
use koewa_core::audio::output::Player;
use koewa_core::audio::wav;
use std::path::Path;
use std::time::{Duration, Instant};

/// マイクを読むときの待ち時間
const READ_TIMEOUT: Duration = Duration::from_millis(50);
/// 遅延の測定: 鳴らす前に録る時間（周りの音の大きさを測る）・鳴らしたあと待つ時間・回数
const LATENCY_WARMUP: Duration = Duration::from_millis(800);
const LATENCY_LISTEN: Duration = Duration::from_millis(1200);
const LATENCY_TRIALS: usize = 5;
/// 測定に鳴らす音（1 kHz・300 ms）。短すぎると Bluetooth のスピーカーが鳴らし始めで落とす（20 ms では届かなかった）
const CLICK_HZ: f32 = 1000.0;
const CLICK_SECONDS: f32 = 0.3;
const CLICK_AMP: f32 = 0.6;
/// 周りの音の何倍を超えたら「届いた」とみなすか
const DETECT_RATIO: f32 = 8.0;

fn opt<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_target(false).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("devices") => {
            for dir in [Direction::Input, Direction::Output] {
                println!("{dir:?}（既定: {:?}）", devices::default_name(dir));
                for n in devices::list(dir)? {
                    println!("  {n}");
                }
            }
        }
        Some("play") => {
            let path = args.get(1).ok_or_else(|| anyhow::anyhow!("WAV を指定"))?;
            let (samples, rate) = wav::decode_mono16(&std::fs::read(path)?)?;
            let p = Player::open(opt(&args, "--out"))?;
            let t = Instant::now();
            p.enqueue(1, &samples, rate)?;
            while !p.is_idle() {
                std::thread::sleep(READ_TIMEOUT);
            }
            println!("{:.2} 秒の音声を {:.2} 秒で鳴らし終えた", samples.len() as f32 / rate as f32, t.elapsed().as_secs_f32());
            println!("デバイスが報告する出力の遅延 {:.1} ms", p.reported_latency().as_secs_f64() * 1e3);
        }
        Some("record") => {
            let secs: f32 = args.get(1).ok_or_else(|| anyhow::anyhow!("秒を指定"))?.parse()?;
            let out = args.get(2).ok_or_else(|| anyhow::anyhow!("出力の WAV を指定"))?;
            let mut mic = MicStream::open(opt(&args, "--in"))?;
            let want = (secs * STT_SAMPLE_RATE as f32) as usize;
            let mut all = Vec::with_capacity(want);
            while all.len() < want {
                all.extend(mic.read(READ_TIMEOUT)?);
            }
            all.truncate(want);
            wav::write_mono16(Path::new(out), &all, STT_SAMPLE_RATE)?;
            let peak = all.iter().fold(0f32, |m, x| m.max(x.abs()));
            println!("wrote {out}（{secs} 秒・16 kHz・ピーク {peak:.3}・捨てたかたまり {}）", mic.dropped_chunks());
            println!("デバイスが報告する入力の遅延 {:.1} ms", mic.reported_latency().as_secs_f64() * 1e3);
        }
        Some("latency") => latency(opt(&args, "--in"), opt(&args, "--out"))?,
        Some("aec") => {
            let path = args.get(1).ok_or_else(|| anyhow::anyhow!("WAV を指定"))?;
            aec(Path::new(path), opt(&args, "--in"), opt(&args, "--out"), Path::new(opt(&args, "--save").unwrap_or(AEC_SAVE_DIR)))?;
        }
        _ => bail!("使い方: audio_check devices | play <wav> | record <秒> <wav> | latency | aec <wav> [--save <dir>]"),
    }
    Ok(())
}

fn latency(input: Option<&str>, output: Option<&str>) -> Result<()> {
    let player = Player::open(output)?;
    let mut mic = MicStream::open(input)?;
    let click: Vec<f32> = (0..(CLICK_SECONDS * STT_SAMPLE_RATE as f32) as usize)
        .map(|i| CLICK_AMP * (2.0 * std::f32::consts::PI * CLICK_HZ * i as f32 / STT_SAMPLE_RATE as f32).sin())
        .collect();
    let mut results = Vec::new();
    for trial in 1..=LATENCY_TRIALS {
        // 周りの音の大きさ
        let mut noise = Vec::new();
        let t = Instant::now();
        while t.elapsed() < LATENCY_WARMUP {
            noise.extend(mic.read(READ_TIMEOUT)?);
        }
        let floor = noise.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-4);
        player.enqueue(trial as u64, &click, STT_SAMPLE_RATE)?;
        let sent = Instant::now();
        let mut heard = Vec::new();
        while sent.elapsed() < LATENCY_LISTEN {
            heard.extend(mic.read(READ_TIMEOUT)?);
        }
        match heard.iter().position(|x| x.abs() > floor * DETECT_RATIO) {
            Some(i) => {
                let ms = i as f32 * 1000.0 / STT_SAMPLE_RATE as f32;
                println!("{trial}: {ms:.0} ms（周りの音 {floor:.4}）");
                results.push(ms);
            }
            None => println!("{trial}: 届かなかった（周りの音 {floor:.4}。音量を上げるか、マイクをスピーカーに近づける）"),
        }
    }
    println!(
        "デバイスが報告する遅延: 出力 {:.1} ms・入力 {:.1} ms",
        player.reported_latency().as_secs_f64() * 1e3,
        mic.reported_latency().as_secs_f64() * 1e3
    );
    if !results.is_empty() {
        results.sort_by(f32::total_cmp);
        println!("往復の遅延の中央値 {:.0} ms（{} 回）", results[results.len() / 2], results.len());
    }
    Ok(())
}

/// 鳴らし終えてから録り続ける時間（回り込みの尾まで）
const AEC_TAIL: Duration = Duration::from_millis(1500);
/// まとめの減衰を測るのは、鳴らし始めてからこれより後（遅延の推定に約 2 秒・フィルタの収束に約 3 秒かかる。VB-Cable で測った）
const AEC_SETTLE_SEC: f64 = 6.0;
/// 前後の音声を書き出す既定の場所（コミットしない outputs/ の下）
const AEC_SAVE_DIR: &str = "outputs/aec";

/// wav を鳴らしながら録り、回り込みの除去の前後を比べる
fn aec(wav_path: &Path, input: Option<&str>, output: Option<&str>, save: &Path) -> Result<()> {
    let (samples, rate) = wav::decode_mono16(&std::fs::read(wav_path)?)?;
    let player = Player::open(output)?;
    let mut mic = MicStream::open(input)?;
    let mut filter = EchoFilter::new(player.start_reference(), player.device_rate)?;
    let (mut raw, mut cleaned) = (Vec::new(), Vec::new());
    player.enqueue(1, &samples, rate)?;
    let mut idle_since: Option<Instant> = None;
    while idle_since.is_none_or(|t| t.elapsed() < AEC_TAIL) {
        let x = mic.read(READ_TIMEOUT)?;
        cleaned.extend(filter.process(&x, mic.dropped_chunks() + player.dropped_reference())?);
        raw.extend(x);
        if idle_since.is_none() && player.is_idle() {
            idle_since = Some(Instant::now());
        }
    }
    raw.truncate(cleaned.len());
    std::fs::create_dir_all(save)?;
    wav::write_mono16(&save.join("mic.wav"), &raw, STT_SAMPLE_RATE)?;
    wav::write_mono16(&save.join("cleaned.wav"), &cleaned, STT_SAMPLE_RATE)?;
    let path = filter.path();
    match path.estimate() {
        Some(e) => println!("遅延 {} ms（鋭さ {:.1}）・クロックのずれ {:.1} ppm", delay_of(&e).as_millis(), e.sharpness, path.skew_ppm()),
        None => println!("遅延を推定できなかった（スピーカーの音がマイクに届いているか、音量を確かめる）"),
    }
    let from = ((AEC_SETTLE_SEC * STT_SAMPLE_RATE as f64) as usize).min(raw.len());
    let energy = |x: &[f32]| x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
    let erle = 10.0 * (energy(&raw[from..]) / energy(&cleaned[from..]).max(1e-12)).log10();
    println!("{:.0} 秒目から後の減衰: {erle:.1} dB", AEC_SETTLE_SEC);
    let sec = STT_SAMPLE_RATE as usize;
    // 音の無い区間は「-」
    let per_sec: Vec<String> = raw
        .chunks(sec)
        .zip(cleaned.chunks(sec))
        .map(|(r, c)| if energy(r) > 0.0 { format!("{:.0}", 10.0 * (energy(r) / energy(c).max(1e-12)).log10()) } else { "-".into() })
        .collect();
    println!("1 秒ごとの減衰（dB）: {}", per_sec.join(" "));
    if let Some((mean, p95, n)) = path.timing() {
        println!("1 フレームの処理: 平均 {mean:.3} ms・p95 {p95:.3} ms（{n} フレーム）");
    }
    if let Some((avg, max)) = path.held_ms() {
        println!("持ち越し（足した遅延）: 平均 {avg:.1} ms・最大 {max:.1} ms");
    }
    println!("書き出した: {}・{}（捨てた参照 {}）", save.join("mic.wav").display(), save.join("cleaned.wav").display(), player.dropped_reference());
    Ok(())
}
