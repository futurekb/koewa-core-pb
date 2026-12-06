//! 相手の声の様子（ターンごとの韻律の要約）。文字起こしだけでは落ちる、声の大きさ・高さ・速さ・間・笑いを軽く測り、
//! いつもの声（直前までのターンの中央値）からはっきり外れたものだけを、返答の依頼に添える短い注にする。
//! 音は CPU だけで測る（16 kHz で数秒の発話なら数 ms〜数十 ms）。ここは音と文字を渡すだけの純粋な関数で、状態は `VoiceCues` の履歴だけ。
use std::collections::VecDeque;

/// 窓と刻み（秒）
const WINDOW_SEC: f64 = 0.040;
const HOP_SEC: f64 = 0.010;
/// 音の有無: 最も大きい所（上位 10%）からこれ以上小さいフレームは声でないとみなす（dB）
const VOICED_BELOW_REF_DB: f64 = 25.0;
/// これより小さいフレームは、基準が小さくても声でない（dBFS）
const VOICED_FLOOR_DB: f64 = -60.0;
/// 声の間のこれより短い切れ目は、子音の閉鎖などとして声につなぐ（秒）
const BRIDGE_SEC: f64 = 0.15;
/// これ以上の切れ目を「間」と数える（秒）
const MIN_PAUSE_SEC: f64 = 0.30;
/// これ以上長い間があれば、基準に関わらず「間を置いている」とみなす（秒）
const LONG_PAUSE_SEC: f64 = 1.0;
/// 声のある長さがこれに満たないターンは測らない（秒）
const MIN_VOICED_SEC: f64 = 0.8;
/// 基本周波数の探索範囲（Hz）
const F0_MIN_HZ: f64 = 70.0;
const F0_MAX_HZ: f64 = 400.0;
/// 正規化自己相関がこれ未満のフレームは、高さを取らない（声でない・ささやき）
const F0_MIN_CORR: f64 = 0.5;
/// 最大の山の何割以上の最初の山を基本周波数にするか（半分の高さへ外れる誤りを避ける）
const F0_PEAK_RATIO: f64 = 0.9;
/// 高さを測るフレームの上限（長い発話でも計算を一定に抑える）
const F0_MAX_FRAMES: usize = 150;
/// 高さの中央値・ばらつきに要る有効フレーム数
const F0_MIN_FRAMES: usize = 8;

/// 基準に要るターン数（これに満たない間は注を作らない）
pub const BASELINE_MIN_TURNS: usize = 3;
/// 基準に使う直近のターン数
const BASELINE_MAX_TURNS: usize = 20;
/// はっきりした差とみなす大きさ
const LOUDNESS_DEV_DB: f64 = 4.0;
const PITCH_DEV_SEMITONES: f64 = 2.0;
const SPREAD_DEV_SEMITONES: f64 = 1.5;
const TEMPO_DEV_RATIO: f64 = 0.25;
/// 基準より間がこれ以上多ければ「間を置いている」（かつ 3 回以上）
const PAUSE_COUNT_EXTRA: usize = 2;
const PAUSE_COUNT_MIN: usize = 3;
/// 笑い声の語（はは・ふふ…）に要る繰り返しの数と、語の頭がこれ以上の繰り返しなら語の続きがあっても笑いとみなす数
const LAUGH_MIN_RUN: usize = 2;
const LAUGH_PREFIX_RUN: usize = 3;

/// 1 ターンの声の特徴
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// 声のあるフレームの RMS（dBFS）
    pub loudness_db: f64,
    /// 声の高さの中央値（Hz）と、ばらつき（10〜90% の幅の半分、半音）。測れなければ None
    pub f0_hz: Option<f64>,
    pub f0_spread_st: Option<f64>,
    /// 声のある 1 秒あたりの字数（句読点を除く）
    pub chars_per_sec: f64,
    /// 間（0.3 秒以上の途中の無音）の数と最長（秒）
    pub pauses: usize,
    pub longest_pause: f64,
    pub laugh: bool,
}

/// 直前までのターンの特徴から、いつもの声の様子を覚え、外れた所を注にする（この会話の間だけ。保存しない）
#[derive(Debug, Default)]
pub struct VoiceCues {
    /// (ターンの id, 特徴)
    history: VecDeque<(u64, Features)>,
}

/// 1 ターンの結果: 添える注（なければ None）と、実機の調整用のログの 1 行
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub note: Option<String>,
    pub log: String,
}

impl VoiceCues {
    /// このターンの特徴を、いつもと比べて注にし、履歴に足す。
    /// replaces: 言い足しで引き継いだ前のターンの id（前半だけを測ったものを履歴から外し、同じ発話を 2 回数えない）
    pub fn observe(&mut self, turn: u64, replaces: Option<u64>, f: Features) -> Cue {
        if let Some(id) = replaces {
            self.history.retain(|(t, _)| *t != id);
        }
        let base = (self.history.len() >= BASELINE_MIN_TURNS).then(|| Baseline::of(&self.history));
        let note = note_for(&f, base.as_ref());
        let log = log_line(&f, base.as_ref(), note.as_deref());
        self.history.push_back((turn, f));
        if self.history.len() > BASELINE_MAX_TURNS {
            self.history.pop_front();
        }
        Cue { note, log }
    }
}

/// いつもの声（中央値）
#[derive(Debug)]
struct Baseline {
    loudness_db: f64,
    f0_hz: Option<f64>,
    f0_spread_st: Option<f64>,
    chars_per_sec: f64,
    pauses: f64,
}

impl Baseline {
    fn of(h: &VecDeque<(u64, Features)>) -> Self {
        let col = |get: &dyn Fn(&Features) -> Option<f64>| median(h.iter().map(|(_, f)| f).filter_map(get).collect());
        Self {
            loudness_db: col(&|f| Some(f.loudness_db)).unwrap_or(0.0),
            f0_hz: col(&|f| f.f0_hz),
            f0_spread_st: col(&|f| f.f0_spread_st),
            chars_per_sec: col(&|f| Some(f.chars_per_sec)).unwrap_or(0.0),
            pauses: col(&|f| Some(f.pauses as f64)).unwrap_or(0.0),
        }
    }
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn semitones(hz: f64) -> f64 {
    12.0 * (hz / 440.0).log2()
}

/// 句読点・記号・空白を除いた字数
fn spoken_chars(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// 笑いの印があるか。「（笑）」・文末の「笑」・「はは」「ふふ」のような笑い声だけの語（あはは・うふふも）。
/// 「笑顔」「笑える」「母」などの語の中は数えない
pub fn has_laugh(text: &str) -> bool {
    let t = text.trim_end_matches(|c: char| !c.is_alphanumeric());
    if ["(笑)", "（笑）", "(笑", "（笑", "笑)", "笑）"].iter().any(|m| text.contains(m)) || t.ends_with('笑') {
        return true;
    }
    text.split(|c: char| !(c.is_alphanumeric() || c == 'ー')).any(is_laugh_token)
}

/// 笑い声だけの語か: 「は・ふ・へ・ひ」の繰り返し（2 回以上、先頭に あ・う・え・い が付いてよい）。3 回以上の繰り返しで始まる語も笑いとみなす
fn is_laugh_token(tok: &str) -> bool {
    let mut chars: Vec<char> = tok.chars().collect();
    if chars.first().is_some_and(|c| "あうえいアウエイ".contains(*c)) && chars.len() > 2 {
        chars.remove(0);
    }
    let Some(&head) = chars.first().filter(|c| "はふへひハフヘヒ".contains(**c)) else { return false };
    let run = chars.iter().take_while(|&&c| c == head).count();
    run >= LAUGH_MIN_RUN && (run == chars.len() || run >= LAUGH_PREFIX_RUN)
}

/// ターンの音の 1 区間（区切り器が閉じた発話 1 つ）。前後に頭の前の録音（preroll）と終わりの無音（hangover）を含む
#[derive(Debug, Clone, Copy)]
pub struct Piece<'a> {
    pub audio: &'a [f32],
    /// 直前の区間の終わりから、この区間の録音の始まりまでの、録音されていない秒（最初の区間は 0）
    pub gap_before: f64,
}

/// ターンの音（区間ごとのモノラル f32）と文字起こしから特徴を測る。声のある長さが 0.8 秒に満たなければ None。
/// 区間をつなげて測ると頭の前の録音と終わりの無音が「間」になってしまうので、区間ごとに声のある所を決め、
/// 区間の間の間は「前の区間の終わりの無音 + 録音されていない秒 + 次の区間の頭の無音」で数える
pub fn analyze(pieces: &[Piece], rate: u32, transcript: &str) -> Option<Features> {
    let rate_f = f64::from(rate);
    let win = (WINDOW_SEC * rate_f).round() as usize;
    let hop = ((HOP_SEC * rate_f).round() as usize).max(1);
    if rate == 0 || win == 0 {
        return None;
    }
    // 区間ごとのフレームの平均二乗（累積和で 1 回なめるだけ）
    let powers: Vec<Vec<f64>> = pieces
        .iter()
        .map(|p| {
            if p.audio.len() < win {
                return Vec::new();
            }
            let mut cum = Vec::with_capacity(p.audio.len() + 1);
            cum.push(0.0);
            let mut acc = 0.0;
            for &x in p.audio {
                acc += f64::from(x) * f64::from(x);
                cum.push(acc);
            }
            let n = (p.audio.len() - win) / hop + 1;
            (0..n).map(|i| ((cum[i * hop + win] - cum[i * hop]) / win as f64).max(0.0)).collect()
        })
        .collect();
    let db = |p: f64| 10.0 * p.max(1e-12).log10();
    let mut sorted: Vec<f64> = powers.iter().flatten().map(|&p| db(p)).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let threshold = (percentile(&sorted, 0.9) - VOICED_BELOW_REF_DB).max(VOICED_FLOOR_DB);
    let bridge = (BRIDGE_SEC / HOP_SEC).round() as usize;
    let masks: Vec<Vec<bool>> = powers
        .iter()
        .map(|pw| {
            let mut m: Vec<bool> = pw.iter().map(|&p| db(p) > threshold).collect();
            bridge_gaps(&mut m, bridge);
            m
        })
        .collect();

    let smear = WINDOW_SEC - HOP_SEC;
    let (mut pauses, mut longest) = (0usize, 0.0_f64);
    let mut carry: Option<f64> = None; // 直前の声の終わりからここまでの無音（None: まだ声が無い）
    let (mut voiced_n, mut power_sum) = (0usize, 0.0);
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for (k, (piece, mask)) in pieces.iter().zip(&masks).enumerate() {
        let piece_sec = piece.audio.len() as f64 / rate_f;
        let (Some(first), Some(last)) = (mask.iter().position(|&v| v), mask.iter().rposition(|&v| v)) else {
            if let Some(c) = carry.as_mut() {
                *c += piece.gap_before + piece_sec;
            }
            continue;
        };
        if let Some(c) = carry {
            let sec = c + piece.gap_before + first as f64 * HOP_SEC + smear;
            if sec >= MIN_PAUSE_SEC {
                pauses += 1;
                longest = longest.max(sec);
            }
        }
        let (inner, inner_longest) = pauses_of(&mask[first..=last], smear);
        pauses += inner;
        longest = longest.max(inner_longest);
        carry = Some((mask.len() - 1 - last) as f64 * HOP_SEC + smear);
        for (i, _) in mask.iter().enumerate().filter(|(_, v)| **v) {
            voiced_n += 1;
            power_sum += powers[k][i];
            candidates.push((k, i));
        }
    }
    let voiced_sec = voiced_n as f64 * HOP_SEC;
    if voiced_sec < MIN_VOICED_SEC {
        return None;
    }
    // 高さは等間隔に選んだ最大 F0_MAX_FRAMES フレームだけ測る（長い発話でも計算を一定に抑える）
    let step = candidates.len().div_ceil(F0_MAX_FRAMES).max(1);
    let hz: Vec<f64> = candidates.iter().step_by(step).filter_map(|&(k, i)| frame_f0(&pieces[k].audio[i * hop..i * hop + win], rate_f)).collect();
    let (f0_hz, f0_spread_st) = spread_of(hz);
    Some(Features {
        loudness_db: db(power_sum / voiced_n as f64),
        f0_hz,
        f0_spread_st,
        chars_per_sec: spoken_chars(transcript) as f64 / voiced_sec,
        pauses,
        longest_pause: longest,
        laugh: has_laugh(transcript),
    })
}

/// 声と声の間の短い切れ目（max_gap フレーム以下）を声にする
fn bridge_gaps(voiced: &mut [bool], max_gap: usize) {
    let mut i = 0;
    while i < voiced.len() {
        if voiced[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < voiced.len() && !voiced[i] {
            i += 1;
        }
        if start > 0 && i < voiced.len() && i - start <= max_gap {
            voiced[start..i].fill(true);
        }
    }
}

/// 声の途中の切れ目のうち MIN_PAUSE_SEC 以上のものの数と最長（秒）。先頭と末尾の無音は数えない。
/// 窓が切れ目に食い込む分（smear）を足して、実際の長さに近づける
fn pauses_of(voiced: &[bool], smear: f64) -> (usize, f64) {
    let (Some(first), Some(last)) = (voiced.iter().position(|&v| v), voiced.iter().rposition(|&v| v)) else { return (0, 0.0) };
    let (mut count, mut longest, mut run) = (0, 0.0_f64, 0usize);
    let mut close = |run: &mut usize| {
        if *run > 0 {
            let sec = *run as f64 * HOP_SEC + smear;
            if sec >= MIN_PAUSE_SEC {
                count += 1;
                longest = longest.max(sec);
            }
            *run = 0;
        }
    };
    for &v in &voiced[first..=last] {
        if v {
            close(&mut run);
        } else {
            run += 1;
        }
    }
    (count, longest)
}

/// 高さ（中央値 Hz・ばらつき半音）。フレームが少なければ None
fn spread_of(hz: Vec<f64>) -> (Option<f64>, Option<f64>) {
    if hz.len() < F0_MIN_FRAMES {
        return (None, None);
    }
    let mut st: Vec<f64> = hz.iter().map(|&h| semitones(h)).collect();
    st.sort_by(f64::total_cmp);
    let spread = (percentile(&st, 0.9) - percentile(&st, 0.1)) / 2.0;
    (median(hz), Some(spread))
}

/// 1 フレームの基本周波数（正規化自己相関。声でなければ None）
fn frame_f0(frame: &[f32], rate: f64) -> Option<f64> {
    let mean = frame.iter().map(|&s| f64::from(s)).sum::<f64>() / frame.len() as f64;
    let x: Vec<f64> = frame.iter().map(|&s| f64::from(s) - mean).collect();
    let min_lag = (rate / F0_MAX_HZ).floor() as usize;
    let max_lag = ((rate / F0_MIN_HZ).ceil() as usize).min(x.len() / 2);
    if min_lag < 2 || max_lag <= min_lag + 1 {
        return None;
    }
    let corr: Vec<f64> = (0..=max_lag + 1)
        .map(|lag| {
            if lag < min_lag - 1 {
                return 0.0;
            }
            let (a, b) = (&x[..x.len() - lag], &x[lag..]);
            let dot: f64 = a.iter().zip(b).map(|(p, q)| p * q).sum();
            let e: f64 = a.iter().map(|p| p * p).sum::<f64>() * b.iter().map(|q| q * q).sum::<f64>();
            if e <= 1e-12 { 0.0 } else { dot / e.sqrt() }
        })
        .collect();
    let best = corr[min_lag..=max_lag].iter().copied().fold(f64::MIN, f64::max);
    if best < F0_MIN_CORR {
        return None;
    }
    // 十分高い最初の山（局所最大）
    let lag = (min_lag..=max_lag).find(|&l| corr[l] >= best * F0_PEAK_RATIO && corr[l] >= corr[l - 1] && corr[l] >= corr[l + 1])?;
    // 放物線で山の位置を細かく
    let (a, b, c) = (corr[lag - 1], corr[lag], corr[lag + 1]);
    let denom = a - 2.0 * b + c;
    let shift = if denom.abs() > 1e-12 { (0.5 * (a - c) / denom).clamp(-1.0, 1.0) } else { 0.0 };
    Some(rate / (lag as f64 + shift))
}

/// いつもからはっきり外れたものを短い文にする。外れも笑いも無ければ None（基準が足りなければ笑いだけ）
fn note_for(f: &Features, base: Option<&Baseline>) -> Option<String> {
    let mut more: Vec<&str> = Vec::new();
    let mut pause = false;
    if let Some(b) = base {
        let d = f.loudness_db - b.loudness_db;
        if d.abs() >= LOUDNESS_DEV_DB {
            more.push(if d > 0.0 { "大きめの声で" } else { "小さめの声で" });
        }
        if let (Some(now), Some(then)) = (f.f0_hz, b.f0_hz) {
            let d = semitones(now) - semitones(then);
            if d.abs() >= PITCH_DEV_SEMITONES {
                more.push(if d > 0.0 { "高めの声で" } else { "低めの声で" });
            }
        }
        if let (Some(now), Some(then)) = (f.f0_spread_st, b.f0_spread_st) {
            let d = now - then;
            if d.abs() >= SPREAD_DEV_SEMITONES {
                more.push(if d > 0.0 { "抑揚を大きくつけて" } else { "抑揚を抑えて" });
            }
        }
        if b.chars_per_sec > 0.0 {
            let r = f.chars_per_sec / b.chars_per_sec - 1.0;
            if r.abs() >= TEMPO_DEV_RATIO {
                more.push(if r > 0.0 { "速く" } else { "ゆっくり" });
            }
        }
        pause = f.longest_pause >= LONG_PAUSE_SEC || (f.pauses >= PAUSE_COUNT_MIN && f.pauses as f64 >= b.pauses + PAUSE_COUNT_EXTRA as f64);
    } else if f.longest_pause >= LONG_PAUSE_SEC {
        pause = true;
    }
    if more.is_empty() && !pause && !f.laugh {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    if !more.is_empty() {
        parts.push(format!("いつもより{}", more[0]));
        parts.extend(more[1..].iter().map(|s| s.to_string()));
    }
    if pause {
        parts.push("間を置きながら".to_string());
    }
    let mut line = String::new();
    if !parts.is_empty() {
        line = format!("{}話している。", parts.join("、"));
    }
    if f.laugh {
        line.push_str("少し笑っている。");
    }
    Some(format!("# 相手の声の様子\n{line}言葉と合わせて気持ちを汲む。声のことをいちいち口にしない・測ったとは言わない。（このような説明や見出しを返答に書かないこと）"))
}

/// 実機の調整用: 測った値と基準と、できた注を 1 行にする
fn log_line(f: &Features, base: Option<&Baseline>, note: Option<&str>) -> String {
    let usual = |v: Option<String>| v.map_or(String::new(), |s| format!("（いつも {s}）"));
    let pitch = match (f.f0_hz, f.f0_spread_st) {
        (Some(h), Some(s)) => format!("{h:.0} Hz ±{s:.1} 半音{}", usual(base.and_then(|b| b.f0_hz).map(|x| format!("{x:.0}")))),
        _ => "測れず".to_string(),
    };
    let note = note.map_or("なし".to_string(), |n| format!("「{}」", n.replace('\n', " ")));
    format!(
        "声の様子: 大きさ {:.1} dB{}・高さ {pitch}・速さ {:.1} 字/秒{}・間 {} 回・最長 {:.2} 秒・笑い {} → 注{note}",
        f.loudness_db,
        usual(base.map(|b| format!("{:.1}", b.loudness_db))),
        f.chars_per_sec,
        usual(base.map(|b| format!("{:.1}", b.chars_per_sec))),
        f.pauses,
        f.longest_pause,
        if f.laugh { "あり" } else { "なし" },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const RATE: u32 = 16_000;

    fn tone(hz: f64, sec: f64, amp: f64, harmonics: &[f64]) -> Vec<f32> {
        (0..(sec * f64::from(RATE)) as usize)
            .map(|i| {
                let t = i as f64 / f64::from(RATE);
                let mut s = (2.0 * PI * hz * t).sin();
                for (k, a) in harmonics.iter().enumerate() {
                    s += a * (2.0 * PI * hz * (k + 2) as f64 * t).sin();
                }
                (amp * s) as f32
            })
            .collect()
    }

    /// 1 区間だけのターン
    fn one(audio: &[f32], text: &str) -> Option<Features> {
        analyze(&[Piece { audio, gap_before: 0.0 }], RATE, text)
    }

    fn silence(sec: f64) -> Vec<f32> {
        vec![0.0; (sec * f64::from(RATE)) as usize]
    }

    #[test]
    fn pitch_of_sine_and_harmonic_signals_is_within_3_percent() {
        for hz in [150.0, 220.0] {
            for harmonics in [&[][..], &[0.6, 0.4][..]] {
                let f = one(&tone(hz, 1.5, 0.3, harmonics), "あいうえおかきくけこ").unwrap();
                let got = f.f0_hz.expect("pitch");
                assert!((got / hz - 1.0).abs() < 0.03, "{hz} Hz -> {got}");
            }
        }
    }

    #[test]
    fn rms_of_a_known_signal_is_in_dbfs() {
        // 振幅 0.5 の正弦波の RMS は 0.5/√2 = -9.03 dBFS
        let f = one(&tone(200.0, 1.5, 0.5, &[]), "あ").unwrap();
        assert!((f.loudness_db + 9.03).abs() < 0.3, "{}", f.loudness_db);
    }

    #[test]
    fn a_silent_gap_is_counted_as_a_pause() {
        let mut a = tone(180.0, 1.0, 0.3, &[]);
        a.extend(silence(0.6));
        a.extend(tone(180.0, 1.0, 0.3, &[]));
        let f = one(&a, "あいうえお").unwrap();
        assert_eq!(f.pauses, 1);
        assert!((f.longest_pause - 0.6).abs() < 0.08, "{}", f.longest_pause);
        // 短い切れ目（0.1 秒）は声につなぐ
        let mut b = tone(180.0, 1.0, 0.3, &[]);
        b.extend(silence(0.1));
        b.extend(tone(180.0, 1.0, 0.3, &[]));
        assert_eq!(one(&b, "あ").unwrap().pauses, 0);
    }

    #[test]
    fn preroll_and_hangover_between_segments_are_not_voice_or_pauses() {
        // 区間 A: 声 1 秒 + 終わりの無音 0.6 秒、区間 B: 頭の無音 0.1 秒 + 声 1 秒。録音されていない時間は無し
        let mut a = tone(180.0, 1.0, 0.3, &[]);
        a.extend(silence(0.6));
        let mut b = silence(0.1);
        b.extend(tone(180.0, 1.0, 0.3, &[]));
        let f = analyze(&[Piece { audio: &a, gap_before: 0.0 }, Piece { audio: &b, gap_before: 0.0 }], RATE, "あいうえおかきくけこ").unwrap();
        assert_eq!(f.pauses, 1);
        assert!((f.longest_pause - 0.7).abs() < 0.08, "{}", f.longest_pause);
        assert!(f.longest_pause < LONG_PAUSE_SEC);
        // 声のある長さは約 2 秒（無音は含まない）なので、10 字で約 5 字/秒
        assert!((f.chars_per_sec - 5.0).abs() < 0.5, "{}", f.chars_per_sec);
        // 録音されていない 0.5 秒があれば、その分だけ間が長い
        let g = analyze(&[Piece { audio: &a, gap_before: 0.0 }, Piece { audio: &b, gap_before: 0.5 }], RATE, "あ").unwrap();
        assert!((g.longest_pause - 1.2).abs() < 0.08, "{}", g.longest_pause);
    }

    #[test]
    fn long_turn_cost_is_bounded() {
        let audio = tone(180.0, 25.0, 0.3, &[0.5, 0.3]);
        let t = std::time::Instant::now();
        one(&audio, "あいうえお").unwrap();
        let ms = t.elapsed().as_millis();
        assert!(ms < if cfg!(debug_assertions) { 5_000 } else { 30 }, "{ms} ms");
    }

    #[test]
    fn a_reopened_turn_replaces_its_first_half_in_the_baseline() {
        let mut v = VoiceCues::default();
        v.observe(1, None, usual());
        v.observe(2, Some(1), Features { loudness_db: -10.0, ..usual() });
        assert_eq!(v.history.len(), 1);
        assert_eq!(v.history[0].0, 2);
    }

    #[test]
    fn short_or_silent_turns_are_not_measured() {
        assert!(one(&tone(180.0, 0.5, 0.3, &[]), "あ").is_none());
        assert!(one(&silence(2.0), "あ").is_none());
    }

    #[test]
    fn tempo_counts_characters_without_punctuation() {
        let f = one(&tone(180.0, 2.0, 0.3, &[]), "あ、い。う！ え").unwrap();
        assert!((f.chars_per_sec - 2.0).abs() < 0.15, "{}", f.chars_per_sec);
    }

    #[test]
    fn laugh_markers_are_found_but_not_smile_words() {
        assert!(has_laugh("それは面白いね(笑)") && has_laugh("あはは、そうだね") && has_laugh("ふふ") && has_laugh("面白い笑") && has_laugh("うふふ ありがとう"));
        assert!(!has_laugh("彼の笑顔が好き") && !has_laugh("普通の話") && !has_laugh("笑えるね") && !has_laugh("笑わせないで") && !has_laugh("母は元気") && !has_laugh("はい"));
    }

    fn usual() -> Features {
        Features { loudness_db: -25.0, f0_hz: Some(175.0), f0_spread_st: Some(2.0), chars_per_sec: 8.0, pauses: 1, longest_pause: 0.4, laugh: false }
    }

    #[test]
    fn no_note_before_the_baseline_is_ready() {
        let mut v = VoiceCues::default();
        let quiet = Features { loudness_db: -40.0, ..usual() };
        for _ in 0..BASELINE_MIN_TURNS {
            assert!(v.observe(0, None, quiet.clone()).note.is_none());
        }
        // 基準ができたあとは、同じ声は「いつも」なので注なし
        assert!(v.observe(0, None, quiet).note.is_none());
    }

    #[test]
    fn clear_deviations_become_a_note() {
        let mut v = VoiceCues::default();
        for _ in 0..BASELINE_MIN_TURNS {
            v.observe(0, None, usual());
        }
        assert!(v.observe(0, None, usual()).note.is_none());
        let now = Features { loudness_db: -31.0, chars_per_sec: 5.5, pauses: 4, longest_pause: 0.7, laugh: true, ..usual() };
        let cue = v.observe(0, None, now);
        let note = cue.note.expect("note");
        assert!(note.contains("いつもより小さめの声で、ゆっくり、間を置きながら話している。少し笑っている。"), "{note}");
        assert!(cue.log.contains("-31.0 dB（いつも -25.0）") && cue.log.contains("笑い あり"), "{}", cue.log);
    }

    #[test]
    fn small_differences_make_no_note() {
        let mut v = VoiceCues::default();
        for _ in 0..BASELINE_MIN_TURNS {
            v.observe(0, None, usual());
        }
        let now = Features { loudness_db: -27.0, f0_hz: Some(185.0), chars_per_sec: 9.0, ..usual() };
        assert!(v.observe(0, None, now).note.is_none());
    }

    #[test]
    fn analysis_is_cheap() {
        let audio = tone(180.0, 5.0, 0.3, &[0.5, 0.3]);
        let t = std::time::Instant::now();
        one(&audio, "あいうえお").unwrap();
        // 5 秒の音。リリースなら数 ms、デバッグビルドでも十分余裕を見て
        assert!(t.elapsed().as_millis() < if cfg!(debug_assertions) { 10_000 } else { 100 }, "{:?}", t.elapsed());
    }
}
