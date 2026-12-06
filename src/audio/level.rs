//! 合成した声の大きさを、クリップ（文・句）ごとに揃える。
//! Irodori-TTS は文ごとに大きさが違い（8 文で話している部分の RMS が -13.3〜-16.9 dBFS）、ピークが 0 dBFS に届く文もある。
//! 話している部分（無音を除いた 20 ms ごと）の RMS を TARGET_DB に寄せ、ピークが PEAK_CEILING_DB を超えないよう抑える。
//! 1 クリップに 1 つのゲインを掛けるだけなので、文の中の抑揚は変わらない。

/// 揃える先: 話している部分の RMS（dBFS）
pub const TARGET_DB: f32 = -18.0;
/// ピークの上限（dBFS）。0 dBFS に張り付くと、リサンプルやデバイス側で割れる
const PEAK_CEILING_DB: f32 = -1.0;
/// 上げる・下げる上限（dB）。ささやき・ため息のような小さい音を、ふつうの声の大きさまで持ち上げないように
const MAX_BOOST_DB: f32 = 6.0;
const MAX_CUT_DB: f32 = 12.0;
/// RMS を測るかたまりの長さ（秒）
const FRAME_SEC: f32 = 0.02;
/// これより静かなかたまりは無音として RMS に入れない（dBFS）
const SILENCE_DB: f32 = -50.0;

/// 揃えた結果（ログ用）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Leveled {
    /// 揃える前の、話している部分の RMS（dBFS）。話している部分が無ければ None（ゲインは掛けない）
    pub before_db: Option<f32>,
    /// 掛けたゲイン（dB）
    pub gain_db: f32,
}

fn db(x: f32) -> f32 {
    20.0 * x.max(1e-9).log10()
}

fn amp(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// 話している部分の RMS（dBFS）。話している部分が無ければ None
pub fn active_rms_db(samples: &[f32], rate: u32) -> Option<f32> {
    let frame = ((rate as f32 * FRAME_SEC) as usize).max(1);
    let floor = amp(SILENCE_DB).powi(2);
    let (mut sum, mut n) = (0f64, 0usize);
    for f in samples.chunks(frame) {
        let ms = f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32;
        if ms > floor {
            sum += (ms as f64) * f.len() as f64;
            n += f.len();
        }
    }
    (n > 0).then(|| 10.0 * ((sum / n as f64) as f32).log10())
}

/// samples（rate のモノラル）の大きさを揃える
pub fn level(samples: &mut [f32], rate: u32) -> Leveled {
    let Some(before) = active_rms_db(samples, rate) else {
        return Leveled { before_db: None, gain_db: 0.0 };
    };
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    let wanted = (TARGET_DB - before).clamp(-MAX_CUT_DB, MAX_BOOST_DB);
    let gain_db = wanted.min(PEAK_CEILING_DB - db(peak));
    let g = amp(gain_db);
    for v in samples.iter_mut() {
        *v *= g;
    }
    Leveled { before_db: Some(before), gain_db }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn tone(amplitude: f32, sec: f32) -> Vec<f32> {
        (0..(RATE as f32 * sec) as usize).map(|i| amplitude * (i as f32 * 0.05).sin()).collect()
    }

    #[test]
    fn loud_and_quiet_clips_end_up_at_the_same_level() {
        let mut loud = tone(0.3, 1.0);
        let mut quiet = tone(0.12, 1.0);
        level(&mut loud, RATE);
        level(&mut quiet, RATE);
        let (a, b) = (active_rms_db(&loud, RATE).unwrap(), active_rms_db(&quiet, RATE).unwrap());
        assert!((a - TARGET_DB).abs() < 0.1, "{a}");
        assert!((b - TARGET_DB).abs() < 0.1, "{b}");
    }

    #[test]
    fn silence_does_not_lower_the_level() {
        // 同じ声の後ろに長い無音があっても、揃えたあとの声の大きさは同じ
        let mut short = tone(0.2, 0.5);
        let mut padded = tone(0.2, 0.5);
        padded.extend(vec![0.0; RATE as usize * 2]);
        let a = level(&mut short, RATE);
        let b = level(&mut padded, RATE);
        assert!((a.gain_db - b.gain_db).abs() < 0.01);
    }

    #[test]
    fn peak_stays_under_the_ceiling() {
        // RMS は低いのに、一瞬だけ大きい（破裂音など）
        let mut s = tone(0.02, 1.0);
        s[100] = 0.9;
        let r = level(&mut s, RATE);
        assert!(r.gain_db < MAX_BOOST_DB);
        let peak = s.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(db(peak) <= PEAK_CEILING_DB + 0.01, "{}", db(peak));
    }

    #[test]
    fn boost_is_limited() {
        let mut whisper = tone(0.005, 1.0);
        let r = level(&mut whisper, RATE);
        assert_eq!(r.gain_db, MAX_BOOST_DB);
    }

    #[test]
    fn silent_clip_is_left_alone() {
        let mut s = vec![0.0; 1000];
        assert_eq!(level(&mut s, RATE), Leveled { before_db: None, gain_db: 0.0 });
        assert!(level(&mut [], RATE).before_db.is_none());
    }
}
