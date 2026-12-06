//! 体のリズム（koewa-core だけ）。眠気・空腹・話し疲れを、時刻と今回の会話の長さから決め、強いものを依頼ごとの注で伝える。
//! koewa-suite の needs.py（時間帯ごとの決まった値）を土台に、眠気を人の睡眠の二過程モデルにした:
//! - 睡眠圧（過程 S）: 起きてから溜まり（時定数 18.2 時間）、寝ている間に抜ける。寝る時間を過ぎても話していれば溜まり続ける
//! - 体内時計（過程 C）: 起きる 3.5 時間前（既定 4 時）がいちばん眠く、夕方がいちばん冴える。昼食のあと（起きて 6 時間後）に小さな山
//! - 起きた直後と、寝ている時間に話しかけられて起こされたときは、寝ぼけ（睡眠慣性）が少しの間残る
//!
//! LLM は使わず、何も保存しない（依頼ごとに計算し直す）。同じ種類は NEED_REPEAT_SEC に 1 回だけ伝える（needs.py の NeedsPacer と同じ）。

use std::collections::HashMap;

use chrono::{NaiveDateTime, Timelike};

pub(crate) const HOURS_PER_DAY: f64 = 24.0;
const SEC_PER_HOUR: f64 = 3600.0;
const MIN_PER_HOUR: f64 = 60.0;

// ── 眠気（二過程モデル） ──
/// 一晩寝て起きたときの睡眠圧
const S_AT_WAKE: f64 = 0.1;
/// 睡眠圧が溜まる時定数（時間。Borbély らの二過程モデルの値）
const S_RISE_HOURS: f64 = 18.2;
/// 体内時計の眠気の振れ幅
const CIRCADIAN_AMPLITUDE: f64 = 0.4;
/// 体内時計でいちばん眠いのは、起きるこれだけ前（7:30 に起きるなら 4:00）
const CIRCADIAN_PEAK_BEFORE_WAKE_HOURS: f64 = 3.5;
/// 昼食のあとの眠気の山の高さ・起きてからの時間・幅（時間）
const AFTERNOON_DIP: f64 = 0.65;
const AFTERNOON_DIP_AFTER_WAKE_HOURS: f64 = 6.0;
const AFTERNOON_DIP_WIDTH_HOURS: f64 = 1.0;
/// 山の中心から幅のこれだけ倍までを「お昼のあと」と言う
const AFTERNOON_DIP_LINE_WIDTHS: f64 = 2.0;
/// 睡眠圧と体内時計を足したものから引く分（昼間は 0、22 時に約 0.45、23 時に約 0.55、夜更かしの 3 時に約 0.9、13:30 に約 0.5 になるように合わせた）
const SLEEPINESS_OFFSET: f64 = 0.15;
/// 起きた直後の寝ぼけの強さと時定数（時間）
const WAKE_INERTIA: f64 = 0.7;
const WAKE_INERTIA_HOURS: f64 = 0.5;
/// 起こされたときの寝ぼけの強さと時定数（時間）
const WOKEN_INERTIA: f64 = 0.9;
const WOKEN_INERTIA_HOURS: f64 = 0.35;
/// 起こされてからこれだけの間は「起こされて」と言う（それより後は「いつもならもう寝ている時間」）
const WOKEN_LINE_HOURS: f64 = 2.0;
/// 寝る時間からこれだけたって話しかけられたら、寝ていたところを起こされた（それより前なら、まだ起きていた）
const ASLEEP_AFTER_HOURS: f64 = 0.5;
/// 起きてからこれ未満は「起きたばかり」
const JUST_WOKE_HOURS: f64 = 1.5;
/// これ以上眠いと、話し方そのものを眠そうにする（伝えるのを休んでいる間も）
const VERY_SLEEPY: f64 = 0.85;

// ── 空腹（needs.py と同じ） ──
/// 朝・昼・夜のごはんの時刻（時）。この時刻に食べるとみなす
const MEAL_HOURS: [f64; 3] = [7.5, 12.5, 19.0];
/// ごはんからこれだけたつと空き始め、これだけで最も空く（時間）
const HUNGER_START_HOURS: f64 = 2.5;
const HUNGER_FULL_HOURS: f64 = 5.0;
const LUNCH_HOUR: f64 = 12.5;
/// 夜ふけ（22 時〜5 時）の空腹はここまで（眠気より先に出さない）
const HUNGER_NIGHT_MAX: f64 = 0.55;
/// キャラが寝ている時間の空腹はここまで（伝えない。起こされた 3 時に「お腹空いてきた」と言った。koewa-core だけ）
const HUNGER_ASLEEP_MAX: f64 = 0.4;
const MORNING_HOURS: (f64, f64) = (5.0, 11.0);
const NIGHT_FROM_HOUR: f64 = 22.0;

// ── 話し疲れ（needs.py と同じ） ──
const TALK_TIRED_START_MIN: f64 = 45.0;
const TALK_TIRED_FULL_MIN: f64 = 90.0;

/// これ以上の強さで伝える
const NEED_THRESHOLD: f64 = 0.5;
/// 同じ種類を続けて伝えない間（秒）
const NEED_REPEAT_SEC: f64 = 20.0 * 60.0;

/// キャラの寝る時刻と起きる時刻（時。0.5 なら 0:30）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Schedule {
    pub sleep_hour: f64,
    pub wake_hour: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NeedKind {
    Sleepy,
    Hungry,
    TalkTired,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Need {
    pub kind: NeedKind,
    /// 0〜1
    pub strength: f64,
    pub line: &'static str,
}

fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

fn hour_of(t: NaiveDateTime) -> f64 {
    t.hour() as f64 + t.minute() as f64 / MIN_PER_HOUR + t.second() as f64 / SEC_PER_HOUR
}

/// a から b まで、時計の上で進んだ時間（0〜24）
fn hours_from(a: f64, b: f64) -> f64 {
    (b - a).rem_euclid(HOURS_PER_DAY)
}

fn hours_between(a: NaiveDateTime, b: NaiveDateTime) -> f64 {
    (b - a).num_seconds() as f64 / SEC_PER_HOUR
}

impl Schedule {
    /// その時刻は寝ている時間か
    fn in_sleep(&self, hour: f64) -> bool {
        hours_from(self.sleep_hour, hour) < hours_from(self.sleep_hour, self.wake_hour)
    }

    /// 今回の会話の始まりに、寝ていたところを起こされたか（寝る時間を過ぎてから話し始めた）
    fn woken_at(&self, start: NaiveDateTime) -> bool {
        let h = hour_of(start);
        self.in_sleep(h) && hours_from(self.sleep_hour, h) >= ASLEEP_AFTER_HOURS
    }
}

/// 睡眠圧と体内時計からの眠気（0〜1。寝ぼけは入れない）。寝る時間を過ぎても起きていれば、睡眠圧は溜まり続ける
fn rhythm_sleepiness(hour: f64, s: &Schedule) -> f64 {
    let awake = hours_from(s.wake_hour, hour);
    let pressure = S_AT_WAKE + (1.0 - S_AT_WAKE) * (1.0 - (-awake / S_RISE_HOURS).exp());
    let peak = s.wake_hour - CIRCADIAN_PEAK_BEFORE_WAKE_HOURS;
    let circadian = CIRCADIAN_AMPLITUDE * (std::f64::consts::TAU * (hour - peak) / HOURS_PER_DAY).cos();
    // 昼食のあとの山（時計の上の近さで見る）
    let d = hours_from(s.wake_hour + AFTERNOON_DIP_AFTER_WAKE_HOURS, hour);
    let d = d.min(HOURS_PER_DAY - d);
    let dip = AFTERNOON_DIP * (-(d / AFTERNOON_DIP_WIDTH_HOURS).powi(2) / 2.0).exp();
    clamp01(pressure + circadian + dip - SLEEPINESS_OFFSET)
}

fn sleepy(now: NaiveDateTime, start: NaiveDateTime, s: &Schedule) -> Option<Need> {
    let hour = hour_of(now);
    let rhythm = rhythm_sleepiness(hour, s);
    if s.woken_at(start) && hours_between(start, now) < WOKEN_LINE_HOURS {
        let inertia = WOKEN_INERTIA * (-hours_between(start, now).max(0.0) / WOKEN_INERTIA_HOURS).exp();
        if inertia >= rhythm || s.in_sleep(hour) {
            return Some(Need { kind: NeedKind::Sleepy, strength: rhythm.max(inertia), line: "寝ていたところを起こされて、まだ眠くてぼんやりしている" });
        }
    }
    let awake = hours_from(s.wake_hour, hour);
    let inertia = if s.in_sleep(hour) { 0.0 } else { WAKE_INERTIA * (-awake / WAKE_INERTIA_HOURS).exp() };
    let strength = rhythm.max(inertia);
    if strength <= 0.0 {
        return None;
    }
    let line = if s.in_sleep(hour) {
        if strength >= VERY_SLEEPY { "いつもならもう寝ている時間で、かなり眠い" } else { "いつもならもう寝ている時間で、眠い" }
    } else if awake < JUST_WOKE_HOURS && inertia >= rhythm {
        "起きたばかりで、まだ少し眠い"
    } else if (awake - AFTERNOON_DIP_AFTER_WAKE_HOURS).abs() < AFTERNOON_DIP_LINE_WIDTHS * AFTERNOON_DIP_WIDTH_HOURS {
        "お昼のあとで、少し眠い"
    } else {
        "夜が遅くなって、眠くなってきている"
    };
    Some(Need { kind: NeedKind::Sleepy, strength, line })
}

fn hungry(hour: f64) -> Option<Need> {
    let since = MEAL_HOURS.iter().map(|m| hours_from(*m, hour)).fold(HOURS_PER_DAY, f64::min);
    let mut strength = clamp01((since - HUNGER_START_HOURS) / (HUNGER_FULL_HOURS - HUNGER_START_HOURS));
    if strength <= 0.0 {
        return None;
    }
    let line = if (MORNING_HOURS.0..MORNING_HOURS.1).contains(&hour) {
        "朝ごはんがまだで、お腹がすいている"
    } else if (MORNING_HOURS.1..=LUNCH_HOUR).contains(&hour) {
        "お昼前で、お腹がすいてきた"
    } else if hour > LUNCH_HOUR && hour < NIGHT_FROM_HOUR {
        "夕飯前で、お腹がすいている"
    } else {
        strength = strength.min(HUNGER_NIGHT_MAX);
        "夜ふけで、小腹がすいている"
    };
    Some(Need { kind: NeedKind::Hungry, strength, line })
}

fn talk_tired(minutes: f64) -> Option<Need> {
    let strength = clamp01((minutes - TALK_TIRED_START_MIN) / (TALK_TIRED_FULL_MIN - TALK_TIRED_START_MIN));
    (strength > 0.0).then_some(Need { kind: NeedKind::TalkTired, strength, line: "長く話していて、少し話し疲れてきた" })
}

/// いまの体の感じ（強さが 0 より大きいもの、強い順）。start は今回の会話の始まり
pub fn current_needs(now: NaiveDateTime, start: NaiveDateTime, schedule: &Schedule) -> Vec<Need> {
    let minutes = hours_between(start, now).max(0.0) * MIN_PER_HOUR;
    let hour = hour_of(now);
    let hunger = hungry(hour).map(|mut n| {
        if schedule.in_sleep(hour) {
            n.strength = n.strength.min(HUNGER_ASLEEP_MAX);
        }
        n
    });
    let mut needs: Vec<Need> = [sleepy(now, start, schedule), hunger, talk_tired(minutes)].into_iter().flatten().collect();
    needs.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    needs
}

/// 同じ種類を NEED_REPEAT_SEC に 1 回だけ伝える
#[derive(Debug, Default)]
pub struct NeedsPacer {
    /// 種類ごとに、最後に伝えた時刻（UNIX 秒）
    given: HashMap<NeedKind, f64>,
}

impl NeedsPacer {
    /// しきい値を超えた中でいちばん強く、しばらく伝えていないもの（数えない。伝えたら told を呼ぶ）
    pub fn pick<'a>(&self, needs: &'a [Need], now: f64) -> Option<&'a Need> {
        needs.iter().filter(|n| n.strength >= NEED_THRESHOLD).find(|n| {
            // 0 <=: 時計が戻っても、戻った分だけ全部を黙らせない（needs.py と同じ）
            !self.given.get(&n.kind).is_some_and(|t| (0.0..NEED_REPEAT_SEC).contains(&(now - t)))
        })
    }

    /// 伝えた（その注を添えた返答を鳴らし始めた）
    pub fn told(&mut self, kind: NeedKind, now: f64) {
        self.given.insert(kind, now);
    }
}

/// 体の感じの注。picked は今回伝えるもの。とても眠ければ、伝えない回も話し方を眠そうにする。言うことが無ければ空
pub fn body_note(name: &str, picked: Option<&Need>, needs: &[Need]) -> String {
    let mut lines = Vec::new();
    if let Some(n) = picked {
        // needs.py の needs_note と同じ文言
        lines.push(format!("いまの{name}の体の感じ: {}。話の流れに合うときだけ、自分のこととして一言ふれてよい。無理に話題にせず、続けて何度も言わない", n.line));
    }
    if needs.iter().any(|n| n.kind == NeedKind::Sleepy && n.strength >= VERY_SLEEPY) {
        lines.push("とても眠いので、返事は短めで、少しぼんやりした話し方になる。相手が眠れない・元気だと言っても、自分は眠いまま（相手に合わせて目が冴えたことにしない。眠いと毎回は言わない）".to_string());
    }
    if lines.is_empty() {
        return String::new();
    }
    format!("（{}）", lines.join("。"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    const S: Schedule = Schedule { sleep_hour: 0.5, wake_hour: 7.5 };

    fn at(day: u32, h: u32, m: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 11, day).and_then(|d| d.and_hms_opt(h, m, 0)).expect("date")
    }

    fn sleepiness(now: NaiveDateTime, start: NaiveDateTime) -> f64 {
        sleepy(now, start, &S).map_or(0.0, |n| n.strength)
    }

    #[test]
    fn sleepiness_follows_the_day() {
        // 昼間は眠くない・夜に上がる・寝る時間を過ぎて起きているともっと
        assert!(sleepiness(at(29, 10, 0), at(29, 10, 0)) < 0.15, "伝えるしきい値よりずっと下");
        assert!(sleepiness(at(29, 17, 0), at(29, 17, 0)) < 0.05);
        let night = [(22, 0), (23, 0), (23, 59)].map(|(h, m)| sleepiness(at(29, h, m), at(29, 21, 0)));
        assert!(night.windows(2).all(|w| w[0] < w[1]) && night[1] > 0.4 && night[1] < 0.65, "{night:?}");
        let up = sleepiness(at(30, 3, 0), at(29, 23, 0));
        assert!(up >= 0.9, "夜更かしの 3 時: {up}");
        // 昼食のあと
        let dip = sleepiness(at(29, 13, 30), at(29, 13, 30));
        assert!((0.4..0.6).contains(&dip), "{dip}");
        assert!(sleepiness(at(29, 16, 0), at(29, 16, 0)) < 0.1);
    }

    #[test]
    fn being_woken_and_just_waking_are_told_apart() {
        let woken = sleepy(at(30, 3, 0), at(30, 3, 0), &S).expect("sleepy");
        assert!(woken.line.contains("起こされて") && woken.strength >= 0.9, "{woken:?}");
        let stayed = sleepy(at(30, 1, 0), at(29, 23, 0), &S).expect("sleepy");
        assert!(stayed.line.contains("いつもならもう寝ている"), "{stayed:?}");
        let morning = sleepy(at(29, 7, 35), at(29, 7, 35), &S).expect("sleepy");
        assert!(morning.line.contains("起きたばかり") && morning.strength >= NEED_THRESHOLD, "{morning:?}");
        // 寝る時間の直後はまだ起きていた
        assert!(!S.woken_at(at(30, 0, 40)) && S.woken_at(at(30, 1, 10)));
        // 起こされて 2 時間たったら、もう「起こされて」とは言わない
        let later = sleepy(at(30, 5, 30), at(30, 3, 0), &S).expect("sleepy");
        assert!(later.line.contains("いつもならもう寝ている"), "{later:?}");
    }

    #[test]
    fn hunger_and_talk_fatigue_match_needs_py() {
        let h = hungry(11.5).expect("hungry");
        assert!(h.line.contains("お昼前") && (h.strength - 0.6).abs() < 1e-9, "{h:?}");
        assert!(hungry(8.0).is_none(), "朝ごはんのあと");
        assert!(hungry(2.0).is_some_and(|n| n.strength <= HUNGER_NIGHT_MAX));
        assert!(talk_tired(30.0).is_none());
        assert!((talk_tired(67.5).expect("tired").strength - 0.5).abs() < 1e-9);
        // 寝ている時間は伝えない（23 時はまだ起きている）
        let asleep = current_needs(at(30, 3, 0), at(30, 3, 0), &S);
        assert!(asleep.iter().all(|n| n.kind != NeedKind::Hungry || n.strength < NEED_THRESHOLD), "{asleep:?}");
        let late = current_needs(at(29, 23, 30), at(29, 23, 30), &S);
        assert!(late.iter().any(|n| n.kind == NeedKind::Hungry && n.strength >= NEED_THRESHOLD), "{late:?}");
    }

    #[test]
    fn pacer_waits_before_telling_the_same_kind_again() {
        let needs = current_needs(at(30, 1, 0), at(30, 0, 30), &S);
        let mut p = NeedsPacer::default();
        assert!(p.pick(&needs, 1000.0).is_some_and(|n| n.kind == NeedKind::Sleepy));
        assert!(p.pick(&needs, 1000.0).is_some_and(|n| n.kind == NeedKind::Sleepy), "選ぶだけでは数えない");
        p.told(NeedKind::Sleepy, 1000.0);
        let next = p.pick(&needs, 1100.0);
        assert!(next.is_none_or(|n| n.kind != NeedKind::Sleepy), "{next:?}");
        assert!(p.pick(&needs, 1000.0 + NEED_REPEAT_SEC).is_some_and(|n| n.kind == NeedKind::Sleepy));
        // 時計が戻ったら黙らせない
        assert!(p.pick(&needs, 0.0).is_some_and(|n| n.kind == NeedKind::Sleepy));
    }

    #[test]
    fn note_tells_the_need_and_the_sleepy_manner() {
        let needs = current_needs(at(30, 3, 0), at(30, 3, 0), &S);
        let n = body_note("ひより", needs.first(), &needs);
        assert!(n.starts_with("（いまのひよりの体の感じ: 寝ていたところを起こされて") && n.contains("返事は短めで"), "{n}");
        assert_eq!(body_note("ひより", None, &current_needs(at(29, 10, 0), at(29, 10, 0), &S)), "");
    }
}
