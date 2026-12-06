//! 時間の流れの注（koewa-core だけ）。LLM は履歴がいつの会話か知らないので、
//! 3 日前の履歴を「いまの話」として続けたり、さっき話したばかりなのに「久しぶり」と言ったりする。
//! 保存した往復の日時から、前回の会話はいつか・今回の会話はいつからか・前のやりとりからどれだけ空いたかを、依頼ごとに添える。
//! koewa-suite の elapsed_phrase（あいさつのときだけ使う）を土台に、毎回の依頼へ広げた。

use chrono::{Datelike, NaiveDate, NaiveDateTime, TimeDelta, Timelike};

use super::chat::{Message, Role};
use super::prompt::{WEEKDAYS, day_period};

/// 一日が変わる時刻（時）。寝るまでは前の日が「今日」（koewa-core だけ。時刻・記憶の日付・天気・自分の一日で共通）
pub const DAY_ROLLOVER_HOUR: u32 = 5;

/// その日時を過ごしている日（DAY_ROLLOVER_HOUR より前は前の日）
pub fn lived_date(t: NaiveDateTime) -> NaiveDate {
    (t - TimeDelta::hours(DAY_ROLLOVER_HOUR.into())).date()
}

/// これだけ空いたら別の会話とみなす（それより前の履歴は「前回の会話」）
pub const CONVERSATION_GAP_SEC: f64 = 30.0 * 60.0;
/// 会話の中で、これだけ空いたら「前のやりとりから N 分空いた」と言う
const PAUSE_NOTE_SEC: f64 = 5.0 * 60.0;
/// 今回の会話がこれだけ続いたら、続いている長さを言う
const LENGTH_NOTE_SEC: f64 = 10.0 * 60.0;
/// 前回からこれ未満なら、さっきの続き（「久しぶり」と言わない）
const CONTINUED_SEC: f64 = 3.0 * 3600.0;
/// 前回からこれだけ空いたら、しばらくぶり（koewa-suite の psyche.MISSED_AFTER_SEC と同じ 2 日。暦の日付の差ではなく経過で見る）
const MISSED_SEC: f64 = 2.0 * 86400.0;
/// 1 往復の履歴のメッセージの数（相手の発言と返事）
pub const MESSAGES_PER_EXCHANGE: usize = 2;
const NANOS_PER_SEC: f64 = 1e9;
/// 日付を添えるのはこの日数まで（それより前は「N 日前」だけ）
const DATED_DAYS: i64 = 7;
const SEC_PER_MIN: f64 = 60.0;
const MIN_PER_HOUR: i64 = 60;

/// 経過の言い方（「20分前」「今日の昼（4時間前）」「昨日の夜」「3日前（11/26（木）の夜）」）
fn ago(then: NaiveDateTime, now: NaiveDateTime) -> String {
    let minutes = ((now - then).num_seconds() as f64 / SEC_PER_MIN) as i64;
    let day = lived_date(then);
    let days = (lived_date(now) - day).num_days();
    let period = day_period(then.hour());
    let date = format!("{}/{}（{}）", day.month(), day.day(), WEEKDAYS[day.weekday().num_days_from_monday() as usize]);
    if minutes < MIN_PER_HOUR {
        format!("{}分前", minutes.max(1))
    } else if days <= 0 {
        format!("今日の{period}（{}時間前）", minutes / MIN_PER_HOUR)
    } else if days == 1 {
        format!("昨日の{period}")
    } else if days <= DATED_DAYS {
        format!("{days}日前（{date}の{period}）")
    } else {
        format!("{days}日前（{date}）")
    }
}

/// 長さの言い方（「45分」「1時間20分」）
fn span(sec: f64) -> String {
    let minutes = (sec / SEC_PER_MIN) as i64;
    match (minutes / MIN_PER_HOUR, minutes % MIN_PER_HOUR) {
        (0, m) => format!("{}分", m.max(1)),
        (h, 0) => format!("{h}時間"),
        (h, m) => format!("{h}時間{m}分"),
    }
}

fn secs(a: NaiveDateTime, b: NaiveDateTime) -> f64 {
    (b - a).num_milliseconds() as f64 / 1000.0
}

/// 今回の会話の始まりと、前回の会話の最後の往復の日時。いまから遡って、CONVERSATION_GAP_SEC 以上空いた所で切る。
/// 今回の会話にまだ往復が無ければ、始まりは now
pub fn conversation_bounds(times: &[NaiveDateTime], now: NaiveDateTime) -> (NaiveDateTime, Option<NaiveDateTime>) {
    let mut start = now;
    for &t in times.iter().rev() {
        if secs(t, start) >= CONVERSATION_GAP_SEC {
            return (start, Some(t));
        }
        start = t;
    }
    (start, None)
}

/// 前回の会話と今回の会話の境目に、履歴の中で置く印（「（ここまでは 11/26（木）の夜の会話。ここからは今日の朝の新しい会話）」）。
/// 注だけでは、3 日前の履歴をいまの話として続けた。日付は今回の会話の始まりから見た言い方なので、会話の間は変わらない（依頼の読み直しを増やさない）
pub fn break_mark(previous: NaiveDateTime, start: NaiveDateTime) -> String {
    let period = day_period(previous.hour());
    let (day, today) = (lived_date(previous), lived_date(start));
    let when = match (today - day).num_days() {
        0 => format!("同じ日の{period}"),
        1 => format!("前の日の{period}"),
        _ => format!("{}/{}（{}）の{period}", day.month(), day.day(), WEEKDAYS[day.weekday().num_days_from_monday() as usize]),
    };
    format!("（ここまでは{when}の会話。ここからは{}/{}の{}の、新しい会話）", today.month(), today.day(), day_period(start.hour()))
}

/// 時間の流れの注の見出し
const TIMELINE_HEADER: &str = "# 時間の流れ（いつの話かのつじつまを合わせるのに使う。何分・何日と数字で言い出さない）";

/// 時間の流れの注の行。(前回の会話・今回の会話の長さの行, 前のやりとりから空いた行)
fn timeline_lines(times: &[NaiveDateTime], now: NaiveDateTime) -> (Vec<String>, Option<String>) {
    let Some(&last) = times.last() else { return (Vec::new(), None) };
    let (start, previous) = conversation_bounds(times, now);
    let mut lines = Vec::new();
    let mut pause_line = None;
    if let Some(prev) = previous {
        let gap = secs(prev, start);
        let mut line = format!("- 前回の会話は{}。履歴のうち前回の分はそのときの会話で、いまの話ではない。", ago(prev, now));
        if start == now {
            if gap < CONTINUED_SEC {
                line.push_str("少し空いただけなので「久しぶり」とは言わない。");
            } else if gap >= MISSED_SEC {
                line.push_str("しばらくぶりに話すので、最初の返事で「久しぶり」と軽く触れる。前回の予定・体調・やりかけのことは、もう済んでいるかもしれないので「あれはどうなった？」のように聞いてよい。");
            }
        }
        lines.push(line);
    }
    if start < now {
        let length = secs(start, now);
        if length >= LENGTH_NOTE_SEC {
            lines.push(format!("- 今回の会話は{}時{:02}分からで、{}続いている。", start.hour(), start.minute(), span(length)));
        }
        let pause = secs(last, now);
        if pause >= PAUSE_NOTE_SEC {
            pause_line = Some(format!("- 前のやりとりから{}空いた（その間、相手は別のことをしていたかもしれない）。", span(pause)));
        }
    }
    (lines, pause_line)
}

/// 時間の流れの注。times はこれまでの往復の日時（古い順）、now はいま（これから返事をする）。言うことが無ければ空
pub fn timeline_note(times: &[NaiveDateTime], now: NaiveDateTime) -> String {
    let (mut lines, pause) = timeline_lines(times, now);
    lines.extend(pause);
    if lines.is_empty() {
        return String::new();
    }
    format!("{TIMELINE_HEADER}\n{}", lines.join("\n"))
}

/// 時間の流れの注を 2 つに分ける: (会話の間ほぼ変わらない注, 前のやりとりから空いたことの注)。
/// 後ろのものは返事をする時刻で決まるので、先読みには入れず、依頼のときに作る（空いていなければ空）。
/// 前の注があるときは、見出しを繰り返さず行だけにする（前の注と合わせて読むと timeline_note と同じ文言になる）
pub fn timeline_notes(times: &[NaiveDateTime], now: NaiveDateTime) -> (String, String) {
    let (lines, pause) = timeline_lines(times, now);
    let steady = if lines.is_empty() { String::new() } else { format!("{TIMELINE_HEADER}\n{}", lines.join("\n")) };
    let pause = match pause {
        Some(line) if steady.is_empty() => format!("{TIMELINE_HEADER}\n{line}"),
        Some(line) => line,
        None => String::new(),
    };
    (steady, pause)
}

/// 履歴の窓（history の後ろ window 個）に、前回の会話との境目の印を入れたもの。times は往復ごとの日時（古い順。history の往復と 1 対 1）。
/// 境目が窓の外なら入れない
pub fn window_with_break(history: &[Message], window: usize, times: &[NaiveDateTime], now: NaiveDateTime) -> Vec<Message> {
    let offset = history.len().saturating_sub(window);
    let mut recent = history[offset..].to_vec();
    let (start, previous) = conversation_bounds(times, now);
    let current = times.iter().filter(|t| **t >= start).count();
    if let Some(prev) = previous
        && let Some(at) = history.len().checked_sub(MESSAGES_PER_EXCHANGE * current).and_then(|i| i.checked_sub(offset))
    {
        recent.insert(at, Message::new(Role::System, break_mark(prev, start)));
    }
    recent
}

/// 保存した時刻（UNIX 秒）を現地の日時に。読めなければ None
pub fn local_time(secs: f64) -> Option<NaiveDateTime> {
    let whole = secs.floor();
    let nanos = ((secs - whole) * NANOS_PER_SEC) as u32;
    chrono::DateTime::from_timestamp(whole as i64, nanos).map(|t| t.with_timezone(&chrono::Local).naive_local())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    /// 2026-11-29（日）の h:m
    fn at(day: u32, h: u32, m: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 11, day).and_then(|d| d.and_hms_opt(h, m, 0)).expect("date")
    }

    #[test]
    fn nothing_to_say_without_history_or_in_a_flowing_talk() {
        assert_eq!(timeline_note(&[], at(29, 2, 0)), "");
        assert_eq!(timeline_note(&[at(29, 1, 58), at(29, 1, 59)], at(29, 2, 0)), "", "続いている短い会話");
    }

    #[test]
    fn first_turn_after_days_says_it_has_been_a_while() {
        let n = timeline_note(&[at(26, 21, 0), at(26, 21, 5)], at(29, 2, 0));
        assert!(n.contains("前回の会話は2日前（11/26（木）の夜）。"), "{n}");
        assert!(n.contains("しばらくぶりに話すので"), "{n}");
        let (start, prev) = conversation_bounds(&[at(26, 21, 0), at(26, 21, 5)], at(29, 2, 0));
        assert_eq!((start, prev), (at(29, 2, 0), Some(at(26, 21, 5))));
        assert_eq!(break_mark(at(26, 21, 5), start), "（ここまでは11/26（木）の夜の会話。ここからは11/28の深夜の、新しい会話）");
        assert_eq!(break_mark(at(28, 21, 5), at(29, 9, 0)), "（ここまでは前の日の夜の会話。ここからは11/29の朝の、新しい会話）");
        assert!(!n.contains("今回の会話は"), "{n}");
    }

    #[test]
    fn short_break_is_not_a_long_absence() {
        let n = timeline_note(&[at(29, 0, 10)], at(29, 1, 10));
        assert!(n.contains("前回の会話は今日の深夜（1時間前）。") && n.contains("「久しぶり」とは言わない"), "{n}");
        let y = timeline_note(&[at(28, 20, 0)], at(29, 9, 0));
        assert!(y.contains("昨日の夜") && !y.contains("しばらくぶり") && !y.contains("久しぶり"), "{y}");
    }

    #[test]
    fn later_turns_keep_the_previous_talk_and_tell_the_length() {
        // 3 日前の会話のあと、今日 1:30 から話している
        let times = [at(26, 21, 0), at(29, 1, 30), at(29, 1, 40), at(29, 1, 50)];
        let n = timeline_note(&times, at(29, 2, 0));
        assert!(n.contains("前回の会話は2日前") && !n.contains("しばらくぶり"), "最初の返事でだけ触れる: {n}");
        assert_eq!(conversation_bounds(&times, at(29, 2, 0)), (at(29, 1, 30), Some(at(26, 21, 0))));
        assert!(n.contains("今回の会話は1時30分からで、30分続いている。"), "{n}");
        assert!(n.contains("前のやりとりから10分空いた"), "{n}");
    }

    #[test]
    fn break_mark_goes_before_the_current_conversation_in_the_window() {
        let m = |s: &str| Message::new(Role::User, s);
        // 前回 2 往復（3 日前）、今回 1 往復
        let history = [m("a"), m("b"), m("c"), m("d"), m("e"), m("f")];
        let times = [at(26, 21, 0), at(26, 21, 5), at(29, 1, 50)];
        let w = window_with_break(&history, 6, &times, at(29, 2, 0));
        assert_eq!(w.len(), 7);
        assert_eq!(w[4].role, Role::System);
        assert_eq!(w[5].content, "e");
        // 窓が前回の 1 往復と今回だけ
        let w = window_with_break(&history, 4, &times, at(29, 2, 0));
        assert_eq!((w[2].role, w[0].content.as_str()), (Role::System, "c"));
        // 今回の会話の始まり（まだ往復が無い）: 末尾に置く
        let w = window_with_break(&history[..4], 4, &times[..2], at(29, 2, 0));
        assert_eq!(w.last().map(|x| x.role), Some(Role::System));
        // 境目が窓の先頭: 先頭に置く
        assert_eq!(window_with_break(&history, 2, &times, at(29, 2, 0))[0].role, Role::System);
        // 境目が窓の外（今回の会話が窓より長い）・前回が無い: 入れない
        let longer = [at(26, 21, 0), at(29, 1, 40), at(29, 1, 50)];
        assert_eq!(window_with_break(&history, 2, &longer, at(29, 2, 0)).len(), 2);
        assert_eq!(window_with_break(&history[4..], 2, &times[2..], at(29, 2, 0)).len(), 2);
    }

    #[test]
    fn a_day_and_a_bit_is_not_a_long_absence() {
        // 暦では 2 日違うが、25.5 時間しかたっていない
        let n = timeline_note(&[at(27, 23, 0)], at(29, 0, 30));
        assert!(!n.contains("しばらくぶり"), "{n}");
    }

    #[test]
    fn the_day_lasts_until_five() {
        // At 0:51 on the 30th, the evening of the 28th is "yesterday"
        assert_eq!(ago(at(28, 20, 0), at(30, 0, 51)), "昨日の夜");
        assert_eq!(ago(at(29, 1, 0), at(29, 10, 0)), "昨日の深夜");
        assert_eq!(ago(at(26, 1, 0), at(29, 10, 0)), "4日前（11/25（水）の深夜）");
        assert!(break_mark(at(29, 1, 0), at(29, 10, 0)).starts_with("（ここまでは前の日の深夜の会話。"));
    }

    #[test]
    fn spans_and_old_dates_read_naturally() {
        assert_eq!(span(80.0 * 60.0), "1時間20分");
        assert_eq!(span(120.0 * 60.0), "2時間");
        assert_eq!(span(10.0), "1分");
        assert_eq!(ago(at(1, 12, 0), at(29, 12, 0)), "28日前（11/1（日））");
        assert_eq!(ago(at(29, 11, 50), at(29, 12, 0)), "10分前");
    }

    #[test]
    fn pause_note_is_split_from_the_steady_note() {
        let times = [at(28, 20, 0), at(29, 0, 0), at(29, 0, 10)];
        let (steady, pause) = timeline_notes(&times, at(29, 0, 13));
        assert!(steady.contains("前回の会話は") && pause.is_empty(), "3 分なら空いたとは言わない: {steady}");
        let (steady, pause) = timeline_notes(&times, at(29, 0, 20));
        assert!(steady.contains("続いている") && !steady.contains("空いた") && pause.starts_with("- 前のやりとりから"), "見出しは繰り返さない: {steady} / {pause}");
        assert_eq!(timeline_note(&times, at(29, 0, 20)), format!("{steady}\n{pause}"));
        // 見出しの後ろに続く行が無いときは、空いた注が見出しを持つ
        let (steady, pause) = timeline_notes(&[at(29, 0, 0)], at(29, 0, 7));
        assert!(steady.is_empty() && pause.starts_with("# 時間の流れ") && pause.contains("前のやりとりから"), "{pause}");
    }
}
