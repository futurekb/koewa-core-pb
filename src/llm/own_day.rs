//! 話し相手自身の小さな一日（koewa-suite の own_day.py を移した）。
//! 「今日何してた？」と聞かれたとき、相手の一日を自分のことのように話したり、聞かれるたびに違う一日を作ったりしないよう、
//! 1 日 1 回（日は DAY_ROLLOVER_HOUR で変わる。深夜 1 時はまだ前の日の夜）、空き時間に LLM が朝・昼・夕方・夜を一文ずつ書く。
//! 依頼には、その時刻までに過ぎた部分を「自分の過ごし方」として添える。同じ日は同じ答え、前の日の分も「昨日は？」に使う。
//! koewa-core だけの違い: 「何か面白い話して」と頼まれたら、ここから小さな出来事を話させる（EarFun の会話 2026-11-29 で、話の種が無く何も出なかった）。
//! 話し相手（ユーザー）はここに出さない。保存は心（psyche）の JSON の中。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::chat::{Message, Role};
use super::timeline::{DAY_ROLLOVER_HOUR, local_time};

/// 一日の部分と、その部分が始まる時刻（その時刻を過ぎたら話してよい）
pub const PARTS: [(&str, &str, u32); 4] = [("morning", "朝", 7), ("noon", "昼", 12), ("evening", "夕方", 17), ("night", "夜", 20)];
/// 取っておく日数
const KEEP_DAYS: usize = 3;
/// 1 つの部分の長さの上限（文字）
const PART_MAX_CHARS: usize = 60;
/// 一日を書かせるときのトークンの上限
pub const OWN_DAY_MAX_TOKENS: u32 = 600;
const DAY_SECS: f64 = 24.0 * 3600.0;
const HOUR_SECS: f64 = 3600.0;
const WEEKDAYS: [&str; 7] = ["月", "火", "水", "木", "金", "土", "日"];

/// koewa-suite と同じ文言（{name}・{max_chars} を入れる）
const OWN_DAY_INSTRUCTIONS: &str = r#"あなたは会話キャラクター「{name}」の一日を決める係です。{name}の今日の過ごし方を、朝・昼・夕方・夜それぞれ一文で決め、次の形の JSON だけで出力してください。

{"morning": "朝にしたこと", "noon": "昼にしたこと", "evening": "夕方にしたこと", "night": "夜にしたこと"}

- 家事・散歩・料理・読書・買い物・天気や季節を感じたことなど、小さくて普通の出来事にする。具体的に（何を作った・何を見た）
- {name}の性格と好きなものに合わせる。昨日と同じにはしない
- 話し相手（ユーザー）は出さない。誰かと会った・話したことにもしない
- 仕事・学校・旅行・事故のような大きな出来事にはしない
- 夜は寝る前にしたこと（眠ったことにはしない。夜に話しかけられることがある）
- 1つ{max_chars}字以内。「〜した」で終える"#;

/// その時刻が属する日（"2026-11-30"）。DAY_ROLLOVER_HOUR より前は前の日
pub fn day_key(now: f64) -> String {
    local_time(now - DAY_ROLLOVER_HOUR as f64 * HOUR_SECS).map(|t| t.format("%Y-%m-%d").to_string()).unwrap_or_default()
}

/// "2026-11-30" → "11/30（月）"
fn label(key: &str) -> String {
    match chrono::NaiveDate::parse_from_str(key, "%Y-%m-%d") {
        Ok(d) => {
            use chrono::Datelike;
            format!("{}/{}（{}）", d.month(), d.day(), WEEKDAYS[d.weekday().num_days_from_monday() as usize])
        }
        Err(_) => key.to_string(),
    }
}

/// いまの日のうち、始まった部分の名前
pub fn parts_so_far(now: f64) -> Vec<&'static str> {
    use chrono::Timelike;
    let Some(t) = local_time(now) else { return Vec::new() };
    let hour = t.hour() + if t.hour() < DAY_ROLLOVER_HOUR { 24 } else { 0 };
    PARTS.iter().filter(|(_, _, starts)| hour >= *starts).map(|(name, _, _)| *name).collect()
}

/// 文だけを取る（数や入れ子が返ってきたら捨てる）。空白を詰めて長さを切る
fn clean(v: Option<&Value>) -> String {
    let Some(Value::String(s)) = v else { return String::new() };
    s.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(PART_MAX_CHARS).collect()
}

/// これまでの日: 日 → (部分 → 一文)
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OwnDay {
    pub days: BTreeMap<String, BTreeMap<String, String>>,
}

impl OwnDay {
    /// その時刻の日を、もう書いてあるか
    pub fn has(&self, now: f64) -> bool {
        self.days.contains_key(&day_key(now))
    }

    /// その時刻の日を書かせる依頼（前の日も見せて、同じにしない）
    pub fn messages(&self, name: &str, persona: &str, likes: &[String], now: f64) -> Vec<Message> {
        let yesterday = self.days.get(&day_key(now - DAY_SECS));
        let mut lines = vec![
            format!("# {name}について"),
            if persona.trim().is_empty() { "（特になし）".to_string() } else { persona.trim().to_string() },
            format!("好きなもの: {}", if likes.is_empty() { "（まだない）".to_string() } else { likes.join("、") }),
            format!("# 今日: {}", label(&day_key(now))),
        ];
        if let Some(y) = yesterday.filter(|y| !y.is_empty()) {
            lines.push("# 昨日の過ごし方（同じにしない）".into());
            lines.extend(PARTS.iter().filter_map(|(n, l, _)| y.get(*n).map(|t| format!("- {l}: {t}"))));
        }
        let system = OWN_DAY_INSTRUCTIONS.replace("{name}", name).replace("{max_chars}", &PART_MAX_CHARS.to_string());
        vec![Message::new(Role::System, system), Message::new(Role::User, lines.join("\n"))]
    }

    /// 書いた一日を取っておく。使える部分が無ければ false
    pub fn store(&mut self, result: &Map<String, Value>, now: f64) -> bool {
        let parts: BTreeMap<String, String> =
            PARTS.iter().map(|(n, _, _)| (n.to_string(), clean(result.get(*n)))).filter(|(_, v)| !v.is_empty()).collect();
        if parts.is_empty() {
            return false;
        }
        self.days.insert(day_key(now), parts);
        while self.days.len() > KEEP_DAYS {
            let oldest = self.days.keys().next().cloned().unwrap_or_default();
            self.days.remove(&oldest);
        }
        true
    }

    /// 依頼に添える注: 今日のうち過ぎた部分と、前の日。何も無ければ空
    pub fn note(&self, name: &str, now: f64) -> String {
        let key = day_key(now);
        let so_far = parts_so_far(now);
        let told: Vec<(&str, &String)> = match self.days.get(&key) {
            Some(today) => PARTS.iter().filter(|(n, _, _)| so_far.contains(n)).filter_map(|(n, l, _)| today.get(*n).map(|t| (*l, t))).collect(),
            None => Vec::new(),
        };
        let ykey = day_key(now - DAY_SECS);
        let yesterday = self.days.get(&ykey).filter(|y| !y.is_empty());
        if told.is_empty() && yesterday.is_none() {
            return String::new();
        }
        let mut lines = vec![format!(
            "# {name}自身の過ごし方（あなた自身の体験。相手の体験ではない。自分のことを聞かれたらこれをもとに答え、ここに無いことは、これと矛盾しない小さなことだけにする。相手の話や覚えていることを自分の体験にしない。「何か話して」「面白い話ある？」と頼まれたら、ここか自分の好きなものから小さな出来事や発見を1つ、自分から話す。「特にない」で終えない）"
        )];
        // 「今日」と書くと、深夜（日付が変わってから DAY_ROLLOVER_HOUR まで）は時刻の注の日付と食い違う。日付で書く（koewa-suite と同じ）
        if !told.is_empty() {
            lines.push(format!("{}の朝から今まで:", label(&key)));
            lines.extend(told.iter().map(|(l, t)| format!("- {l}: {t}")));
        }
        if let Some(y) = yesterday {
            lines.push(format!("その前の日 {}:", label(&ykey)));
            lines.extend(PARTS.iter().filter_map(|(n, l, _)| y.get(*n).map(|t| format!("- {l}: {t}"))));
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Local, TimeZone};

    fn at(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> f64 {
        Local.with_ymd_and_hms(y, mo, d, h, mi, 0).single().expect("local time").timestamp() as f64
    }

    fn obj(json: &str) -> Map<String, Value> {
        serde_json::from_str(json).expect("json")
    }

    #[test]
    fn the_day_turns_at_five() {
        assert_eq!(day_key(at(2026, 11, 30, 1, 0)), "2026-11-29", "深夜 1 時はまだ前の日");
        assert_eq!(day_key(at(2026, 11, 30, 4, 59)), "2026-11-29");
        assert_eq!(day_key(at(2026, 11, 30, 5, 0)), "2026-11-30");
        assert_eq!(parts_so_far(at(2026, 11, 30, 6, 0)), Vec::<&str>::new());
        assert_eq!(parts_so_far(at(2026, 11, 30, 13, 0)), vec!["morning", "noon"]);
        assert_eq!(parts_so_far(at(2026, 12, 1, 1, 0)), vec!["morning", "noon", "evening", "night"], "深夜は前の日の夜まで");
        assert_eq!(label("2026-11-30"), "11/30（月）");
    }

    #[test]
    fn only_the_parts_already_over_are_told() {
        let mut d = OwnDay::default();
        let noon = at(2026, 11, 30, 13, 0);
        assert!(d.note("ひより", noon).is_empty(), "まだ何も無い");
        assert!(d.store(&obj(r#"{"morning": "パンを焼いた", "noon": "公園を  散歩した", "evening": "カレーを作った", "night": 1}"#), noon));
        assert!(d.has(noon) && !d.has(noon + DAY_SECS));
        let n = d.note("ひより", noon);
        assert!(n.starts_with("# ひより自身の過ごし方") && n.contains("11/30（月）の朝から今まで:\n- 朝: パンを焼いた\n- 昼: 公園を 散歩した"), "{n}");
        assert!(!n.contains("カレー"), "夕方はまだ: {n}");
        // 次の日の朝 6 時: 今日の分はまだ無く、前の日がある
        let n = d.note("ひより", at(2026, 12, 1, 6, 0));
        assert!(n.contains("その前の日 11/30（月）:\n- 朝: パンを焼いた") && n.contains("- 夕方: カレーを作った") && !n.contains("夜:"), "{n}");
    }

    #[test]
    fn useless_answers_are_not_kept_and_old_days_go() {
        let mut d = OwnDay::default();
        assert!(!d.store(&obj(r#"{"morning": 1000000000000000}"#), at(2026, 11, 30, 9, 0)));
        for day in 25..30 {
            assert!(d.store(&obj(r#"{"morning": "掃除した"}"#), at(2026, 11, day, 9, 0)));
        }
        assert_eq!(d.days.keys().cloned().collect::<Vec<_>>(), vec!["2026-11-27", "2026-11-28", "2026-11-29"]);
        let m = d.messages("ひより", "", &[], at(2026, 11, 30, 9, 0));
        assert!(m[1].content.contains("# 昨日の過ごし方（同じにしない）\n- 朝: 掃除した") && m[1].content.contains("（特になし）"), "{}", m[1].content);
    }
}
