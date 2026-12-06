//! キャラの話し方がぶれないようにする（koewa-suite の voice_suite/remote/persona_guard.py の移植）。
//! - `fix_first_person`: 一人称の言い間違いを、読み上げる前に直す。
//! - `check_style`: 返答がキャラの口調からずれたか（タメ口なのに敬語・アシスタント口調・長すぎる）。
//! - `correction_note`: ずれた次の 1 回だけ、依頼の直前に添える注意。
//! - `good_example`: 話し方の実例に取っておいてよい返答か。
//!
//! Python は断片ごとに直すが、こちらは文がそろってから直すので、流れの途中で待つ処理はない。

use super::prompt::Profile;
use regex::Regex;
use std::sync::LazyLock;

/// 一人称として使われる語。「うち」（家）・「自分」は普通名詞としても多いので直さない
const KANJI_FORMS: [&str; 3] = ["私", "僕", "俺"];
const KANA_FORMS: [&str; 6] = ["わたくし", "あたし", "わたし", "ぼく", "おれ", "オレ"];
const KATA_BOKU: &str = "ボク";
/// この字が続く「私」は一人称ではない（私立・私服…）
const NOT_PRONOUN_AFTER_WATASHI: &str = "立服鉄物生語的用有見信設書学道事費達";
/// かなの一人称は、後ろがこれ（助詞・句読点）のときだけ一人称とみなす（「オレンジ」「ぼくじょう」）
const KANA_NEXT: &str = "はもがのにをとだねよっ、。！？!?…ーら";
const PARTICLES_BEFORE: &str = "はもがとてにのやへ、。！？!?…　 「";
/// これより長い返答は説明が長い（文の数）
const MAX_VOICE_SENTENCES: usize = 3;
/// 実例に取っておく長さ（文字）
const EXAMPLE_MIN_CHARS: usize = 4;
const EXAMPLE_MAX_CHARS: usize = 80;

static CASUAL_TONE: LazyLock<Regex> = LazyLock::new(|| Regex::new("タメ|ため口|カジュアル|フランク|くだけ|砕け|友達").expect("regex"));
static POLITE_TONE: LazyLock<Regex> = LazyLock::new(|| Regex::new("敬語|丁寧|です・?ます").expect("regex"));
static POLITE_END: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:です|ます|でした|ました|ません|でしょう|ございます|ください)(?:よ|ね|か|よね)?[。！？!?…]*$").expect("regex")
});
static ASSISTANT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new("AIとして|AIなので|アシスタント|お手伝い|お役に立て|何かございましたら|ご質問").expect("regex"));
static SENTENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^。！？!?\n]+[。！？!?]*").expect("regex"));

/// ずれた点
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StyleIssue {
    Polite,
    Assistant,
    TooLong,
    FirstPerson,
}

impl StyleIssue {
    fn label(self) -> &'static str {
        match self {
            Self::Polite => "敬語・丁寧語になっていた",
            Self::Assistant => "アシスタントのような言い回しになっていた",
            Self::TooLong => "説明が長くなっていた",
            Self::FirstPerson => "一人称を言い間違えていた",
        }
    }
}

fn is_kanji(c: char) -> bool {
    ('一'..='鿿').contains(&c) || c == '々'
}

fn is_kana(c: char) -> bool {
    ('ぁ'..='ゖ').contains(&c) || ('ァ'..='ヺ').contains(&c) || c == 'ー'
}

/// rest が一人称 `word` で始まり、前後の字から一人称と読めるか
fn is_pronoun(word: &str, prev: Option<char>, next: Option<char>) -> bool {
    if KANJI_FORMS.contains(&word) {
        // 公私・下僕
        if prev.is_some_and(is_kanji) {
            return false;
        }
        return !(word == "私" && next.is_some_and(|n| NOT_PRONOUN_AFTER_WATASHI.contains(n)));
    }
    if prev.is_some_and(|p| is_kana(p) && !PARTICLES_BEFORE.contains(p)) {
        return false;
    }
    next.is_none_or(|n| KANA_NEXT.contains(n))
}

/// 一人称の言い間違いを `first_person` に直す。直した文と、直した数を返す
pub fn fix_first_person(text: &str, first_person: &str) -> (String, usize) {
    let fp = first_person.trim();
    if fp.is_empty() {
        return (text.to_string(), 0);
    }
    let mut wrong: Vec<&str> = KANJI_FORMS
        .iter()
        .chain(KANA_FORMS.iter())
        .chain([KATA_BOKU].iter())
        .copied()
        .filter(|w| *w != fp && !fp.contains(w))
        .collect();
    wrong.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
    let (mut out, mut fixed, mut prev, mut rest) = (String::new(), 0, None, text);
    while let Some(c) = rest.chars().next() {
        let hit = wrong.iter().find(|w| rest.starts_with(**w));
        // いちばん長く合った語だけを調べる（合っても一人称でなければ直さない）
        if let Some(w) = hit
            && is_pronoun(w, prev, rest[w.len()..].chars().next())
        {
            out.push_str(fp);
            fixed += 1;
            prev = w.chars().last();
            rest = &rest[w.len()..];
            continue;
        }
        out.push(c);
        prev = Some(c);
        rest = &rest[c.len_utf8()..];
    }
    (out, fixed)
}

/// 返答がキャラの話し方からずれた点（ずれていなければ空）
pub fn check_style(reply: &str, profile: &Profile, voice: bool, first_person_fixed: usize) -> Vec<StyleIssue> {
    let mut issues = Vec::new();
    let tone = format!("{} {}", profile.tone, profile.relationship);
    let casual = CASUAL_TONE.is_match(&tone) && !POLITE_TONE.is_match(&profile.tone);
    let said: Vec<&str> = SENTENCE.find_iter(reply).map(|m| m.as_str().trim()).filter(|s| !s.is_empty()).collect();
    if casual && !said.is_empty() && said.iter().filter(|s| POLITE_END.is_match(s)).count() * 2 >= said.len() {
        issues.push(StyleIssue::Polite);
    }
    if ASSISTANT.is_match(reply) {
        issues.push(StyleIssue::Assistant);
    }
    if voice && said.len() > MAX_VOICE_SENTENCES {
        issues.push(StyleIssue::TooLong);
    }
    if first_person_fixed > 0 {
        issues.push(StyleIssue::FirstPerson);
    }
    issues
}

/// ずれた次の 1 回だけ添える注意（ずれが無ければ空）
pub fn correction_note(issues: &[StyleIssue], profile: &Profile) -> String {
    if issues.is_empty() {
        return String::new();
    }
    let name = if profile.ai_name.is_empty() { "あなた" } else { &profile.ai_name };
    let what: Vec<&str> = issues.iter().map(|i| i.label()).collect();
    let mut back = Vec::new();
    if !profile.tone.is_empty() {
        back.push(format!("口調は「{}」", profile.tone));
    }
    if !profile.first_person.is_empty() {
        back.push(format!("一人称は「{}」", profile.first_person));
    }
    if issues.contains(&StyleIssue::TooLong) {
        back.push("1〜2文の短い話し言葉".into());
    }
    format!(
        "直前の返答は{name}らしくなかった（{}）。今回は{name}のいつもの話し方に戻す: {}。このような注意があったことは返答に書かない。",
        what.join("・"),
        back.join("、")
    )
}

/// 話し方の実例に取っておいてよい返答か（ずれがなく、短い）
pub fn good_example(reply: &str, profile: &Profile) -> bool {
    (EXAMPLE_MIN_CHARS..=EXAMPLE_MAX_CHARS).contains(&reply.chars().count()) && check_style(reply, profile, true, 0).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_person_is_fixed_only_when_it_is_a_pronoun() {
        assert_eq!(fix_first_person("僕もそう思う。", "私"), ("私もそう思う。".into(), 1));
        assert_eq!(fix_first_person("あたしは好き！ ぼくは嫌い。", "うち"), ("うちは好き！ うちは嫌い。".into(), 2));
        // 普通名詞・語の途中は直さない
        for s in ["下僕と公私の話", "私立の学校", "オレンジがおれた", "ぼくじょうに行く"] {
            assert_eq!(fix_first_person(s, "うち").1, 0, "{s}");
        }
        assert_eq!(fix_first_person("私はそう", "私").1, 0);
        assert_eq!(fix_first_person("僕はそう", "").1, 0, "一人称が空なら直さない");
    }

    #[test]
    fn style_drift_is_found() {
        let p = Profile::default();
        assert!(check_style("そうなんだ、いいね！", &p, true, 0).is_empty());
        assert_eq!(check_style("そうなんですね。いいと思います。", &p, true, 0), [StyleIssue::Polite]);
        assert_eq!(check_style("AIとして、お手伝いするね", &p, true, 0), [StyleIssue::Assistant]);
        assert_eq!(check_style("うん。そう。だね。いいね。", &p, true, 0), [StyleIssue::TooLong]);
        assert!(check_style("うん。そう。だね。いいね。", &p, false, 0).is_empty());
        assert_eq!(check_style("いいね", &p, true, 1), [StyleIssue::FirstPerson]);
        let polite = Profile { tone: "丁寧な敬語".into(), ..Profile::default() };
        assert!(check_style("そうなんですね。", &polite, true, 0).is_empty());
    }

    #[test]
    fn note_and_examples() {
        let p = Profile::default();
        let note = correction_note(&[StyleIssue::Polite, StyleIssue::TooLong], &p);
        assert!(note.contains("敬語・丁寧語になっていた・説明が長くなっていた") && note.contains("一人称は「私」") && note.contains("1〜2文"));
        assert!(correction_note(&[], &p).is_empty());
        assert!(good_example("やばい、それは笑う！", &p));
        assert!(!good_example("ん", &p) && !good_example("承知しました。", &p));
    }
}
