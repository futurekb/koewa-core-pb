//! 文字起こしに渡す語彙（hotwords）: 人格の名前と相手の呼び名。
//! Whisper は聞き慣れない名前を「6000」のような別の語にしてしまうので、名前を先に見せて寄せる。
//! 会話から覚えた語彙（Store::learned_hotwords。#105 Stage 4）は with_learned で後ろに足す。足すのは Store::confirmed_word を通った語と、
//! 訂正で言い直された語だけ（聞き違いの語を渡すと、同じ聞き違いを呼ぶ。storage::hearing・storage::vocabulary）。
//! 名前の書き方はカタカナにそろえる（Whisper は名前をカタカナで書くことが多く、ひらがなで見せると「ひより」と「日和」のように割れる）。

use crate::kana::to_katakana;

/// 語彙の区切り（koewa-suite の hotwords_from_words と同じ）
pub const SEPARATOR: &str = "、";

/// 名前の並びから語彙の文字列を作る（カタカナにそろえる・空と重複は除く）
pub fn build_hotwords(names: &[&str]) -> String {
    let mut words: Vec<String> = Vec::new();
    for n in names {
        let w = to_katakana(n.trim());
        if !w.is_empty() && !words.contains(&w) {
            words.push(w);
        }
    }
    words.join(SEPARATOR)
}

/// 会話から覚えた語を足す上限（語の数と、語彙全体の文字数）。Whisper のプロンプトで語彙に使えるのは 223 トークンまでで、
/// 日本語は 1 文字 1〜2 トークン。長い語彙は書き写し（echoes_hotwords）も増やすので、余裕を持たせる
pub const LEARNED_MAX: usize = 16;
pub const TOTAL_CHARS_MAX: usize = 100;

/// base（手書きの語彙か名前から作った語彙）の後ろに、覚えた語を足す。base は削らない（手書きが優先）。
/// 覚えた語は書かれたままの表記で足す（文字起こしが書いた形。カタカナにそろえると漢字・ひらがなの名前が変わる）。足した語を返す
pub fn with_learned(base: &str, learned: &[String]) -> (String, Vec<String>) {
    let mut words = split(base);
    let key = |w: &str| to_katakana(w).to_lowercase();
    let mut added = Vec::new();
    for w in learned.iter().map(|w| w.trim()).filter(|w| !w.is_empty() && !w.contains(|c: char| c.is_whitespace() || matches!(c, '、' | ',' | '，'))) {
        if added.len() >= LEARNED_MAX {
            break;
        }
        if words.iter().any(|x| key(x) == key(w)) {
            continue;
        }
        let len: usize = words.iter().map(|x| x.chars().count() + 1).sum::<usize>() + w.chars().count();
        if len > TOTAL_CHARS_MAX {
            continue;
        }
        words.push(w.to_string());
        added.push(w.to_string());
    }
    (words.join(SEPARATOR), added)
}

/// 語彙の文字列を語に分ける（「、」「,」「，」と空白で区切る）
pub fn split(hotwords: &str) -> Vec<String> {
    hotwords
        .split(|c: char| c.is_whitespace() || matches!(c, '、' | ',' | '，'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// 書き写しとみなす語の種類の数（koewa-suite の HOTWORD_ECHO_MIN）。名前を 1 つ呼んだだけ（「ひより」）は本当の発話
const MIN_ECHO_DISTINCT: usize = 2;
/// 語が 1 種類でも、これだけ繰り返したら書き写しとみなす
const MIN_ECHO_REPEATS: usize = 3;

/// 文字起こしが語彙の書き写しだけか（語彙の語と句読点・空白だけでできていて、2 種類以上の語か、同じ語の 3 回以上の繰り返し）。
/// Whisper は無音や雑音の上で、初期プロンプトの語彙をそのまま書くことがある。信頼度が低いときだけ捨てるのは呼び出し側
pub fn echoes_hotwords(text: &str, hotwords: &str) -> bool {
    let mut rest = to_katakana(&super::hallucination::bare(text)).to_lowercase();
    let mut words: Vec<String> = split(hotwords).iter().map(|w| to_katakana(w).to_lowercase()).collect();
    // 長い語から消す（短い語が長い語の一部のときに取り残さない）
    words.sort();
    words.dedup();
    words.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
    let (mut distinct, mut total) = (0, 0);
    for w in &words {
        let n = rest.matches(w.as_str()).count();
        distinct += usize::from(n > 0);
        total += n;
        rest = rest.replace(w.as_str(), "");
    }
    rest.is_empty() && (distinct >= MIN_ECHO_DISTINCT || total >= MIN_ECHO_REPEATS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learned_words_follow_the_base_within_the_limit() {
        let learned: Vec<String> = ["モカ", "ひより", "静岡", "a b", "長い名前".repeat(30).as_str()].iter().map(|s| s.to_string()).collect();
        let (all, added) = with_learned("ひより、カンタ", &learned);
        assert_eq!(all, "ひより、カンタ、モカ、静岡", "base を先に・重なり（ひより）と区切りを含む語と長すぎる語は足さない");
        assert_eq!(added, ["モカ", "静岡"]);
        assert_eq!(with_learned("", &learned[..1]).0, "モカ");
        let many: Vec<String> = (0..40).map(|i| format!("語{i}")).collect();
        assert_eq!(with_learned("", &many).1.len(), LEARNED_MAX);
    }

    #[test]
    fn builds_katakana_words_without_empties() {
        assert_eq!(build_hotwords(&["ひより", "カンタ"]), "ひより、カンタ");
        assert_eq!(build_hotwords(&["ひより", "", "  ", "ひより"]), "ひより");
        assert_eq!(build_hotwords(&["", ""]), "");
        assert_eq!(build_hotwords(&["Aoi", "かんた"]), "Aoi、カンタ");
    }

    #[test]
    fn detects_pure_echoes() {
        let hot = "ひより、カンタ";
        assert!(echoes_hotwords("ひより、カンタ", hot));
        assert!(echoes_hotwords("カンタ。カンタ。カンタ", hot));
        assert!(echoes_hotwords("ひより,カンタ", "ひより,カンタ"));
        // 同じ語を 2 回だけ・語彙が 1 語だけの 2 回は本当の発話かもしれない
        assert!(!echoes_hotwords("カンタ。カンタ。", hot));
        assert!(!echoes_hotwords("ひより、ひより", "ひより"));
        assert!(echoes_hotwords("ひより、ひより、ひより", "ひより"));
        // 名前を 1 つ呼んだだけは本当の発話
        assert!(!echoes_hotwords("ひより。", hot));
        assert!(!echoes_hotwords("ひより?", hot));
        assert!(echoes_hotwords("ひより カンタ", hot));
        assert!(!echoes_hotwords("ひより、おはよう", hot));
        assert!(!echoes_hotwords("おはよう", hot));
        assert!(!echoes_hotwords("、、", hot));
        assert!(!echoes_hotwords("ひより", ""));
    }
}
