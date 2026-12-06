//! 相手の言葉に寄せる注（#105 Stage 4。koewa-core だけ）。覚えた語彙（storage::vocabulary）を返答の依頼に添える。
//!
//! - 依頼の前（vocabulary_note）: 相手の発言に出てきたときだけ添える（毎回は入れない。注を短く保ち、話に関係するときだけ寄せる）
//!   - 聞き違い: 前に訂正された語が出たら「前は〜の聞き違いだった」
//!   - 呼び方: 相手が「おかん」と呼ぶものの話なら、同じ呼び方をする
//!   - 口癖: 相手が口癖を使ったら、キャラを崩さない範囲で合わせてよい
//! - 返答の後（slip_note）: AI が相手と違う呼び方をしたら、次の 1 回だけ直す注（persona_guard の注意と同じ仕組み）

use crate::storage::vocabulary::{UserTerm, Vocabulary, other_term_used, term_mentioned};

/// 1 回の注に入れる数（呼び方・口癖・聞き違い、それぞれ）
const NOTE_ITEMS_MAX: usize = 3;
/// 注の終わり（説明を返答に写させない）
const NOTE_TAIL: &str = "（このような説明や括弧書きを返答に書かないこと）";

fn quoted(words: &[&str]) -> String {
    words.iter().map(|w| format!("「{w}」")).collect()
}

/// 相手の発言に合わせて添える注（何も無ければ None）
pub fn vocabulary_note(v: &Vocabulary, user_text: &str) -> Option<String> {
    let mut lines: Vec<String> = Vec::new();
    for (wrong, right) in v.corrections.iter().filter(|(w, _)| user_text.contains(w.as_str())).take(NOTE_ITEMS_MAX) {
        lines.push(format!("相手の言葉の「{wrong}」は、前に「{right}」の聞き違いだった。話に合わなければ「{right}」のことと受け取る。"));
    }
    for t in v.terms.iter().filter(|t| term_mentioned(user_text, t)).take(NOTE_ITEMS_MAX) {
        let others: Vec<&str> = t.others.iter().map(String::as_str).collect();
        lines.push(format!("{}は、相手の呼び方に合わせて「{}」と言う。", quoted(&others), t.said));
    }
    let used: Vec<&str> = v.phrases.iter().map(String::as_str).filter(|p| user_text.contains(p)).take(NOTE_ITEMS_MAX).collect();
    if !used.is_empty() {
        lines.push(format!(
            "相手は{}のような言い方をよくする。キャラの話し方を崩さない範囲で、ときどき同じ言い方を使ってよい（真似しすぎない）。",
            quoted(&used)
        ));
    }
    (!lines.is_empty()).then(|| format!("{}{NOTE_TAIL}", lines.concat()))
}

/// 返答が、相手と違う呼び方をしていたら、次の 1 回だけ添える注（無ければ None）
pub fn slip_note(terms: &[UserTerm], reply: &str) -> Option<String> {
    let slips: Vec<(&str, &str)> = terms.iter().filter_map(|t| other_term_used(reply, t).map(|o| (o, t.said.as_str()))).take(NOTE_ITEMS_MAX).collect();
    if slips.is_empty() {
        return None;
    }
    let fixes: String = slips.iter().map(|(o, s)| format!("「{o}」ではなく「{s}」と言う。")).collect();
    Some(format!("前の返答で相手と違う呼び方をした。相手の呼び方に合わせて、{fixes}{NOTE_TAIL}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Vocabulary {
        Vocabulary {
            terms: vec![UserTerm { name: "お母さん".into(), said: "おかん".into(), others: vec!["お母さん".into()] }],
            phrases: vec!["めっちゃ".into(), "やん".into()],
            corrections: vec![("愛知".into(), "あいづち".into())],
        }
    }

    #[test]
    fn notes_only_what_the_user_just_said() {
        let v = vocab();
        assert_eq!(vocabulary_note(&v, "今日は晴れてる"), None);
        let n = vocabulary_note(&v, "おかんがめっちゃ怒ってた").unwrap_or_default();
        assert!(n.contains("「お母さん」は、相手の呼び方に合わせて「おかん」と言う"), "{n}");
        assert!(n.contains("「めっちゃ」のような言い方") && !n.contains("やん"), "{n}");
        assert!(!n.contains("聞き違い"));
        let n = vocabulary_note(&v, "愛知を打つのが苦手").unwrap_or_default();
        assert!(n.contains("前に「あいづち」の聞き違いだった"), "{n}");
        assert!(vocabulary_note(&Vocabulary::default(), "おかん").is_none());
    }

    #[test]
    fn a_reply_with_another_name_gets_a_note() {
        let v = vocab();
        let n = slip_note(&v.terms, "お母さん、元気そうでよかったね").unwrap_or_default();
        assert!(n.contains("「お母さん」ではなく「おかん」と言う"), "{n}");
        assert_eq!(slip_note(&v.terms, "おかん、元気そうでよかったね"), None);
    }
}
