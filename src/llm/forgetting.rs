//! 記憶の強さと薄れ方（忘却曲線）。psyche の思い出と、会話から覚えたこと（facts）で同じ式を使う。#105 Stage 3
//!
//! - 思い出しやすさ R = exp(−経過日数 ÷ 安定度)。経過は、覚えた時か最後に思い出した時から
//! - 安定度（日）は覚えた直後 20 日、感情が強いほど長い（強さ 1 で +300 日）。koewa-suite の psyche と同じ値
//! - 思い出すと安定度が伸びる。日を空けて思い出すほど大きく伸び、同じ日のうちならほとんど変わらない（間隔効果）
//! - 消さない。薄れたものは、強い手がかりが来たときだけ「うろ覚え」として出る（Stage 3）

use regex::Regex;
use std::sync::LazyLock;

use super::memory::{Turn, content_words};
use super::timeline::{lived_date, local_time};

/// 覚えた直後の安定度（日）と、感情の強さ 1 のときに足す日数
const STABILITY_BASE_DAYS: f64 = 20.0;
const STABILITY_EMOTION_DAYS: f64 = 300.0;
/// 日を空けて思い出したとき・同じ日のうちに思い出したときの、安定度の伸び
const SPACED_GAIN: f64 = 1.8;
const MASSED_GAIN: f64 = 1.05;
/// これより間を空けずに思い出しても、強めない（同じ日に何度も注に入るため）
const SPACING_SEC: f64 = 86400.0;
pub const SEC_PER_DAY: f64 = 86400.0;
/// これ以上なら、はっきり覚えている（普段の注の候補）。下回ると「うろ覚え」（psyche の MEMORY_CLEAR と同じ）
pub const VIVID_MIN: f64 = 0.3;

/// 感情の強い言葉（出来事が心に残る）と、ふつうの気持ちの言葉。強さ 0〜1
const STRONG_FEELING: (&str, f64) = (
    r"泣いた|泣いちゃ|号泣|大泣き|ショック|死ぬかと|怖かった|感動|嬉しすぎ|最高だった|絶望|悔し|腹が立|腹立|ムカつい|信じられない|亡くな|別れ|合格|落ちた|結婚|出産|入院|手術|事故|振られ|大喧嘩|喧嘩",
    0.7,
);
const MILD_FEELING: (&str, f64) = (
    r"嬉しい|うれしい|嬉しかった|楽しかった|楽しみ|ワクワク|わくわく|悲しい|かなしい|寂しい|さみしい|不安|心配|怖い|こわい|びっくり|驚いた|疲れた|しんどい|つらい|辛かった|緊張|イライラ|恥ずかし|好き|嫌い|大好き",
    0.4,
);
/// 「！」があれば少し強める（上限 1）
const EXCLAIM_BONUS: f64 = 0.1;

static FEELING_RES: LazyLock<[(Regex, f64); 2]> =
    LazyLock::new(|| [STRONG_FEELING, MILD_FEELING].map(|(p, w)| (Regex::new(p).expect("regex"), w)));

/// 覚えた直後の安定度（日）。感情が強いほど長く残る
pub fn initial_stability(intensity: f64) -> f64 {
    STABILITY_BASE_DAYS + STABILITY_EMOTION_DAYS * intensity.clamp(0.0, 1.0).powi(2)
}

/// 保存した安定度（0 は「まだ思い出していない」の印。そのときは覚えた直後の値）
pub fn stability_or_initial(stability: f64, intensity: f64) -> f64 {
    if stability > 0.0 { stability } else { initial_stability(intensity) }
}

/// 思い出しやすさ（0〜1）。since は覚えた時か最後に思い出した時の遅い方
pub fn retrievability(since: f64, stability: f64, now: f64) -> f64 {
    let days = (now - since).max(0.0) / SEC_PER_DAY;
    (-days / stability.max(1.0)).exp()
}

/// 思い出したあとの安定度。最後に思い出してから SPACING_SEC 経っていなければ None（強めない）
pub fn rehearsed(stability: f64, learned_at: f64, last_recalled: f64, now: f64) -> Option<f64> {
    if last_recalled > 0.0 && now - last_recalled < SPACING_SEC {
        return None;
    }
    let since = learned_at.max(last_recalled);
    let gain = if now - since >= SPACING_SEC { SPACED_GAIN } else { MASSED_GAIN };
    Some((stability * gain * 10.0).round() / 10.0)
}

/// 発言の気持ちの強さ（0〜1。言葉の規則だけ）
pub fn feeling_intensity(text: &str) -> f64 {
    let base = FEELING_RES.iter().filter(|(re, _)| re.is_match(text)).map(|(_, w)| *w).fold(0.0, f64::max);
    let raised = if base > 0.0 && (text.contains('！') || text.contains('!')) { base + EXCLAIM_BONUS } else { base };
    (raised.min(1.0) * 100.0).round() / 100.0
}

/// その話をした発言とみなす、重なる話題の言葉の数（話題の言葉が 1 つしか無い文は 1 つ）
const SAME_TOPIC_WORDS: usize = 2;
/// 誰の話かを言うだけの言葉（どの文にも重なる）
const WHO_WORDS: [&str; 2] = ["ユーザー", "話し相手"];

/// 覚えたことの気持ちの強さ: その話をした相手の発言（話題の言葉が重なるもの）のうち、いちばん強いもの
pub fn fact_intensity(fact: &str, turns: &[Turn]) -> f64 {
    let words: Vec<String> = content_words(fact).into_iter().filter(|w| !WHO_WORDS.contains(&w.as_str())).collect();
    let need = SAME_TOPIC_WORDS.min(words.len()).max(1);
    turns
        .iter()
        .filter(|t| words.iter().filter(|w| t.user.contains(w.as_str())).count() >= need)
        .map(|t| feeling_intensity(&t.user))
        .fold(0.0, f64::max)
}

/// あらすじの章の名前（会話のあった月。「2026-12」。夜中は前の日に数える）
pub fn period_of(at: f64) -> String {
    local_time(at).map(|t| lived_date(t).format("%Y-%m").to_string()).unwrap_or_default()
}

/// 章の名前を、注に入れる言い方に（「2026-12」→「2026年12月」）
pub fn period_label(period: &str) -> String {
    match period.split_once('-') {
        Some((y, m)) => format!("{y}年{}月", m.trim_start_matches('0')),
        None => period.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: f64 = 1_800_000_000.0;

    #[test]
    fn strong_feelings_last_longer_and_spaced_recall_strengthens() {
        let calm = initial_stability(0.0);
        let moved = initial_stability(0.7);
        assert!(retrievability(T0, calm, T0 + 30.0 * SEC_PER_DAY) < VIVID_MIN);
        assert!(retrievability(T0, moved, T0 + 30.0 * SEC_PER_DAY) > VIVID_MIN);
        assert_eq!(rehearsed(calm, T0, 0.0, T0 + 2.0 * SEC_PER_DAY), Some(36.0));
        assert_eq!(rehearsed(calm, T0, T0 + 3600.0, T0 + 7200.0), None, "同じ日のうちは強めない");
        assert_eq!(rehearsed(calm, T0, 0.0, T0 + 60.0), Some(21.0));
    }

    #[test]
    fn feelings_come_from_the_users_words() {
        assert_eq!(feeling_intensity("今日は普通に仕事だった"), 0.0);
        assert_eq!(feeling_intensity("試験に合格した！"), 0.8);
        assert_eq!(feeling_intensity("ちょっと不安"), 0.4);
        let turns = [
            Turn { user: "母が入院したんだ".into(), reply: "心配だね".into(), at: T0 },
            Turn { user: "昼はラーメンだった".into(), reply: "いいね".into(), at: T0 },
        ];
        assert_eq!(fact_intensity("ユーザーの母が入院した", &turns), 0.7);
        assert_eq!(fact_intensity("ユーザーは昼にラーメンを食べた", &turns), 0.0);
        let mixed = [Turn { user: "母が入院して、昼はラーメンだった".into(), reply: "".into(), at: T0 }, turns[1].clone()];
        assert_eq!(fact_intensity("ユーザーの母が入院した", &mixed), 0.7);
        assert_eq!(fact_intensity("ユーザーの父はラーメン屋で働いている", &turns), 0.0, "1 語だけの重なりでは採らない");
    }

    #[test]
    fn periods_are_months() {
        assert_eq!(period_label("2026-03"), "2026年3月");
        assert_eq!(period_of(T0).len(), 7);
    }
}
