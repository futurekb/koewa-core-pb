//! 聞き取りがあいまいな語を拾う（koewa-core だけ）。
//! Whisper が低い確率で選んだトークンを文字に戻し、前後の漢字・カタカナ・英数字までを 1 語として返す。
//! 返答の依頼に「聞き違いかもしれない」と添え、話の流れに合わなければ聞き返してもらう
//! （EarFun の会話 2026-11-29 で、あいづち → 合図地・愛知、そうそう → 凄く凄く と聞き違えた）。

use anyhow::Result;

/// これより低い確率で選んだトークンを、あいまいの候補とする（ログに出す。聞き返すかは talk の ASK_BACK_MAX_PROB で決める）
pub const UNCERTAIN_TOKEN_PROB: f64 = 0.3;
/// 1 回の発話で拾う語の上限
const MAX_WORDS: usize = 3;
/// これより短い語は拾わない
const MIN_WORD_CHARS: usize = 2;
/// 文字に戻しきれていない（UTF-8 の途中で切れた）印
const REPLACEMENT: char = '\u{FFFD}';

/// あいまいな語と、その中で一番低いトークンの確率
#[derive(Debug, Clone, PartialEq)]
pub struct Uncertain {
    pub word: String,
    pub prob: f64,
}

/// 語の一部とみなして広げる文字（漢字・カタカナ・英数字）。ひらがなは助詞のことが多いので広げない
fn word_like(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々' | '\u{30A0}'..='\u{30FF}')
        || c.is_ascii_alphanumeric()
        || matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
}

/// 文字ごとの確率（その文字を出したトークンのうち一番低いもの）。
/// tokens は文字のトークンだけ（時刻や特殊トークンを除いたもの）、logprobs はそれぞれの対数確率
pub fn char_probs(tokens: &[u32], logprobs: &[f32], decode: impl Fn(&[u32]) -> Result<String>) -> Result<Vec<(char, f64)>> {
    let mut out: Vec<(char, f64)> = Vec::new();
    let mut pending = f64::INFINITY;
    for i in 0..tokens.len().min(logprobs.len()) {
        pending = pending.min((logprobs[i] as f64).exp());
        let text = decode(&tokens[..=i])?;
        // 途中で切れた文字は、続きのトークンが来るまで待つ
        let stable: Vec<char> = text.trim_end_matches(REPLACEMENT).chars().collect();
        if stable.len() > out.len() {
            out.extend(stable[out.len()..].iter().map(|&c| (c, pending)));
            pending = f64::INFINITY;
        }
    }
    Ok(out)
}

/// 確率の低い文字のかたまりを、前後の語の文字まで広げて語にする
pub fn uncertain_words(chars: &[(char, f64)], threshold: f64) -> Vec<Uncertain> {
    let mut words: Vec<Uncertain> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].1 >= threshold || !chars[i].0.is_alphanumeric() {
            i += 1;
            continue;
        }
        let (mut start, mut end) = (i, i + 1);
        while end < chars.len() && chars[end].0.is_alphanumeric() && (chars[end].1 < threshold || word_like(chars[end].0)) {
            end += 1;
        }
        if word_like(chars[start].0) {
            while start > 0 && word_like(chars[start - 1].0) {
                start -= 1;
            }
        }
        let word: String = chars[start..end].iter().map(|&(c, _)| c).collect();
        let prob = chars[start..end].iter().map(|&(_, p)| p).fold(f64::INFINITY, f64::min);
        // ひらがなだけの語（「んー」「まあ」「はい」）は聞き返しても意味が無い。会話の録音で拾った語の半分がこれだった
        let content = word.chars().any(|c| word_like(c) && c != 'ー');
        if content && word.chars().count() >= MIN_WORD_CHARS && !words.iter().any(|w| w.word == word) {
            words.push(Uncertain { word, prob });
        }
        i = end;
    }
    words.sort_by(|a, b| a.prob.total_cmp(&b.prob));
    words.truncate(MAX_WORDS);
    words
}

/// 聞き返しのあとの否定（発言の書き出し）。「いや、」は「いや、先月」のような答えにも使うので数えない
static DENIAL_RE: std::sync::LazyLock<regex::Regex> =
    std::sync::LazyLock::new(|| regex::Regex::new(r"^\s*(?:違う|ちがう|違います|ちゃう|ううん|いいえ|そうじゃなく|じゃなくて)").expect("regex"));
/// 聞き返しの形: 語のすぐ後ろが「って」「だっけ」「？」で、その先 ASK_BACK_SPAN 文字以内に「？」（「愛知って言った？」）
const ASK_BACK_HEADS: [&str; 4] = ["って", "だっけ", "？", "?"];
const ASK_BACK_SPAN: usize = 12;
/// 正しい語として拾う長さの上限
const CORRECT_MAX_CHARS: usize = 12;

/// 言い直しの後ろに付く言葉（「あいづちって言ったの」の「って言ったの」）
const CORRECT_TAILS: [&str; 6] = ["って言", "と言", "っていう", "のこと", "って意味", "です"];
const CORRECT_ENDINGS: [&str; 5] = ["って", "だよ", "だね", "だ", "よ"];

/// 言い直しの語だけを残す（後ろに付いた「って言った」などを落とす）
fn trim_correct(y: &str) -> String {
    let mut y = y;
    if let Some(i) = CORRECT_TAILS.iter().filter_map(|t| y.find(t)).min() {
        y = &y[..i];
    }
    for e in CORRECT_ENDINGS {
        if let Some(s) = y.strip_suffix(e) {
            y = s;
            break;
        }
    }
    y.to_string()
}

/// 聞き違いの訂正: 前の発言であいまいだった語 X を、AI が「X って言った？」の形で聞き返し、相手が否定したら X を返す。
/// 「X じゃなくて Y」なら Y も返す。相手が X をそのまま言い直した（「愛知であってるよ」）・聞き返していない・否定していないときは None
pub fn correction(prev_unsure: &[String], prev_reply: &str, user: &str) -> Option<(String, String)> {
    for x in prev_unsure.iter().filter(|x| !x.is_empty()) {
        let asked = prev_reply.match_indices(x.as_str()).any(|(i, _)| {
            let after = &prev_reply[i + x.len()..];
            ASK_BACK_HEADS.iter().any(|h| after.starts_with(h)) && after.chars().take(ASK_BACK_SPAN).any(|c| c == '？' || c == '?')
        });
        if !asked {
            continue;
        }
        let named = format!("{x}じゃな");
        let corrected = user.contains(&named) || (DENIAL_RE.is_match(user) && !user.contains(x.as_str()));
        if !corrected {
            continue;
        }
        let correct = user
            .split_once("じゃなくて")
            .map(|(_, rest)| {
                rest.trim_start_matches(|c: char| c.is_whitespace() || "、,。".contains(c))
                    .chars()
                    .take_while(|c| !c.is_whitespace() && !"、。！？!?".contains(*c))
                    .take(CORRECT_MAX_CHARS)
                    .collect::<String>()
            })
            .map(|y| trim_correct(&y))
            .unwrap_or_default();
        return Some((x.clone(), correct));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ID ごとの文字列。0xFFFF0000 より上は「次のトークンとつながって 1 文字になる」半端なトークン
    fn fake_decode(pieces: &[&str]) -> impl Fn(&[u32]) -> Result<String> {
        let pieces: Vec<String> = pieces.iter().map(|s| s.to_string()).collect();
        move |ids: &[u32]| {
            let mut s = String::new();
            for (k, &id) in ids.iter().enumerate() {
                let p = &pieces[id as usize];
                // 「|」で始まる piece は前半: 次が無ければ置換文字、次があれば何も出さない（次の piece が文字を持つ）
                if let Some(rest) = p.strip_prefix('|') {
                    if k + 1 == ids.len() {
                        s.push(REPLACEMENT);
                    }
                    let _ = rest;
                } else {
                    s.push_str(p);
                }
            }
            Ok(s)
        }
    }

    fn lp(p: f64) -> f32 {
        p.ln() as f32
    }

    #[test]
    fn split_characters_take_the_lowest_of_their_tokens() {
        // 「合」は 2 トークン（前半 0.9・後半 0.2）
        let dec = fake_decode(&["|", "合", "図", "地", "の", "話"]);
        let chars = char_probs(&[0, 1, 2, 3, 4, 5], &[lp(0.9), lp(0.2), lp(0.25), lp(0.8), lp(0.95), lp(0.9)], dec).unwrap();
        let probs: Vec<(char, f64)> = chars.iter().map(|&(c, p)| (c, (p * 100.0).round() / 100.0)).collect();
        assert_eq!(probs, vec![('合', 0.2), ('図', 0.25), ('地', 0.8), ('の', 0.95), ('話', 0.9)]);
    }

    #[test]
    fn low_characters_grow_into_words() {
        let c = |s: &str, p: &[f64]| -> Vec<(char, f64)> { s.chars().zip(p.iter().copied()).collect() };
        // 「図」だけが低くても、前後の漢字までを 1 語にする。ひらがなの「の」で止まる
        let w = uncertain_words(&c("合図地の話", &[0.9, 0.2, 0.9, 0.9, 0.9]), UNCERTAIN_TOKEN_PROB);
        assert_eq!(w, vec![Uncertain { word: "合図地".into(), prob: 0.2 }]);
        // ひらがなだけの語・間投詞は拾わない
        assert!(uncertain_words(&c("あいづきがさ", &[0.9, 0.1, 0.2, 0.25, 0.9, 0.9]), UNCERTAIN_TOKEN_PROB).is_empty());
        assert!(uncertain_words(&c("んー、まあね", &[0.1, 0.1, 0.9, 0.1, 0.1, 0.9]), UNCERTAIN_TOKEN_PROB).is_empty());
        // カタカナはひらがなの所で止まる
        let w = uncertain_words(&c("イマナンジだっけ", &[0.9, 0.06, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]), UNCERTAIN_TOKEN_PROB);
        assert_eq!(w, vec![Uncertain { word: "イマナンジ".into(), prob: 0.06 }]);
        // 1 文字・記号は拾わない
        assert!(uncertain_words(&c("うん、そう", &[0.9, 0.1, 0.1, 0.9, 0.9]), UNCERTAIN_TOKEN_PROB).is_empty());
        assert!(uncertain_words(&c("いいね", &[0.9, 0.9, 0.9]), UNCERTAIN_TOKEN_PROB).is_empty());
    }

    #[test]
    fn at_most_a_few_lowest_words() {
        let chars: Vec<(char, f64)> =
            "東京と大阪と愛知と福岡".chars().zip([0.1, 0.1, 0.9, 0.2, 0.2, 0.9, 0.05, 0.05, 0.9, 0.25, 0.25]).collect();
        let w: Vec<String> = uncertain_words(&chars, UNCERTAIN_TOKEN_PROB).into_iter().map(|u| u.word).collect();
        assert_eq!(w, vec!["愛知", "東京", "大阪"]);
    }

    #[test]
    fn corrections_need_an_ask_back_and_a_denial() {
        let unsure = vec!["愛知".to_string()];
        assert_eq!(correction(&unsure, "愛知って言った？", "違う、あいづち"), Some(("愛知".into(), String::new())));
        assert_eq!(correction(&unsure, "愛知って言った？", "愛知じゃなくてあいづちだよ"), Some(("愛知".into(), "あいづち".into())));
        assert_eq!(correction(&unsure, "愛知って言った？", "愛知じゃなくて、あいづちって言ったの"), Some(("愛知".into(), "あいづち".into())));
        assert_eq!(correction(&unsure, "愛知って言った？", "違う違う、愛知じゃなくてあいづちのことね"), Some(("愛知".into(), "あいづち".into())));
        assert_eq!(correction(&unsure, "愛知、いいところだよね。", "違うよ、名古屋"), None, "聞き返していない");
        assert_eq!(correction(&unsure, "愛知って言った？", "そう、愛知"), None, "否定していない");
        assert_eq!(correction(&[], "愛知って言った？", "違う"), None, "あいまいでなかった");
        assert_eq!(correction(&unsure, "愛知って言った？", "いや、愛知であってるよ"), None, "言い直して認めた");
        assert_eq!(correction(&unsure, "愛知に行ったんだね。いつ？", "違う日だったかな"), None, "別の質問は聞き返しではない");
        assert_eq!(correction(&unsure, "愛知って言った？", "いや、先月"), None, "「いや、」だけでは否定とみなさない");
    }
}
