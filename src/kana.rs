//! ひらがな・カタカナの変換（名前の表記ゆれをそろえる）。
//! Whisper は名前を「ひより」でなく「ヒヨリ」と書くことがある。人格の名前は片方の書き方で持つので、比べるときは両方を見る。

/// ひらがな（ぁ〜ゖ）とカタカナ（ァ〜ヶ）の文字コードの差
const KANA_OFFSET: u32 = 0x60;

fn shift(s: &str, from: std::ops::RangeInclusive<char>, up: bool) -> String {
    s.chars()
        .map(|c| {
            if !from.contains(&c) {
                return c;
            }
            let code = if up { c as u32 + KANA_OFFSET } else { c as u32 - KANA_OFFSET };
            char::from_u32(code).unwrap_or(c)
        })
        .collect()
}

/// ひらがなをカタカナにする（それ以外はそのまま。「ー」も変えない）
pub fn to_katakana(s: &str) -> String {
    shift(s, 'ぁ'..='ゖ', true)
}

/// カタカナをひらがなにする（それ以外はそのまま）
pub fn to_hiragana(s: &str) -> String {
    shift(s, 'ァ'..='ヶ', false)
}

/// 名前の書き方の候補（そのまま・カタカナ・ひらがな。重複なし。空の名前なら空）
pub fn name_forms(name: &str) -> Vec<String> {
    let name = name.trim();
    if name.is_empty() {
        return Vec::new();
    }
    let mut forms = vec![name.to_string()];
    for f in [to_katakana(name), to_hiragana(name)] {
        if !forms.contains(&f) {
            forms.push(f);
        }
    }
    forms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_between_kana() {
        assert_eq!(to_katakana("ひより"), "ヒヨリ");
        assert_eq!(to_hiragana("ヒヨリ"), "ひより");
        assert_eq!(to_katakana("ひよりちゃん ABC 京都ー"), "ヒヨリチャン ABC 京都ー");
        assert_eq!(to_katakana("ぁゖ"), "ァヶ");
    }

    #[test]
    fn lists_distinct_forms() {
        assert_eq!(name_forms("ひより"), ["ひより", "ヒヨリ"]);
        assert_eq!(name_forms("カンタ"), ["カンタ", "かんた"]);
        assert_eq!(name_forms("京都"), ["京都"]);
        assert!(name_forms("  ").is_empty());
    }
}
