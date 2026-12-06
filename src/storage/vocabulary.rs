//! 語彙の成長（DB の版 8。#105 Stage 4）: 覚えた言葉を、聞き取りと話し方に回す。
//!
//! - 聞き取り（learned_hotwords）: 文字起こしの語彙（hotwords）に足す語。
//!   1. 聞き違いを訂正して相手が言い直した語（「愛知って言った？」→「違う、あいづち」の「あいづち」）。言い直しがはっきり聞こえたものだけが残っている（talk の check_correction）
//!   2. 固有名詞の概念（concepts.proper が正。LLM の見立てを票で数える）を、出てきた往復の多い順に。
//!      渡すのは、はっきり聞き取れた発言に違う日に 2 回以上出てきた言い方だけ（Store::confirmed_word。聞き違いが聞き違いを呼ぶ循環を作らない）
//! - 話し方（vocabulary）:
//!   - 呼び方: 同じ概念に言い方が 2 つ以上あり、相手がそのうち 1 つを一番多く使うもの（「おかん」）。AI も同じ呼び方に寄せる。
//!     へりくだった家族の言い方（「母」「父」）は寄せない（AI が相手の母を「母」と呼ぶと変）
//!   - 口癖: 索引係が拾った言い回し（user_phrases）のうち、はっきり聞き取れた発言に違う日に 2 回以上出てきたもの
//!   - 聞き違い: いま聞き違いとして扱う語と、相手が言い直した語（連想ではその語の別名として扱う。recall）
//!
//! 概念の強さ（concepts.strength）はまだ変わらないので、「強さ」の代わりに出てきた往復の数で並べる。

use anyhow::Result;
use rusqlite::params;

use super::Store;
use super::hearing::{MIN_UNSURE_CHARS, overlaps};
use crate::llm::concepts::{COMMON_PHRASES, normalize};
use crate::llm::memory::looks_secret;

/// 版 7 → 8
pub(crate) const SCHEMA_V8: &str = "
ALTER TABLE concepts ADD COLUMN proper INTEGER NOT NULL DEFAULT 0;
CREATE TABLE user_phrases (
    voice TEXT NOT NULL,
    phrase TEXT NOT NULL,
    seen INTEGER NOT NULL DEFAULT 1,
    first_at REAL NOT NULL,
    last_at REAL NOT NULL,
    PRIMARY KEY (voice, phrase)
);
";

/// 固有名詞の票の幅（LLM の見立てが揺れても、どちらかに張り付かず戻れるように）
pub const PROPER_VOTES_MAX: i64 = 3;
/// 訂正で言い直した語を語彙に入れるのに要る、訂正のあとではっきり聞こえた日の数
const TAUGHT_CONFIRM_DAYS: i64 = 1;
/// 呼び方として認める、相手がその言い方を使った往復の数
const TERM_MIN_USES: usize = 2;
/// 覚えておく呼び方・口癖の数
const TERMS_MAX: usize = 30;
const PHRASES_MAX: usize = 8;
/// 口癖の候補として見る数（はっきり聞こえた日を数える前）
const PHRASE_CANDIDATES: usize = 40;
/// 語彙の候補として見る固有名詞の数（上限の何倍まで見るか）
const CANDIDATE_FACTOR: usize = 4;
/// 寄せない呼び方（へりくだった家族の言い方。相手が自分の母を「母」と言っても、AI は「お母さん」と言う）
const HUMBLE_TERMS: [&str; 16] = ["母", "父", "兄", "姉", "妹", "弟", "祖母", "祖父", "妻", "夫", "息子", "娘", "主人", "家内", "愚息", "嫁"];

/// 相手の呼び方（name の概念を、相手は said と呼ぶ。others は同じものの別の言い方）
#[derive(Debug, Clone, PartialEq)]
pub struct UserTerm {
    pub name: String,
    pub said: String,
    pub others: Vec<String>,
}

/// 話し方に回す語彙
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Vocabulary {
    pub terms: Vec<UserTerm>,
    pub phrases: Vec<String>,
    /// (聞き違いとして扱う語, 相手が言い直した語)。言い直しが分からないものは入れない
    pub corrections: Vec<(String, String)>,
}

/// 語彙に入れてよい語か（短すぎない・秘密らしくない・いま聞き違いとして扱う語に重ならない）
fn usable_word(word: &str, misheard: &[String]) -> bool {
    word.chars().count() >= MIN_UNSURE_CHARS && !looks_secret(word) && !misheard.iter().any(|m| overlaps(word, m))
}

impl Store {
    /// 文字起こしの語彙に足す語（訂正で教わった語・固有名詞の概念の順に、max_words まで）
    pub fn learned_hotwords(&self, voice: &str, max_words: usize) -> Result<Vec<String>> {
        let misheard = self.misheard_words(voice)?;
        let mut out: Vec<String> = Vec::new();
        let push = |w: String, out: &mut Vec<String>| {
            if out.len() < max_words && !out.iter().any(|o| normalize(o) == normalize(&w)) {
                out.push(w);
            }
        };
        let taught: Vec<(String, f64)> = {
            let mut st = self.conn.prepare("SELECT correct, at FROM misheard WHERE voice = ?1 AND correct <> '' ORDER BY at DESC")?;
            st.query_map([voice], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?
        };
        // 言い直しは、訂正のあとで 1 回でもはっきり聞こえてから（「あいづちって言ったの」のような切り出しの誤りを語彙に入れない）
        for (w, at) in taught {
            if usable_word(&w, &misheard) && self.confident_days(voice, &w, at)? >= TAUGHT_CONFIRM_DAYS {
                push(w, &mut out);
            }
        }
        for surfaces in self.proper_concepts(voice, max_words * CANDIDATE_FACTOR)? {
            if out.len() >= max_words {
                break;
            }
            for s in surfaces {
                if usable_word(&s, &misheard) && self.confirmed_word(voice, &s)? {
                    push(s, &mut out);
                    break;
                }
            }
        }
        Ok(out)
    }

    /// 固有名詞の概念の言い方（名前を先に）。出てきた往復の多い順に limit 個
    fn proper_concepts(&self, voice: &str, limit: usize) -> Result<Vec<Vec<String>>> {
        let mut st = self.conn.prepare(
            "SELECT c.id, c.name FROM concepts c
             WHERE c.voice = ?1 AND c.merged_into IS NULL AND c.proper > 0
             ORDER BY (SELECT COUNT(DISTINCT m.source_id) FROM concept_mentions m
                       WHERE m.concept_id = c.id OR m.concept_id IN (SELECT k.id FROM concepts k WHERE k.merged_into = c.id)) DESC, c.id DESC
             LIMIT ?2",
        )?;
        let roots: Vec<(i64, String)> = st.query_map(params![voice, limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut out = Vec::new();
        for (id, name) in roots {
            let mut surfaces = vec![name];
            for s in self.surfaces_of(id)? {
                if !surfaces.contains(&s) {
                    surfaces.push(s);
                }
            }
            out.push(surfaces);
        }
        Ok(out)
    }

    /// 概念（と、そこへまとめた概念）の言い方
    fn surfaces_of(&self, id: i64) -> Result<Vec<String>> {
        let mut st = self.conn.prepare(
            "SELECT surface FROM concept_aliases WHERE concept_id = ?1 OR concept_id IN (SELECT id FROM concepts WHERE merged_into = ?1) ORDER BY rowid",
        )?;
        let rows = st.query_map([id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// 話し方に回す語彙（呼び方・口癖・聞き違い）
    pub fn vocabulary(&self, voice: &str) -> Result<Vocabulary> {
        let pairs = self.misheard_pairs(voice)?;
        let misheard: Vec<String> = pairs.iter().map(|(w, _)| w.clone()).collect();
        // 注に出すので、秘密らしいものは入れない
        let corrections = pairs.into_iter().filter(|(w, c)| !looks_secret(w) && usable_word(c, &misheard)).collect();
        let phrases = {
            let mut st = self.conn.prepare("SELECT phrase FROM user_phrases WHERE voice = ?1 ORDER BY seen DESC, last_at DESC LIMIT ?2")?;
            let candidates: Vec<String> = st.query_map(params![voice, PHRASE_CANDIDATES as i64], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
            let mut out = Vec::new();
            for p in candidates {
                if out.len() < PHRASES_MAX && !COMMON_PHRASES.contains(&p.as_str()) && usable_word(&p, &misheard) && self.confirmed_word(voice, &p)? {
                    out.push(p);
                }
            }
            out
        };
        Ok(Vocabulary { terms: self.user_terms(voice, &misheard)?, phrases, corrections })
    }

    /// 相手の呼び方: 人とペットの概念のうち、言い方が 2 つ以上あって、相手がほかより多く（TERM_MIN_USES 往復以上）使う言い方。
    /// ほかの種類は見ない（小さなモデルの別名には「感情」に「好き・感動」のような関係する言葉も入り、寄せると話がずれる。2026-12-05 実データで確認）
    fn user_terms(&self, voice: &str, misheard: &[String]) -> Result<Vec<UserTerm>> {
        // 見る概念は出てきた往復の多い方から（会話のスレッドで読むので、数を絞る）
        let mut st = self.conn.prepare(
            "SELECT c.id, c.name FROM concepts c WHERE c.voice = ?1 AND c.merged_into IS NULL AND c.kind IN ('person', 'pet')
             AND (SELECT COUNT(*) FROM concept_aliases a WHERE a.concept_id = c.id OR a.concept_id IN (SELECT k.id FROM concepts k WHERE k.merged_into = c.id)) >= 2
             ORDER BY (SELECT COUNT(DISTINCT m.source_id) FROM concept_mentions m
                       WHERE m.concept_id = c.id OR m.concept_id IN (SELECT k.id FROM concepts k WHERE k.merged_into = c.id)) DESC, c.id DESC
             LIMIT ?2",
        )?;
        let roots: Vec<(i64, String)> =
            st.query_map(params![voice, (TERMS_MAX * CANDIDATE_FACTOR) as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut said_in = self.conn.prepare(
            "SELECT DISTINCT x.user_text FROM concept_mentions m JOIN exchanges x ON x.id = m.source_id
             WHERE m.source_kind = 'exchange' AND (m.concept_id = ?1 OR m.concept_id IN (SELECT id FROM concepts WHERE merged_into = ?1))",
        )?;
        let mut out = Vec::new();
        for (id, name) in roots {
            if out.len() >= TERMS_MAX {
                break;
            }
            let mut surfaces = vec![name.clone()];
            for s in self.surfaces_of(id)? {
                if !surfaces.iter().any(|x| normalize(x) == normalize(&s)) {
                    surfaces.push(s);
                }
            }
            if surfaces.len() < 2 {
                continue;
            }
            let texts: Vec<String> = said_in.query_map([id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
            let uses = count_uses(&surfaces, &texts);
            let Some((best, &n)) = uses.iter().enumerate().max_by_key(|(i, n)| (**n, std::cmp::Reverse(*i))) else {
                continue;
            };
            let said = &surfaces[best];
            let clear_winner = n >= TERM_MIN_USES && uses.iter().enumerate().all(|(i, m)| i == best || *m < n);
            // 1 文字の言い方（「猫」）もよい。聞き違いとして扱う語に重なるものは寄せない
            if !clear_winner || HUMBLE_TERMS.contains(&said.as_str()) || looks_secret(said) || misheard.iter().any(|m| overlaps(said, m)) {
                continue;
            }
            let others = surfaces.iter().filter(|s| *s != said).cloned().collect();
            out.push(UserTerm { name, said: said.clone(), others });
        }
        Ok(out)
    }
}

/// 口癖を数える（索引係が拾ったもの。使うのは、はっきり聞こえた日を数えてから）
pub(crate) fn note_phrases(tx: &rusqlite::Transaction, voice: &str, phrases: &[String], at: f64) -> Result<()> {
    for p in phrases {
        tx.execute(
            "INSERT INTO user_phrases (voice, phrase, seen, first_at, last_at) VALUES (?1, ?2, 1, ?3, ?3)
             ON CONFLICT (voice, phrase) DO UPDATE SET seen = seen + 1, last_at = excluded.last_at",
            params![voice, p, at],
        )?;
    }
    Ok(())
}

/// 言い方ごとに、使われた文の数（長い言い方から数えて消す: 「お母さん」の中の「母」は数えない）
fn count_uses(surfaces: &[String], texts: &[String]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..surfaces.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(surfaces[i].chars().count()));
    let forms: Vec<String> = surfaces.iter().map(|s| normalize(s)).collect();
    let mut counts = vec![0; surfaces.len()];
    for t in texts {
        let mut rest = normalize(t);
        for &i in &order {
            if has_form(&rest, &forms[i]) {
                counts[i] += 1;
                rest = rest.replace(forms[i].as_str(), "\u{0}");
            }
        }
    }
    counts
}

/// 文の中で、同じ概念の別の言い方を使っているか（said の所は除いて見る）。使っていればその言い方
pub fn other_term_used<'a>(text: &str, term: &'a UserTerm) -> Option<&'a str> {
    let said = normalize(&term.said);
    let rest = normalize(text).replace(said.as_str(), "\u{0}");
    term.others
        .iter()
        .find(|o| {
            let n = normalize(o);
            has_form(&rest, &n)
        })
        .map(String::as_str)
}

/// 漢字（と「々」）か
fn ideograph(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

/// 表記をそろえた文 text が、言い方 form を含むか。1 文字の言い方（「母」「猫」）は、前後が漢字でない所だけ数える
/// （「祖母」「母親」「子猫」の中の字を、その言い方とみなさない）
fn has_form(text: &str, form: &str) -> bool {
    let mut f = form.chars();
    match (f.next(), f.next()) {
        (None, _) => false,
        (Some(c), None) => {
            let chars: Vec<char> = text.chars().collect();
            chars.iter().enumerate().any(|(i, &x)| {
                x == c && !(i > 0 && ideograph(chars[i - 1])) && !chars.get(i + 1).is_some_and(|&n| ideograph(n))
            })
        }
        _ => text.contains(form),
    }
}

/// 文が、この概念のどれかの言い方を含むか
pub fn term_mentioned(text: &str, term: &UserTerm) -> bool {
    let t = normalize(text);
    std::iter::once(&term.said).chain(&term.others).any(|f| has_form(&t, &normalize(f)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::concepts::{Extraction, NewConcept};

    const DAY: f64 = 86_400.0;
    const T0: f64 = 1_800_000_000.0;

    fn store() -> Result<(tempfile::TempDir, Store)> {
        let dir = tempfile::tempdir()?;
        let s = Store::open(&dir.path().join(super::super::DB_NAME))?;
        Ok((dir, s))
    }

    fn concept(name: &str, forms: &[&str], mentions: &[i64], proper: Option<bool>) -> NewConcept {
        NewConcept { name: name.into(), kind: "pet".into(), forms: forms.iter().map(|f| f.to_string()).collect(), mentions: mentions.to_vec(), proper }
    }

    fn save(s: &mut Store, concepts: Vec<NewConcept>, phrases: &[&str], ids: &[i64]) -> Result<()> {
        let x = Extraction { concepts, relations: vec![], phrases: phrases.iter().map(|p| p.to_string()).collect() };
        s.save_concepts("v", &x, ids)?;
        Ok(())
    }

    #[test]
    fn proper_nouns_heard_clearly_on_two_days_become_hotwords() -> Result<()> {
        let (_d, mut s) = store()?;
        let a = s.add_exchange("v", "モカがめっちゃ甘えてくる", "かわいい", T0)?;
        let b = s.add_exchange("v", "モカと散歩してラーメン食べた", "いいね", T0 + DAY)?;
        let c = s.add_exchange("v", "ラーメンがめっちゃうまい", "いいね", T0 + 2.0 * DAY)?;
        save(
            &mut s,
            vec![concept("モカ", &["モカ"], &[a, b], Some(true)), concept("ラーメン", &["ラーメン"], &[b, c], Some(false))],
            &["めっちゃ"],
            &[a, b, c],
        )?;
        assert_eq!(s.learned_hotwords("v", 8)?, ["モカ"], "普通の言葉（ラーメン）は入れない");
        // 見立てが揺れても票で決める（1 回 false が来ても、true の方が多ければ固有名詞のまま）
        save(&mut s, vec![concept("モカ", &["モカ"], &[a], Some(false)), concept("モカ", &["モカ"], &[b], Some(true))], &[], &[])?;
        assert_eq!(s.learned_hotwords("v", 8)?, ["モカ"]);
        assert_eq!(s.vocabulary("v")?.phrases, ["めっちゃ"], "違う日に 2 回はっきり聞いた口癖");
        Ok(())
    }

    #[test]
    fn unclear_or_misheard_words_do_not_become_hotwords() -> Result<()> {
        let (_d, mut s) = store()?;
        let a = s.add_exchange("v", "ひよりに会った", "へえ", T0)?;
        s.add_unsure(a, &[crate::stt::uncertain::Uncertain { word: "ひより".into(), prob: 0.05 }])?;
        let b = s.add_exchange("v", "ひよりとご飯", "いいね", T0 + DAY)?;
        save(&mut s, vec![concept("ひより", &["ひより"], &[a, b], Some(true))], &[], &[a, b])?;
        assert!(s.learned_hotwords("v", 8)?.is_empty(), "はっきり聞こえたのは 1 日だけ");
        s.add_exchange("v", "ひよりが来た", "そう", T0 + 2.0 * DAY)?;
        assert_eq!(s.learned_hotwords("v", 8)?, ["ひより"]);
        s.record_misheard("v", "ひより", "六本木", None, T0 + 3.0 * DAY)?;
        assert!(s.learned_hotwords("v", 8)?.is_empty(), "訂正された語は外す。言い直しは、あとではっきり聞くまで入れない");
        s.add_exchange("v", "六本木で飲んだ", "いいね", T0 + 3.5 * DAY)?;
        assert_eq!(s.learned_hotwords("v", 8)?, ["六本木"], "言い直した語を先に入れる");
        s.record_misheard("v", "愛知", "パスワード1234", None, T0 + 4.0 * DAY)?;
        assert!(!s.vocabulary("v")?.corrections.iter().any(|(w, _)| w == "愛知"), "秘密らしい言い直しは注に出さない");
        assert_eq!(s.vocabulary("v")?.corrections, [("ひより".to_string(), "六本木".to_string())]);
        assert_eq!(s.learned_hotwords("v", 0)?, Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn the_users_own_word_for_a_concept_is_learned() -> Result<()> {
        let (_d, mut s) = store()?;
        let a = s.add_exchange("v", "おかんが電話してきた", "お母さん元気？", T0)?;
        let b = s.add_exchange("v", "おかんの誕生日", "お母さんおめでとう", T0 + DAY)?;
        let c = s.add_exchange("v", "お母さんって呼ぶと照れる", "そうなんだ", T0 + DAY)?;
        let mom = NewConcept {
            name: "お母さん".into(),
            kind: "person".into(),
            forms: vec!["お母さん".into(), "おかん".into()],
            mentions: vec![a, b, c],
            proper: Some(false),
        };
        save(&mut s, vec![mom], &[], &[a, b, c])?;
        let v = s.vocabulary("v")?;
        assert_eq!(v.terms, [UserTerm { name: "お母さん".into(), said: "おかん".into(), others: vec!["お母さん".into()] }]);
        assert_eq!(other_term_used("お母さん元気？", &v.terms[0]), Some("お母さん"));
        assert_eq!(other_term_used("おかん元気？", &v.terms[0]), None);
        assert!(term_mentioned("オカンがね", &v.terms[0]));
        // へりくだった言い方は寄せない
        let d = s.add_exchange("v", "母が来た", "いいね", T0)?;
        let e = s.add_exchange("v", "母と出かけた", "いいね", T0)?;
        let f = NewConcept {
            name: "お父さん".into(), kind: "person".into(), forms: vec!["お父さん".into(), "父".into()], mentions: vec![d, e], proper: None
        };
        let g = NewConcept { name: "母上".into(), kind: "person".into(), forms: vec!["母上".into(), "母".into()], mentions: vec![d, e], proper: None };
        save(&mut s, vec![f, g], &[], &[d, e])?;
        assert_eq!(s.vocabulary("v")?.terms.len(), 1);
        Ok(())
    }

    #[test]
    fn counts_the_longer_form_first() {
        let surfaces = vec!["母".to_string(), "お母さん".to_string()];
        assert_eq!(count_uses(&surfaces, &["お母さんと母".into(), "お母さん".into()]), [1, 2]);
        assert_eq!(count_uses(&surfaces, &["祖母と母親".into()]), [0, 0], "ほかの語の中の 1 文字は数えない");
        let cat = UserTerm { name: "猫".into(), said: "にゃんこ".into(), others: vec!["猫".into()] };
        assert_eq!(other_term_used("子猫の動画を見た", &cat), None);
        assert_eq!(other_term_used("猫は元気？", &cat), Some("猫"));
        assert!(!term_mentioned("子猫がいた", &cat) && term_mentioned("猫がいた", &cat));
    }
}
