//! 聞き違いから記憶を守る（DB の版 7。#105 Stage 4 の前提）
//!
//! - heard_unsure: 往復ごとに、文字起こしがあいまいだった語（確率 UNCERTAIN_TOKEN_PROB 未満）と確率。
//!   あいまいな語だけから来た概念・関係・名前は覚えず、記憶も強めない
//! - misheard: 相手に聞き違いを訂正された語（「愛知って言った？」→「違う、あいづち」）。概念にせず、連想にも使わず、記憶も強めない。
//!   訂正のあとで、はっきり聞き取れた発言に違う日に CONFIRM_DAYS 回出てきたら、聞き違いの扱いをやめる（本当にその語を話している）
//! - confirmed_word: 語彙として認めてよい語か（はっきり聞き取れた発言に、違う日に CONFIRM_DAYS 回以上出てきた・聞き違いではない）。
//!   覚えた語彙を文字起こしの語彙（hotwords）に渡すのは、これを通った語だけにする（聞き違いが聞き違いを呼ぶ循環を作らない）
//!
//! この版より前の往復は、あいまいな語の記録が無いので、はっきり聞き取れたものとして数える。

use anyhow::Result;
use rusqlite::{OptionalExtension, params};
use std::collections::HashMap;

use super::Store;
use crate::stt::uncertain::Uncertain;

/// 版 6 → 7
pub(crate) const SCHEMA_V7: &str = "
CREATE TABLE heard_unsure (
    exchange_id INTEGER NOT NULL,
    word TEXT NOT NULL,
    prob REAL NOT NULL,
    PRIMARY KEY (exchange_id, word)
);
CREATE TABLE misheard (
    voice TEXT NOT NULL,
    word TEXT NOT NULL,
    correct TEXT NOT NULL DEFAULT '',
    exchange_id INTEGER,
    count INTEGER NOT NULL DEFAULT 1,
    at REAL NOT NULL,
    PRIMARY KEY (voice, word)
);
";

/// 語として認めるのに要る、はっきり聞き取れた発言が出てきた日の数
pub const CONFIRM_DAYS: i64 = 2;

/// 聞き違いとして扱う語の最短（1 文字の語で、それを含む記憶をまとめて止めない）
pub const MIN_UNSURE_CHARS: usize = 2;

/// 語とあいまいな語が重なるか（どちらかがもう一方を含む。短すぎる語は重ならないとみなす）
pub fn overlaps(word: &str, unsure: &str) -> bool {
    word.chars().count() >= MIN_UNSURE_CHARS && unsure.chars().count() >= MIN_UNSURE_CHARS && (word.contains(unsure) || unsure.contains(word))
}

/// 文が、聞き違いかもしれない語（MIN_UNSURE_CHARS 以上）のどれかを含むか
pub fn mentions_unclear(text: &str, words: &[String]) -> bool {
    words.iter().any(|w| w.chars().count() >= MIN_UNSURE_CHARS && text.contains(w.as_str()))
}

impl Store {
    /// 往復のあいまいな語を残す
    pub fn add_unsure(&self, exchange_id: i64, unsure: &[Uncertain]) -> Result<()> {
        for u in unsure {
            self.conn.execute(
                "INSERT INTO heard_unsure (exchange_id, word, prob) VALUES (?1, ?2, ?3)
                 ON CONFLICT (exchange_id, word) DO UPDATE SET prob = MIN(prob, excluded.prob)",
                params![exchange_id, u.word, u.prob],
            )?;
        }
        Ok(())
    }

    /// 往復ごとのあいまいな語（ids のうち、あるものだけ）
    pub fn unsure_words(&self, ids: &[i64]) -> Result<HashMap<i64, Vec<String>>> {
        let mut st = self.conn.prepare("SELECT word FROM heard_unsure WHERE exchange_id = ?1")?;
        let mut out = HashMap::new();
        for &id in ids {
            let words: Vec<String> = st.query_map([id], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
            if !words.is_empty() {
                out.insert(id, words);
            }
        }
        Ok(out)
    }

    /// 聞き違いを訂正された語を記録する（同じ語なら数を足す）
    pub fn record_misheard(&self, voice: &str, word: &str, correct: &str, exchange_id: Option<i64>, now: f64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO misheard (voice, word, correct, exchange_id, count, at) VALUES (?1, ?2, ?3, ?4, 1, ?5)
             ON CONFLICT (voice, word) DO UPDATE SET count = count + 1, at = excluded.at,
               correct = CASE WHEN excluded.correct <> '' THEN excluded.correct ELSE correct END, exchange_id = excluded.exchange_id",
            params![voice, word, correct, exchange_id, now],
        )?;
        Ok(())
    }

    /// いま聞き違いとして扱う語（訂正のあとで、はっきり聞き取れた発言に確かめられたものは除く）
    pub fn misheard_words(&self, voice: &str) -> Result<Vec<String>> {
        Ok(self.misheard_pairs(voice)?.into_iter().map(|(w, _)| w).collect())
    }

    /// いま聞き違いとして扱う語と、相手が言い直した語（分からなければ空）。新しく訂正された順
    pub fn misheard_pairs(&self, voice: &str) -> Result<Vec<(String, String)>> {
        let rows: Vec<(String, String, f64)> = {
            let mut st = self.conn.prepare("SELECT word, correct, at FROM misheard WHERE voice = ?1 ORDER BY at DESC, word")?;
            st.query_map([voice], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?
        };
        let mut out = Vec::new();
        for (word, correct, at) in rows {
            if self.confident_days(voice, &word, at)? < CONFIRM_DAYS {
                out.push((word, correct));
            }
        }
        Ok(out)
    }

    /// 語彙として認めてよい語か: はっきり聞き取れた発言に、違う日に CONFIRM_DAYS 回以上出てきて、聞き違いでもない
    pub fn confirmed_word(&self, voice: &str, word: &str) -> Result<bool> {
        let at: Option<f64> = self.conn.query_row("SELECT at FROM misheard WHERE voice = ?1 AND word = ?2", params![voice, word], |r| r.get(0)).optional()?;
        Ok(self.confident_days(voice, word, at.unwrap_or(0.0))? >= CONFIRM_DAYS)
    }

    /// since より後に、word がはっきり聞き取れた（あいまいな語と重ならない）相手の発言に出てきた日の数
    pub(crate) fn confident_days(&self, voice: &str, word: &str, since: f64) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(DISTINCT date(x.created_at, 'unixepoch', 'localtime')) FROM exchanges x
             WHERE x.voice = ?1 AND x.created_at > ?3 AND instr(x.user_text, ?2) > 0
               AND NOT EXISTS (SELECT 1 FROM heard_unsure h WHERE h.exchange_id = x.id AND (instr(h.word, ?2) > 0 OR instr(?2, h.word) > 0))",
            params![voice, word, since],
            |r| r.get(0),
        )?)
    }

    /// 連想のネットワークを読み直す印: 訂正の記録の数と、聞き違いがあれば最新の往復（はっきり聞こえて聞き違いの扱いをやめるのは、往復が増えたとき）
    pub(crate) fn misheard_rev(&self) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT CASE WHEN EXISTS (SELECT 1 FROM misheard)
                THEN (SELECT SUM(count) FROM misheard) * 1000003 + (SELECT COALESCE(MAX(id), 0) FROM exchanges) ELSE 0 END",
            [],
            |r| r.get(0),
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: f64 = 86_400.0;
    const T0: f64 = 1_800_000_000.0;

    fn store() -> Result<(tempfile::TempDir, Store)> {
        let dir = tempfile::tempdir()?;
        let s = Store::open(&dir.path().join(super::super::DB_NAME))?;
        Ok((dir, s))
    }

    fn unsure(word: &str) -> Vec<Uncertain> {
        vec![Uncertain { word: word.into(), prob: 0.05 }]
    }

    #[test]
    fn words_need_clear_sightings_on_two_days() -> Result<()> {
        let (_d, s) = store()?;
        let a = s.add_exchange("v", "愛知を打つのが苦手", "そうなんだ", T0)?;
        s.add_unsure(a, &unsure("愛知"))?;
        s.add_exchange("v", "愛知の名古屋に行った", "いいね", T0 + 60.0)?;
        assert!(!s.confirmed_word("v", "愛知")?, "あいまいな発言は数えず、同じ日は 1 回");
        s.add_exchange("v", "愛知の味噌カツがうまい", "いいね", T0 + DAY)?;
        assert!(s.confirmed_word("v", "愛知")?);
        assert_eq!(s.unsure_words(&[a])?[&a], ["愛知"]);
        Ok(())
    }

    #[test]
    fn a_correction_holds_until_the_word_is_heard_clearly_again() -> Result<()> {
        let (_d, s) = store()?;
        s.add_exchange("v", "愛知の味噌カツ", "いいね", T0)?;
        s.add_exchange("v", "愛知に住んでる", "いいね", T0 + DAY)?;
        s.record_misheard("v", "愛知", "あいづち", None, T0 + 2.0 * DAY)?;
        assert_eq!(s.misheard_words("v")?, ["愛知"], "訂正の前に聞いた分は数えない");
        assert!(!s.confirmed_word("v", "愛知")?);
        s.add_exchange("v", "愛知に帰省する", "いいね", T0 + 3.0 * DAY)?;
        s.add_exchange("v", "愛知のお土産", "いいね", T0 + 4.0 * DAY)?;
        assert!(s.misheard_words("v")?.is_empty(), "訂正のあと、はっきり 2 日聞いたら戻す");
        assert!(overlaps("愛知", "愛知県") && !overlaps("愛知", "名古屋"));
        Ok(())
    }
}
