//! 記憶の強さ・保管・あらすじの章（DB の版 6。#105 Stage 3）
//!
//! - facts に強さの列を足す: 覚えた時（learned_at）・気持ちの強さ・安定度・思い出した回数と時刻。式は llm::forgetting
//! - 消さない: 古くなった・間違いだと分かったもの（outdated）は archived_at を付けて保管する（#90）。普段の注にも思い出しにも出さない
//! - 記憶の整理は差分で書く（今までは全部消して入れ直し、id が変わってベクトルも作り直していた）
//! - summary_entries: あらすじに書き足した文を、月ごとの章（period = 「2026-12」）に溜める。上限なし。思い出しの対象
//!
//! 移すときは、今ある facts を「今覚えた」とみなす（いきなり薄れさせない）。今のあらすじは、移した月の章の 1 件にする。

use anyhow::Result;
use rusqlite::{OptionalExtension, Transaction, params};
use std::collections::{HashMap, HashSet};

use super::{FactKind, Store};
use crate::llm::forgetting::{self, VIVID_MIN};

/// 版 5 → 6
pub(crate) const SCHEMA_V6: &str = "
ALTER TABLE facts ADD COLUMN learned_at REAL NOT NULL DEFAULT 0;
ALTER TABLE facts ADD COLUMN intensity REAL NOT NULL DEFAULT 0;
ALTER TABLE facts ADD COLUMN stability REAL NOT NULL DEFAULT 0;
ALTER TABLE facts ADD COLUMN recalls INTEGER NOT NULL DEFAULT 0;
ALTER TABLE facts ADD COLUMN last_recalled_at REAL NOT NULL DEFAULT 0;
ALTER TABLE facts ADD COLUMN archived_at REAL;
ALTER TABLE facts ADD COLUMN archive_reason TEXT NOT NULL DEFAULT '';
UPDATE facts SET learned_at = CAST(strftime('%s', 'now') AS REAL);
CREATE TABLE summary_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    voice TEXT NOT NULL,
    period TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX summary_entries_by_voice ON summary_entries (voice, period);
INSERT INTO summary_entries (voice, period, text, created_at)
    SELECT voice, strftime('%Y-%m', 'now', 'localtime'), summary, CAST(strftime('%s', 'now') AS REAL) FROM companions WHERE summary <> '';
";

/// 保管した理由: 記憶の整理で、古くなった・間違いだと分かった
pub const ARCHIVED_OUTDATED: &str = "outdated";

/// 強さの列（1 件分）
#[derive(Debug, Clone, Copy)]
struct Strength {
    learned_at: f64,
    intensity: f64,
    stability: f64,
    last_recalled_at: f64,
}

impl Strength {
    fn retrievability(&self, now: f64) -> f64 {
        let stability = forgetting::stability_or_initial(self.stability, self.intensity);
        forgetting::retrievability(self.learned_at.max(self.last_recalled_at), stability, now)
    }
}

const STRENGTH_COLS: &str = "learned_at, intensity, stability, last_recalled_at";

fn strength_of(r: &rusqlite::Row, at: usize) -> rusqlite::Result<Strength> {
    Ok(Strength { learned_at: r.get(at)?, intensity: r.get(at + 1)?, stability: r.get(at + 2)?, last_recalled_at: r.get(at + 3)? })
}

impl Store {
    /// その声の会話から覚えたこと（保管したものは除く。古い順）と、思い出しやすさ（0〜1）
    pub fn voice_fact_strengths(&self, voice: &str, now: f64) -> Result<Vec<(String, f64)>> {
        let mut st = self.conn.prepare(&format!(
            "SELECT text, {STRENGTH_COLS} FROM facts WHERE kind = 'fact' AND voice = ?1 AND archived_at IS NULL ORDER BY created_at, id"
        ))?;
        let rows = st.query_map([voice], |r| Ok((r.get::<_, String>(0)?, strength_of(r, 1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (text, s) = row?;
            out.push((text, s.retrievability(now)));
        }
        Ok(out)
    }

    /// はっきり覚えていること（思い出しやすさが VIVID_MIN 以上。普段の注の候補）と、薄れたこと（古い順）
    pub(crate) fn vivid_facts(&self, voice: &str, now: f64) -> Result<(Vec<String>, Vec<String>)> {
        let (vivid, faded): (Vec<_>, Vec<_>) = self.voice_fact_strengths(voice, now)?.into_iter().partition(|(_, r)| *r >= VIVID_MIN);
        Ok((vivid.into_iter().map(|(t, _)| t).collect(), faded.into_iter().map(|(t, _)| t).collect()))
    }

    /// facts の思い出しやすさ（id → 0〜1）。頼まれた記憶（explicit）と基本情報は薄れない（1）。保管したものは入れない
    pub fn fact_vividness(&self, ids: &[i64], now: f64) -> Result<HashMap<i64, f64>> {
        let mut st = self.conn.prepare(&format!("SELECT kind, {STRENGTH_COLS} FROM facts WHERE id = ?1 AND archived_at IS NULL"))?;
        let mut out = HashMap::new();
        for &id in ids {
            if let Some((kind, s)) = st.query_row([id], |r| Ok((r.get::<_, String>(0)?, strength_of(r, 1)?))).optional()? {
                out.insert(id, if kind == FactKind::Fact.as_str() { s.retrievability(now) } else { 1.0 });
            }
        }
        Ok(out)
    }

    /// 話に関係して思い出した・相手がまた話した facts（その声の会話から覚えたもの）を強める。強めた数を返す
    pub fn rehearse_facts(&self, voice: &str, texts: &[String], now: f64) -> Result<usize> {
        let mut st = self.conn.prepare(&format!(
            "SELECT id, {STRENGTH_COLS} FROM facts WHERE kind = 'fact' AND voice = ?1 AND text = ?2 AND archived_at IS NULL"
        ))?;
        let mut n = 0;
        // 会話のスレッドから呼ぶので、まとめて 1 回で書く
        let tx = self.conn.unchecked_transaction()?;
        for text in texts.iter().collect::<HashSet<_>>() {
            let Some((id, s)) = st.query_row(params![voice, text], |r| Ok((r.get::<_, i64>(0)?, strength_of(r, 1)?))).optional()? else { continue };
            let base = forgetting::stability_or_initial(s.stability, s.intensity);
            let Some(stability) = forgetting::rehearsed(base, s.learned_at, s.last_recalled_at, now) else { continue };
            tx.execute("UPDATE facts SET stability = ?1, recalls = recalls + 1, last_recalled_at = ?2 WHERE id = ?3", params![stability, now, id])?;
            n += 1;
        }
        drop(st);
        tx.commit()?;
        Ok(n)
    }

    /// あらすじの章の文（id → (章, 文)）
    pub fn summary_entries(&self, ids: &[i64]) -> Result<Vec<(i64, String, String)>> {
        let mut st = self.conn.prepare("SELECT period, text FROM summary_entries WHERE id = ?1")?;
        let mut out = Vec::new();
        for &id in ids {
            if let Some((p, t)) = st.query_row([id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))).optional()? {
                out.push((id, p, t));
            }
        }
        Ok(out)
    }

    /// その声のいまのあらすじ（依頼に入っている分）
    pub fn live_summary(&self, voice: &str) -> Result<String> {
        Ok(self.conn.query_row("SELECT summary FROM companions WHERE voice = ?1", [voice], |r| r.get(0)).optional()?.unwrap_or_default())
    }

    /// 章ごとの文の数（新しい章から。ログと確かめ用）
    pub fn summary_chapters(&self, voice: &str) -> Result<Vec<(String, usize)>> {
        let mut st = self.conn.prepare("SELECT period, COUNT(*) FROM summary_entries WHERE voice = ?1 GROUP BY period ORDER BY period DESC")?;
        let rows = st.query_map([voice], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize)))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}

/// その種類の facts を after に合わせる（差分だけ書く）。after に無いものは消さずに保管し、新しいものは今覚えたものとして足す。
/// 保管していた文がまた来たら、保管から戻す。intensity は新しい文の気持ちの強さ。（足した数, 保管した数）を返す
pub(crate) fn sync_facts(tx: &Transaction, voice: &str, kind: FactKind, after: &[String], intensity: &dyn Fn(&str) -> f64, source: &str, now: f64) -> Result<(usize, usize)> {
    let active: Vec<String> = {
        let mut st = tx.prepare("SELECT text FROM facts WHERE voice = ?1 AND kind = ?2 AND archived_at IS NULL")?;
        st.query_map(params![voice, kind.as_str()], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
    };
    let keep: HashSet<&String> = after.iter().collect();
    let mut archived = 0;
    for t in active.iter().filter(|t| !keep.contains(t)) {
        archived += tx.execute(
            "UPDATE facts SET archived_at = ?1, archive_reason = ?2 WHERE voice = ?3 AND kind = ?4 AND text = ?5 AND archived_at IS NULL",
            params![now, ARCHIVED_OUTDATED, voice, kind.as_str(), t],
        )?;
    }
    let have: HashSet<&String> = active.iter().collect();
    let mut order: f64 = tx.query_row("SELECT COALESCE(MAX(created_at), 0) FROM facts WHERE voice = ?1 AND kind = ?2", params![voice, kind.as_str()], |r| r.get(0))?;
    let mut added = 0;
    for t in after.iter().filter(|t| !have.contains(t)).collect::<Vec<_>>() {
        order += 1.0;
        added += tx.execute(
            "INSERT INTO facts (voice, kind, text, created_at, source, learned_at, intensity) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT (voice, kind, text) DO UPDATE SET archived_at = NULL, archive_reason = '', created_at = excluded.created_at,
               learned_at = excluded.learned_at, intensity = excluded.intensity, stability = 0, recalls = 0, last_recalled_at = 0",
            params![voice, kind.as_str(), t, order, source, now, intensity(t)],
        )?;
    }
    Ok((added, archived))
}

/// あらすじに書き足した文を、その月の章に残す
pub(crate) fn add_summary_entry(tx: &Transaction, voice: &str, period: &str, text: &str, now: f64) -> Result<()> {
    if !text.trim().is_empty() && !period.is_empty() {
        tx.execute("INSERT INTO summary_entries (voice, period, text, created_at) VALUES (?1, ?2, ?3, ?4)", params![voice, period, text, now])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::forgetting::SEC_PER_DAY;

    fn store() -> Result<(tempfile::TempDir, Store)> {
        let dir = tempfile::tempdir()?;
        let s = Store::open(&dir.path().join(super::super::DB_NAME))?;
        Ok((dir, s))
    }

    const T0: f64 = 1_800_000_000.0;

    #[test]
    fn sync_archives_instead_of_deleting_and_keeps_ids() -> Result<()> {
        let (_d, mut s) = store()?;
        let none = |_: &str| 0.0;
        let tx = s.transaction()?;
        sync_facts(&tx, "v", FactKind::Fact, &["猫が好き".into(), "犬を飼っている".into()], &none, "t", T0)?;
        tx.commit()?;
        let id_of = |s: &Store, t: &str| -> Result<i64> { Ok(s.conn.query_row("SELECT id FROM facts WHERE text = ?1", [t], |r| r.get(0))?) };
        let cat = id_of(&s, "猫が好き")?;
        let tx = s.transaction()?;
        let got = sync_facts(&tx, "v", FactKind::Fact, &["猫が好き".into(), "辛いのが好き".into()], &|_| 0.7, "t", T0 + 1.0)?;
        tx.commit()?;
        assert_eq!(got, (1, 1));
        assert_eq!(id_of(&s, "猫が好き")?, cat, "変わらない文の id はそのまま（ベクトルを作り直さない）");
        let reason: String = s.conn.query_row("SELECT archive_reason FROM facts WHERE text = '犬を飼っている'", [], |r| r.get(0))?;
        assert_eq!(reason, ARCHIVED_OUTDATED);
        assert_eq!(s.voice_fact_strengths("v", T0 + 2.0)?.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(), ["猫が好き", "辛いのが好き"]);
        // 保管した文がまた来たら戻す
        let tx = s.transaction()?;
        assert_eq!(sync_facts(&tx, "v", FactKind::Fact, &["猫が好き".into(), "辛いのが好き".into(), "犬を飼っている".into()], &none, "t", T0 + 3.0)?, (1, 0));
        tx.commit()?;
        assert_eq!(s.voice_fact_strengths("v", T0 + 4.0)?.len(), 3);
        Ok(())
    }

    #[test]
    fn facts_fade_unless_recalled_and_feelings_keep_them() -> Result<()> {
        let (_d, mut s) = store()?;
        let tx = s.transaction()?;
        sync_facts(&tx, "v", FactKind::Fact, &["昼はラーメン".into(), "母が入院した".into()], &|t: &str| if t.contains("入院") { 0.7 } else { 0.0 }, "t", T0)?;
        tx.commit()?;
        let later = T0 + 40.0 * SEC_PER_DAY;
        let (vivid, faded) = s.vivid_facts("v", later)?;
        assert_eq!((vivid, faded), (vec!["母が入院した".to_string()], vec!["昼はラーメン".to_string()]), "気持ちの強いことは長く残る");
        // 途中で思い出していれば残る
        assert_eq!(s.rehearse_facts("v", &["昼はラーメン".into()], T0 + 10.0 * SEC_PER_DAY)?, 1);
        assert_eq!(s.rehearse_facts("v", &["昼はラーメン".into()], T0 + 10.0 * SEC_PER_DAY + 60.0)?, 0, "同じ日のうちは強めない");
        assert!(s.vivid_facts("v", later)?.1.is_empty());
        let id: i64 = s.conn.query_row("SELECT id FROM facts WHERE text = '昼はラーメン'", [], |r| r.get(0))?;
        assert!(s.fact_vividness(&[id], later)?[&id] >= VIVID_MIN);
        Ok(())
    }
}
