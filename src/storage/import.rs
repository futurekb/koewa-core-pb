//! koewa-suite の記憶と履歴の取り込み（読み取りだけ）。
//! 元のファイルは開かない。使うファイルだけを `<保存のフォルダ>/import/<日時>/` に同じ並びでコピーし、コピーだけを読む。
//! SQLite は -wal も一緒にコピーする（まだ本体に書き戻していない往復が -wal にある。-shm は開くときに作り直されるので要らない）。
//! コピーの間に元が書き換わったら（koewa-suite が動いている）やり直し、それでも変わるならエラーにする（ずれた -wal は黙って無視されるため）。
//! コピーするのは次だけ（API キーのファイル（*.local.json）などには触れない）:
//! - data/talk/talk_history.sqlite3: 全部の往復（exchanges） → exchanges
//! - data/talk/talk_memory.sqlite3: 「覚えといて」と頼まれたこと（memories） → facts（explicit）
//! - settings/companions/<声>.json: 人格・覚えていること・あらすじ → companions・facts（fact）
//! - settings/user_profile.json: 相手の名前と、どの声も知っている基本情報 → kv・facts（user）
//!
//! 書く前に、こちらの DB が空でなければ `.bak-YYYYMMDD-import` を残す。何度取り込んでもよい（往復は重ならず、覚えていることは最新に置き換わる）。
//! 移さないもの: 内面（talk_psyche.sqlite3）・声の基準（voice_baseline.json）・埋め込み・companions の history（往復は talk_history にある）。

use super::{FactKind, FactRow, KV_USER_NAME, SHARED_VOICE, Store, add_imported_exchange, now_secs, record_import, replace_facts, sanitize_voice, set_companion, set_kv};
use crate::config::Config;
use crate::llm::prompt::Profile;
use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};

const HISTORY_DB: &str = "data/talk/talk_history.sqlite3";
const MEMORY_DB: &str = "data/talk/talk_memory.sqlite3";
const COMPANIONS_DIR: &str = "settings/companions";
const USER_PROFILE: &str = "settings/user_profile.json";
/// SQLite と一緒にコピーするファイルの末尾
const SQLITE_SIDECARS: [&str; 1] = ["-wal"];
/// コピーの間に元が書き換わったときに、やり直す回数
const COPY_ATTEMPTS: usize = 3;
/// 取り込んだ往復の出どころの頭（koewa-suite の source を後ろに付ける）
const SOURCE_PREFIX: &str = "koewa-suite";
/// 声ごとに覚えていることの上限（koewa-suite の max_facts。新しいほうを残す）
const MAX_FACTS: usize = 40;
/// コピーを置くフォルダ（保存のフォルダの中）
pub const IMPORT_DIR: &str = "import";

/// 取り込んだ結果
#[derive(Debug, Default)]
pub struct ImportReport {
    /// コピーを置いたフォルダ
    pub copy_dir: PathBuf,
    /// 取り込む前のこちらの DB のバックアップ（空だったら無し）
    pub backup: Option<PathBuf>,
    /// 人格を取り込んだ声
    pub voices: Vec<String>,
    /// 覚えていること（声ごと）・基本情報・頼まれた記憶の件数
    pub facts: usize,
    pub user_facts: usize,
    pub explicit: usize,
    /// 往復: 新しく足した数と、読んだ数
    pub exchanges_added: usize,
    pub exchanges_read: usize,
}

impl ImportReport {
    pub fn summary(&self) -> String {
        format!(
            "声 {}（{}）・覚えていること {} 件・基本情報 {} 件・頼まれた記憶 {} 件・往復 {} 件を足した（読んだのは {} 件）",
            self.voices.len(),
            self.voices.join("・"),
            self.facts,
            self.user_facts,
            self.explicit,
            self.exchanges_added,
            self.exchanges_read
        )
    }
}

/// 設定ファイルの保存のフォルダに取り込む（CLI と画面から）
pub fn import_into(cfg: &Config, suite: &Path) -> Result<ImportReport> {
    let mut store = Store::open(&cfg.db_path())?;
    import_koewa_suite(suite, &cfg.storage_dir(), &mut store)
}

/// suite（koewa-suite のフォルダ）から取り込む。data_dir は保存のフォルダ（コピーをここに置く）
pub fn import_koewa_suite(suite: &Path, data_dir: &Path, store: &mut Store) -> Result<ImportReport> {
    if !suite.join("settings").is_dir() && !suite.join("data").join("talk").is_dir() {
        bail!("{} は koewa-suite のフォルダではない（settings も data/talk も無い）", suite.display());
    }
    let copy_dir = new_copy_dir(data_dir)?;
    let copied = copy_sources(suite, &copy_dir)?;
    if copied.is_empty() {
        bail!("{} に取り込めるものが無い", suite.display());
    }
    tracing::info!("koewa-suite のファイル {} 個を {} にコピーした", copied.len(), copy_dir.display());

    let mut report = ImportReport { copy_dir: copy_dir.clone(), ..ImportReport::default() };
    let companions = read_companions(&copy_dir)?;
    let (user_name, user_facts) = read_user_profile(&copy_dir.join(USER_PROFILE))?;
    let explicit = read_explicit(&copy_dir.join(MEMORY_DB))?;
    let exchanges = read_exchanges(&copy_dir.join(HISTORY_DB))?;
    report.exchanges_read = exchanges.len();

    if !store.is_empty()? {
        report.backup = Some(store.backup("import")?);
    }
    let at = now_secs();
    let source = format!("{SOURCE_PREFIX}:{}", copy_dir.display());
    let tx = store.transaction()?;
    for c in &companions {
        set_companion(&tx, &c.voice, &c.profile, &c.summary, at)?;
        report.facts += replace_facts(&tx, &[c.voice.as_str()], FactKind::Fact, &c.facts, &source)?;
        report.voices.push(c.voice.clone());
    }
    if let Some(facts) = &user_facts {
        report.user_facts = replace_facts(&tx, &[SHARED_VOICE], FactKind::User, facts, &source)?;
    }
    if let Some(name) = &user_name {
        set_kv(&tx, KV_USER_NAME, name)?;
    }
    if let Some(rows) = &explicit {
        // 頼まれた記憶は取り込みでしか増えないので、どの声の分も最新に置き換える
        let mut voices: Vec<&str> = rows.iter().map(|r| r.voice.as_str()).collect();
        voices.extend(companions.iter().map(|c| c.voice.as_str()));
        voices.push(SHARED_VOICE);
        voices.sort_unstable();
        voices.dedup();
        report.explicit = replace_facts(&tx, &voices, FactKind::Explicit, rows, &source)?;
    }
    for e in &exchanges {
        report.exchanges_added += add_imported_exchange(&tx, &e.voice, &e.user, &e.reply, e.created_at, &format!("{SOURCE_PREFIX}:{}", e.source))?;
    }
    record_import(&tx, suite, &copy_dir, &report.summary(), at)?;
    tx.commit()?;
    Ok(report)
}

/// import/<YYYYMMDD-HHMMSS>（同じ名前があれば -2, -3 …）
fn new_copy_dir(data_dir: &Path) -> Result<PathBuf> {
    let base = data_dir.join(IMPORT_DIR).join(chrono::Local::now().format("%Y%m%d-%H%M%S").to_string());
    let mut dir = base.clone();
    let mut n = 2;
    while dir.exists() {
        dir = PathBuf::from(format!("{}-{n}", base.display()));
        n += 1;
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("{} を作れない", dir.display()))?;
    Ok(dir)
}

/// 取り込むファイルを、suite の中と同じ並びで dest にコピーする。コピーしたもの（suite からの相対パス）を返す
fn copy_sources(suite: &Path, dest: &Path) -> Result<Vec<PathBuf>> {
    let mut wanted: Vec<PathBuf> = Vec::new();
    for db in [HISTORY_DB, MEMORY_DB] {
        wanted.push(PathBuf::from(db));
        wanted.extend(SQLITE_SIDECARS.iter().map(|s| PathBuf::from(format!("{db}{s}"))));
    }
    wanted.push(PathBuf::from(USER_PROFILE));
    let companions = suite.join(COMPANIONS_DIR);
    if companions.is_dir() {
        for entry in std::fs::read_dir(&companions).with_context(|| format!("{} を読めない", companions.display()))? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            if is_companion_file(&name) {
                wanted.push(Path::new(COMPANIONS_DIR).join(name));
            }
        }
    }
    for attempt in 1..=COPY_ATTEMPTS {
        let before = stamps(suite, &wanted);
        let mut copied = Vec::new();
        for rel in &wanted {
            let from = suite.join(rel);
            if !from.is_file() {
                continue;
            }
            let to = dest.join(rel);
            if let Some(dir) = to.parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::copy(&from, &to).with_context(|| format!("{} をコピーできない", from.display()))?;
            copied.push(rel.clone());
        }
        if stamps(suite, &wanted) == before {
            return Ok(copied);
        }
        tracing::warn!("コピーの間に koewa-suite のファイルが書き換わった（{attempt} 回目）。やり直す");
        for rel in &copied {
            if let Err(e) = std::fs::remove_file(dest.join(rel)) {
                tracing::warn!("書きかけのコピー {} を消せない: {e}", rel.display());
            }
        }
    }
    bail!("koewa-suite のファイルが書き換わり続けている。koewa-suite を閉じてから取り込む")
}

/// ファイルごとの大きさと更新時刻（無いファイルは None）
fn stamps(root: &Path, rels: &[PathBuf]) -> Vec<Option<(u64, std::time::SystemTime)>> {
    rels.iter().map(|r| std::fs::metadata(root.join(r)).ok().and_then(|m| Some((m.len(), m.modified().ok()?)))).collect()
}

/// 元の DB の声（空は「どの声とも共通」のまま。ほかは声のファイルの名前と同じ形にする）
fn db_voice(v: String) -> String {
    if v.is_empty() { v } else { sanitize_voice(&v) }
}

/// companions の <声>.json だけ（バックアップの .json.bak-* と、念のため *.local.json は除く）
fn is_companion_file(name: &str) -> bool {
    name.ends_with(".json") && !name.ends_with(".local.json") && name.len() > ".json".len()
}

struct Companion {
    voice: String,
    profile: Profile,
    summary: String,
    facts: Vec<FactRow>,
}

fn read_json(path: &Path) -> Result<Option<serde_json::Value>> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("{} を読めない", path.display()))?;
    Ok(Some(serde_json::from_str(&text).with_context(|| format!("{} が JSON として読めない", path.display()))?))
}

/// 文字の列（文字でないもの・空のものは除く）
fn strings(v: Option<&serde_json::Value>) -> Vec<String> {
    v.and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default()
}

fn read_companions(copy_dir: &Path) -> Result<Vec<Companion>> {
    let dir = copy_dir.join(COMPANIONS_DIR);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let Some(data) = read_json(&path)? else { continue };
        let voice = sanitize_voice(&path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
        // 文字の項目だけを人格にする（null などは既定値）
        let fields: serde_json::Map<String, serde_json::Value> =
            data.get("profile").and_then(|p| p.as_object()).map(|m| m.iter().filter(|(_, v)| v.is_string()).map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
        let profile: Profile = serde_json::from_value(serde_json::Value::Object(fields)).with_context(|| format!("{} の人格を読めない", path.display()))?;
        let memory = data.get("memory");
        let summary = memory.and_then(|m| m.get("summary")).and_then(|s| s.as_str()).unwrap_or_default().trim().to_string();
        // 順番を保つため、時刻は並び順にする（koewa-suite の facts は古い順）
        let all = strings(memory.and_then(|m| m.get("facts")));
        let facts = all[all.len().saturating_sub(MAX_FACTS)..]
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, text)| FactRow { voice: voice.clone(), text, created_at: i as f64 })
            .collect();
        out.push(Companion { voice, profile, summary, facts });
    }
    Ok(out)
}

/// 相手の名前と基本情報（ファイルが無ければ None。あれば、空でも置き換える）
fn read_user_profile(path: &Path) -> Result<(Option<String>, Option<Vec<FactRow>>)> {
    let Some(data) = read_json(path)? else { return Ok((None, None)) };
    let name = data.get("user_name").and_then(|n| n.as_str()).map(|s| s.trim().to_string());
    let facts = strings(data.get("facts"))
        .into_iter()
        .enumerate()
        .map(|(i, text)| FactRow { voice: SHARED_VOICE.into(), text, created_at: i as f64 })
        .collect();
    Ok((name, Some(facts)))
}

/// コピーした SQLite を開く（コピーなので、-wal の分を本体に書き戻してよい）
fn open_copy(path: &Path) -> Result<Option<Connection>> {
    if !path.is_file() {
        return Ok(None);
    }
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX)
        .with_context(|| format!("{} を開けない", path.display()))?;
    Ok(Some(conn))
}

/// 列があれば COALESCE(列, '')、無い古いファイルなら ''（列は後から足されたもの）
fn column_or_empty(conn: &Connection, table: &str, column: &str) -> Result<String> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let names: Vec<String> = stmt.query_map([], |r| r.get(1))?.collect::<rusqlite::Result<_>>()?;
    Ok(if names.iter().any(|n| n == column) { format!("COALESCE({column}, '')") } else { "''".into() })
}

/// 頼まれた記憶（DB が無ければ None）。声の列が無い古いファイルは、どの声とも共通
fn read_explicit(path: &Path) -> Result<Option<Vec<FactRow>>> {
    let Some(conn) = open_copy(path)? else { return Ok(None) };
    // 種類（kind）では絞らない（koewa-suite の MemoryStore.all・search も絞らない。今の種類は explicit だけ）
    let voice = column_or_empty(&conn, "memories", "voice")?;
    let mut stmt = conn.prepare(&format!("SELECT {voice}, COALESCE(text, ''), created_at FROM memories ORDER BY created_at, id"))?;
    let rows = stmt
        .query_map([], |r| Ok(FactRow { voice: db_voice(r.get(0)?), text: r.get::<_, String>(1)?.trim().to_string(), created_at: r.get(2)? }))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(Some(rows.into_iter().filter(|r| !r.text.is_empty()).collect()))
}

struct ExchangeRow {
    voice: String,
    user: String,
    reply: String,
    created_at: f64,
    source: String,
}

/// 全部の往復（声の列が無い古いファイルは、声 ''）
fn read_exchanges(path: &Path) -> Result<Vec<ExchangeRow>> {
    let Some(conn) = open_copy(path)? else { return Ok(Vec::new()) };
    let voice = column_or_empty(&conn, "exchanges", "voice")?;
    let source = column_or_empty(&conn, "exchanges", "source")?;
    let mut stmt = conn.prepare(&format!(
        "SELECT {voice}, COALESCE(user_text, ''), COALESCE(reply, ''), created_at, {source} FROM exchanges ORDER BY created_at, id"
    ))?;
    let rows = stmt
        .query_map([], |r| {
            Ok(ExchangeRow { voice: db_voice(r.get(0)?), user: r.get(1)?, reply: r.get(2)?, created_at: r.get(3)?, source: r.get(4)? })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows.into_iter().filter(|e| !e.user.trim().is_empty() && !e.reply.trim().is_empty()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::time::SystemTime;

    /// koewa-suite と同じ形の、小さな偽のフォルダを作る。返す接続を開いている間は -wal が残る
    fn fake_suite(root: &Path) -> Result<(Connection, Connection)> {
        std::fs::create_dir_all(root.join("data/talk"))?;
        std::fs::create_dir_all(root.join(COMPANIONS_DIR))?;
        std::fs::write(
            root.join(COMPANIONS_DIR).join("ameme.json"),
            r#"{"profile": {"ai_name": "あめめ", "tone": "タメ口", "user_name": null, "extra": 1},
               "memory": {"facts": ["10/8（木）: 猫を飼っている", "辛いのが好き", ""], "summary": "猫の話をした"},
               "history": [{"role": "user", "content": "x"}]}"#,
        )?;
        std::fs::write(root.join(COMPANIONS_DIR).join("ameme.json.bak-20261011-x"), "{}")?;
        std::fs::write(root.join("settings/user_profile.json"), r#"{"user_name": "けんた", "facts": ["東京に住んでいる"]}"#)?;
        // 取り込んではいけないファイル（API キー）
        std::fs::write(root.join("settings/groq_config.local.json"), r#"{"api_key": "dummy"}"#)?;
        let wal = |p: &Path| -> Result<Connection> {
            let c = Connection::open(p)?;
            c.pragma_update(None, "journal_mode", "WAL")?;
            c.pragma_update(None, "wal_autocheckpoint", 0)?;
            Ok(c)
        };
        let h = wal(&root.join(HISTORY_DB))?;
        h.execute_batch(
            "CREATE TABLE exchanges (id INTEGER PRIMARY KEY AUTOINCREMENT, user_text TEXT NOT NULL, reply TEXT NOT NULL,
               created_at REAL NOT NULL, source TEXT NOT NULL DEFAULT '', embedding BLOB, embed_model TEXT, embed_dim INTEGER,
               voice TEXT NOT NULL DEFAULT '', UNIQUE (created_at, user_text));
             INSERT INTO exchanges (user_text, reply, created_at, source, voice) VALUES ('おはよう', 'おはよー', 1.0, 'talk', 'ameme');
             INSERT INTO exchanges (user_text, reply, created_at, source, voice) VALUES ('雨だ', '傘ある？', 2.0, 'talk_turns', 'ameme');
             INSERT INTO exchanges (user_text, reply, created_at, source, voice) VALUES ('', '空', 3.0, 'talk', 'ameme');",
        )?;
        let m = wal(&root.join(MEMORY_DB))?;
        m.execute_batch(
            "CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, text TEXT NOT NULL UNIQUE,
               provider TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL);
             INSERT INTO memories (kind, text, created_at) VALUES ('explicit', '誕生日は 5 月', 1.0);",
        )?;
        Ok((h, m))
    }

    /// フォルダの中の全部のファイルの中身と更新時刻
    fn snapshot(root: &Path) -> Result<BTreeMap<PathBuf, (Vec<u8>, SystemTime)>> {
        let mut out = BTreeMap::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d)? {
                let p = e?.path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    out.insert(p.clone(), (std::fs::read(&p)?, std::fs::metadata(&p)?.modified()?));
                }
            }
        }
        Ok(out)
    }

    #[test]
    fn imports_from_copies_and_leaves_the_originals_alone() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let suite = tmp.path().join("suite");
        let (_h, _m) = fake_suite(&suite)?;
        assert!(suite.join(format!("{HISTORY_DB}-wal")).is_file(), "まだ -wal にある往復も取り込む");
        let before = snapshot(&suite)?;
        let data = tmp.path().join("data");
        let mut store = Store::open(&data.join(super::super::DB_NAME))?;
        let r = import_koewa_suite(&suite, &data, &mut store)?;
        assert_eq!(snapshot(&suite)?, before, "元のファイルは中身も更新時刻も変わらない");

        assert!(r.copy_dir.starts_with(data.join(IMPORT_DIR)));
        assert!(r.copy_dir.join(HISTORY_DB).is_file());
        assert!(!r.copy_dir.join("settings/groq_config.local.json").exists(), "API キーのファイルはコピーしない");
        assert!(!r.copy_dir.join(COMPANIONS_DIR).join("ameme.json.bak-20261011-x").exists());
        assert!(r.backup.is_none(), "空の DB はバックアップしない");
        assert_eq!((r.voices.as_slice(), r.facts, r.user_facts, r.explicit), (["ameme".to_string()].as_slice(), 2, 1, 1));
        assert_eq!((r.exchanges_added, r.exchanges_read), (2, 2));

        let p = store.profile("ameme")?.expect("profile");
        assert_eq!((p.ai_name.as_str(), p.tone.as_str(), p.user_name.as_str()), ("あめめ", "タメ口", "けんた"));
        assert_eq!(p.first_person, Profile::default().first_person, "書いていない項目は既定値");
        let mem = store.memory("ameme")?;
        assert_eq!(mem.facts, ["10/8（木）: 猫を飼っている", "辛いのが好き", "誕生日は 5 月"]);
        assert_eq!(mem.summary, "猫の話をした");
        assert_eq!(mem.user_facts, ["東京に住んでいる"]);
        assert_eq!(store.recent_history("ameme", 12)?.len(), 4);

        // もう一度取り込むと、往復は重ならず、前の DB はバックアップされる
        let again = import_koewa_suite(&suite, &data, &mut store)?;
        assert_eq!(again.exchanges_added, 0);
        assert_ne!(again.copy_dir, r.copy_dir);
        let bak = again.backup.expect("backup");
        assert!(bak.to_string_lossy().contains(".bak-") && bak.to_string_lossy().ends_with("-import"));
        assert_eq!(Store::open(&bak)?.count_exchanges("ameme")?, 2);
        assert_eq!(store.memory("ameme")?.facts.len(), 3, "覚えていることは置き換わる（増えない）");
        assert_eq!(snapshot(&suite)?, before);
        Ok(())
    }

    /// 声・出どころの列が無い古いファイルも読める（声は共通、出どころは空）
    #[test]
    fn reads_old_schemas() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let suite = tmp.path().join("suite");
        std::fs::create_dir_all(suite.join("data/talk"))?;
        Connection::open(suite.join(HISTORY_DB))?.execute_batch(
            "CREATE TABLE exchanges (id INTEGER PRIMARY KEY, user_text TEXT NOT NULL, reply TEXT NOT NULL, created_at REAL NOT NULL);
             INSERT INTO exchanges (user_text, reply, created_at) VALUES ('a', 'b', 1.0);",
        )?;
        Connection::open(suite.join(MEMORY_DB))?.execute_batch(
            "CREATE TABLE memories (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, created_at REAL NOT NULL);
             INSERT INTO memories (kind, text, created_at) VALUES ('explicit', '共通の', 1.0);",
        )?;
        let data = tmp.path().join("data");
        let mut store = Store::open(&data.join(super::super::DB_NAME))?;
        let r = import_koewa_suite(&suite, &data, &mut store)?;
        assert_eq!((r.exchanges_added, r.explicit), (1, 1));
        assert_eq!(store.recent_history(SHARED_VOICE, 12)?.len(), 2);
        assert_eq!(store.memory("ameme")?.facts, ["共通の"]);
        Ok(())
    }

    #[test]
    fn rejects_a_folder_that_is_not_koewa_suite() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut store = Store::open(&tmp.path().join("db.sqlite3"))?;
        assert!(import_koewa_suite(tmp.path(), &tmp.path().join("data"), &mut store).is_err());
        Ok(())
    }

    #[test]
    fn companion_files_only() {
        assert!(is_companion_file("ameme.json"));
        assert!(!is_companion_file("ameme.json.bak-20261011-x"));
        assert!(!is_companion_file("x.local.json"));
        assert!(!is_companion_file(".json"));
    }
}
