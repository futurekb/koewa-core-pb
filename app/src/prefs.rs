//! 画面で選んだもの（マイク・スピーカー・声・割り込み・絞る・音量）を、設定ファイルの隣の koewa.ui.toml に残す。
//! 設定ファイル（koewa.toml）は利用者が書くもので、コメントを消さないよう画面からは書き換えない。

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const FILE_NAME: &str = "koewa.ui.toml";

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prefs {
    pub mic: Option<String>,
    pub speaker: Option<String>,
    pub voice: Option<PathBuf>,
    pub barge_in: Option<bool>,
    /// AI の声の音量（0.0〜1.0。無ければ 1.0）
    pub volume: Option<f32>,
    /// 割り込みかもしれない音で AI の声を絞る
    pub duck: Option<bool>,
}

impl Prefs {
    pub fn path_next_to(config: &Path) -> PathBuf {
        config.parent().unwrap_or(Path::new(".")).join(FILE_NAME)
    }

    /// 無ければ空（初めて開いたとき）
    pub fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(s) => toml::from_str(&s).with_context(|| format!("{} を読めない", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("{} を読めない", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, toml::to_string(self)?).with_context(|| format!("{} に書けない", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("koewa-prefs-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let p = dir.join(FILE_NAME);
        assert_eq!(Prefs::load(&p)?, Prefs::default());
        let v = Prefs { mic: Some("USBマイク".into()), speaker: None, voice: Some("a.speaker.safetensors".into()), barge_in: Some(false), volume: Some(0.6), duck: Some(false) };
        v.save(&p)?;
        let got = Prefs::load(&p);
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(got?, v);
        Ok(())
    }
}
