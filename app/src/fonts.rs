//! 画面の日本語フォント。Yu Gothic UI を名前で探して使い、無ければ Meiryo UI。中国語のフォントは使わない
//! （egui の既定のフォントには日本語が無く、システムに任せると中国語の字形になることがある）。
//! Windows のフォントの一覧（レジストリ）からファイルを引き、.ttc の中の書体を名前で確かめて選ぶ。

use anyhow::{Result, anyhow};
use eframe::egui::{self, FontData, FontDefinitions, FontFamily};
use std::path::PathBuf;
use std::sync::Arc;

/// 使う順（最初に見つかったもの）
const PREFERRED: [&str; 2] = ["Yu Gothic UI", "Meiryo UI"];
/// 書体の名前の ID（TrueType の name テーブル）: ファミリー名と、その細かい版
const NAME_FAMILY: u16 = 1;
const NAME_TYPO_FAMILY: u16 = 16;
const NAME_SUBFAMILY: u16 = 2;
const NAME_TYPO_SUBFAMILY: u16 = 17;
/// 太さの名前（これを選ぶ）
const REGULAR: &str = "Regular";

/// 見つけた書体
pub struct FoundFont {
    pub family: String,
    pub path: PathBuf,
    pub index: u32,
    /// ファイルの中身（.ttc は十数 MB あるので、読むのは 1 回だけ）
    bytes: Vec<u8>,
}

/// Yu Gothic UI（か Meiryo UI）を入れた FontDefinitions。どちらも無ければエラー
pub fn japanese_fonts() -> Result<(FontDefinitions, FoundFont)> {
    let mut found = PREFERRED
        .iter()
        .find_map(|fam| match find_font(fam) {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::info!("{e:#}");
                None
            }
        })
        .ok_or_else(|| anyhow!("日本語のフォント（{} か {}）が見つからない", PREFERRED[0], PREFERRED[1]))?;
    let mut defs = FontDefinitions::default();
    let mut data = FontData::from_owned(std::mem::take(&mut found.bytes));
    data.index = found.index;
    defs.font_data.insert(found.family.clone(), Arc::new(data));
    for fam in [FontFamily::Proportional, FontFamily::Monospace] {
        defs.families.entry(fam).or_default().insert(0, found.family.clone());
    }
    Ok((defs, found))
}

pub fn install(ctx: &egui::Context) -> Result<FoundFont> {
    let (defs, found) = japanese_fonts()?;
    ctx.set_fonts(defs);
    Ok(found)
}

/// family の Regular の書体を探す（ファイルと .ttc の中の番号）
fn find_font(family: &str) -> Result<FoundFont> {
    for path in font_files(family)? {
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("フォント {} を読めない: {e}", path.display());
                continue;
            }
        };
        let faces = ttf_parser::fonts_in_collection(&bytes).unwrap_or(1);
        for index in 0..faces {
            let Ok(face) = ttf_parser::Face::parse(&bytes, index) else { continue };
            let names: Vec<(u16, String)> =
                face.names().into_iter().filter(|n| n.is_unicode()).filter_map(|n| n.to_string().map(|s| (n.name_id, s))).collect();
            let has = |id: u16, want: &str| names.iter().any(|(i, s)| *i == id && s == want);
            // 細かい名前（16・17）があればそれだけで見る（1・2 は「Yu Gothic UI」「Regular」でも Semilight のことがある）
            let typo = names.iter().any(|(i, _)| *i == NAME_TYPO_FAMILY);
            let (fam_id, sub_id) = if typo { (NAME_TYPO_FAMILY, NAME_TYPO_SUBFAMILY) } else { (NAME_FAMILY, NAME_SUBFAMILY) };
            let regular = has(sub_id, REGULAR) || (typo && !names.iter().any(|(i, _)| *i == sub_id) && has(NAME_SUBFAMILY, REGULAR));
            if has(fam_id, family) && regular {
                return Ok(FoundFont { family: family.to_string(), path, index, bytes });
            }
        }
    }
    Err(anyhow!("{family} が見つからない"))
}

/// フォントの一覧で、名前に family を含むもののファイル
#[cfg(windows)]
fn font_files(family: &str) -> Result<Vec<PathBuf>> {
    use winreg::RegKey;
    use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};
    const FONTS_KEY: &str = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts";
    let windir = std::env::var_os("WINDIR").map(PathBuf::from).ok_or_else(|| anyhow!("WINDIR が無い"))?;
    let mut out = Vec::new();
    for root in [HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER] {
        let Ok(key) = RegKey::predef(root).open_subkey(FONTS_KEY) else { continue };
        for (name, value) in key.enum_values().flatten() {
            if !name.contains(family) {
                continue;
            }
            let file = PathBuf::from(value.to_string());
            // 利用者のフォントは絶対パス、システムのフォントはファイル名だけ
            out.push(if file.is_absolute() { file } else { windir.join("Fonts").join(file) });
        }
    }
    Ok(out)
}

#[cfg(not(windows))]
fn font_files(_family: &str) -> Result<Vec<PathBuf>> {
    Err(anyhow!("日本語のフォントの探し方は Windows だけ"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// この PC に Yu Gothic UI か Meiryo UI があれば見つかる（無ければ何もしない）
    #[test]
    fn finds_a_japanese_ui_font() {
        if let Ok((_, f)) = japanese_fonts() {
            assert!(PREFERRED.contains(&f.family.as_str()));
            assert!(f.path.is_file());
        }
    }
}
