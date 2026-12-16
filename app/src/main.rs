//! Koewa の会話モードの画面（koewa.exe）。
//! koewa [--config koewa.toml] [--device cuda]
//! koewa --import-suite <koewa-suite のフォルダ> [--config koewa.toml]（記憶と履歴を取り込んで、結果を知らせて終わる）
//! 設定ファイルは、--config が無ければ exe の隣、無ければ今のフォルダの koewa.toml。
//! ログは設定ファイルの隣の koewa.log（書けなければ一時フォルダ）。
//! コンソールの無いアプリなので、起動できないときはメッセージボックスで知らせる。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod fonts;
mod prefs;

use anyhow::{Result, anyhow, bail};
use std::path::{Path, PathBuf};

const CONFIG_NAME: &str = "koewa.toml";
const LOG_NAME: &str = "koewa.log";
const WINDOW_SIZE: [f32; 2] = [760.0, 640.0];
const TITLE: &str = "Koewa";

/// 設定ファイルの場所。見つからなければ exe の隣（画面に「ここに置く」と出すため）
fn config_path(arg: Option<PathBuf>) -> PathBuf {
    if let Some(p) = arg {
        return p;
    }
    let next_to_exe = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(CONFIG_NAME)));
    let in_cwd = std::env::current_dir().map(|d| d.join(CONFIG_NAME)).ok();
    [next_to_exe.clone(), in_cwd].into_iter().flatten().find(|p| p.is_file()).or(next_to_exe).unwrap_or_else(|| PathBuf::from(CONFIG_NAME))
}

/// ログを開く。設定ファイルの隣に書けなければ一時フォルダ
fn open_log(config: &Path) -> Result<(std::fs::File, PathBuf)> {
    let near = config.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")).join(LOG_NAME);
    for p in [near, std::env::temp_dir().join(LOG_NAME)] {
        if let Ok(f) = std::fs::File::create(&p) {
            return Ok((f, p));
        }
    }
    Err(anyhow!("ログを書ける場所が無い"))
}

fn run() -> Result<()> {
    let (mut config, mut device, mut suite) = (None, "cuda".to_string(), None);
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--config" => config = Some(PathBuf::from(val()?)),
            "--device" => device = val()?,
            "--import-suite" => suite = Some(PathBuf::from(val()?)),
            _ => bail!("使い方: koewa [--config koewa.toml] [--device cuda] / koewa --import-suite <koewa-suite> [--config koewa.toml]"),
        }
    }
    let config = config_path(config);
    match open_log(&config) {
        Ok((log, path)) => {
            tracing_subscriber::fmt().with_writer(std::sync::Mutex::new(log)).with_ansi(false).init();
            tracing::info!("設定ファイル: {}・ログ: {}", config.display(), path.display());
        }
        // ログが無くても会話はできる
        Err(e) => eprintln!("{e:#}"),
    }
    if let Some(suite) = suite {
        return import_suite(&config, &suite);
    }
    let mut viewport = eframe::egui::ViewportBuilder::default().with_inner_size(WINDOW_SIZE).with_title(TITLE);
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    eframe::run_native(TITLE, options, Box::new(move |cc| Ok(Box::new(app::KoewaApp::new(cc, config, device)))))
        .map_err(|e| anyhow!("画面を開けない: {e}"))
}

/// ウィンドウとタスクバーのアイコン（exe のアイコンと同じ絵。tools/make_icon.py で作る）。
/// アイコン画像はリポジトリに無いので、無いままビルドしたときは既定のアイコンになる
/// （build.rs が assets/koewa.png を OUT_DIR に写し、koewa_has_icon を立てる）。
fn window_icon() -> Option<eframe::egui::IconData> {
    #[cfg(koewa_has_icon)]
    {
        eframe::icon_data::from_png_bytes(include_bytes!(concat!(env!("OUT_DIR"), "/koewa.png")))
            .inspect_err(|e| tracing::warn!("アイコンを読めない（既定のアイコンで続ける）: {e}"))
            .ok()
    }
    #[cfg(not(koewa_has_icon))]
    {
        None
    }
}

/// koewa-suite の記憶と履歴を取り込み、結果を知らせる
fn import_suite(config: &Path, suite: &Path) -> Result<()> {
    let cfg = koewa_core::config::Config::load(config)?;
    let r = koewa_core::storage::import::import_into(&cfg, suite)?;
    let backup = r.backup.as_ref().map(|b| format!("
取り込む前の DB: {}", b.display())).unwrap_or_default();
    let msg = format!("取り込みました。
{}
コピーの場所: {}{backup}", r.summary(), r.copy_dir.display());
    tracing::info!("{msg}");
    show_message(&msg, false);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        tracing::error!("{e:#}");
        show_message(&format!("{e:#}"), true);
        std::process::exit(1);
    }
}

/// 起動できない理由・取り込みの結果を知らせる（Windows はメッセージボックス。コンソールが無いため）
#[cfg(windows)]
fn show_message(msg: &str, error: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_ICONINFORMATION, MB_OK, MessageBoxW};
    let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (text, title) = (wide(msg), wide(TITLE));
    // SAFETY: どちらも 0 で終わる UTF-16。親の窓は無し
    let icon = if error { MB_ICONERROR } else { MB_ICONINFORMATION };
    unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), MB_OK | icon) };
}

#[cfg(not(windows))]
fn show_message(msg: &str, _error: bool) {
    eprintln!("{msg}");
}
