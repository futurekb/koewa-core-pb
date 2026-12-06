//! 音声デバイスの一覧と選択（cpal。Windows では WASAPI）。
//! 名前の一部で選び、見つからない・指定なしなら既定のデバイスを使う。

use anyhow::{Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait};

/// 入力・出力のどちらか
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Input,
    Output,
}

/// デバイスの名前の一覧
pub fn list(dir: Direction) -> Result<Vec<String>> {
    let host = cpal::default_host();
    let devices = match dir {
        Direction::Input => host.input_devices()?,
        Direction::Output => host.output_devices()?,
    };
    Ok(devices.filter_map(|d| d.name().ok()).collect())
}

/// 既定のデバイスの名前
pub fn default_name(dir: Direction) -> Option<String> {
    let host = cpal::default_host();
    let d = match dir {
        Direction::Input => host.default_input_device(),
        Direction::Output => host.default_output_device(),
    };
    d.and_then(|d| d.name().ok())
}

/// name を名前に含むデバイス（大文字小文字は区別しない）。None なら既定のデバイス。
pub fn find(dir: Direction, name: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if let Some(want) = name.filter(|n| !n.trim().is_empty()) {
        let want_l = want.to_lowercase();
        let mut devices = match dir {
            Direction::Input => host.input_devices()?,
            Direction::Output => host.output_devices()?,
        };
        if let Some(d) = devices.find(|d| d.name().is_ok_and(|n| n.to_lowercase().contains(&want_l))) {
            return Ok(d);
        }
        tracing::warn!("{dir:?} デバイス {want:?} が見つからないので既定のデバイスを使う");
    }
    let d = match dir {
        Direction::Input => host.default_input_device(),
        Direction::Output => host.default_output_device(),
    };
    d.ok_or_else(|| anyhow!("{dir:?} の既定のデバイスが無い"))
}
