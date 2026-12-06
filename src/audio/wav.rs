//! モノラル 16 bit PCM の WAV の読み書き。

use anyhow::{Result, bail};
use std::path::Path;

/// 16 bit PCM の最大値
const PCM16_MAX: f32 = 32767.0;
/// RIFF ヘッダの長さ（fmt と data のヘッダを含む）
const HEADER_LEN: usize = 44;

/// samples（[-1, 1] の f32、範囲外は切る）を 16 bit PCM の WAV にしたバイト列
pub fn encode_mono16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let data_len = u32::try_from(samples.len() * 2)
        .ok()
        .filter(|n| n.checked_add(36).is_some())
        .ok_or_else(|| anyhow::anyhow!("WAV が長すぎる（4GB を超える）"))?;
    let mut out = Vec::with_capacity(HEADER_LEN + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for x in samples {
        out.extend_from_slice(&((x.clamp(-1.0, 1.0) * PCM16_MAX) as i16).to_le_bytes());
    }
    Ok(out)
}

pub fn write_mono16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    std::fs::write(path, encode_mono16(samples, sample_rate)?)?;
    Ok(())
}

/// RIFF の中のチャンク（名前, 中身）。最初の 12 バイト（RIFF・長さ・WAVE）より後を順にたどる。
fn chunks(bytes: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut pos = 12;
    std::iter::from_fn(move || {
        let head = bytes.get(pos..pos + 8)?;
        let len = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
        let body = bytes.get(pos + 8..(pos + 8).checked_add(len)?)?;
        // チャンクは 2 バイト境界に揃う
        pos += 8 + len + (len & 1);
        Some((&head[..4], body))
    })
}

/// モノラル・16 bit PCM の WAV を読む（fmt と data 以外のチャンクは読み飛ばす）。戻り値は (samples, sample_rate)。
pub fn decode_mono16(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("WAV（RIFF/WAVE）ではない");
    }
    let fmt = chunks(bytes).find(|(id, _)| *id == b"fmt ").map(|(_, b)| b);
    let data = chunks(bytes).find(|(id, _)| *id == b"data").map(|(_, b)| b);
    let (Some(fmt), Some(data)) = (fmt, data) else { bail!("WAV に fmt か data のチャンクが無い") };
    if fmt.len() < 16 {
        bail!("WAV の fmt チャンクが短い");
    }
    let u16_at = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
    if u16_at(0) != 1 || u16_at(2) != 1 || u16_at(14) != 16 {
        bail!("モノラル 16 bit PCM の WAV ではない（形式 {} / {} ch / {} bit）", u16_at(0), u16_at(2), u16_at(14));
    }
    let sample_rate = u32::from_le_bytes(fmt[4..8].try_into()?);
    let samples = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b) as f32 / PCM16_MAX)
        .collect();
    Ok((samples, sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_other_chunks() -> Result<()> {
        // fmt と data の間に LIST チャンク（奇数長なので 1 バイトの詰め物つき）を挟む
        let plain = encode_mono16(&[0.25, -0.25], 16_000)?;
        let mut b = plain[..36].to_vec();
        b.extend_from_slice(b"LIST");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&[b'a', b'b', b'c', 0]);
        b.extend_from_slice(&plain[36..]);
        let (s, sr) = decode_mono16(&b)?;
        assert_eq!((s.len(), sr), (2, 16_000));
        assert!((s[0] - 0.25).abs() < 1e-4);
        assert!(decode_mono16(b"RIFF....WAVE").is_err());
        Ok(())
    }

    #[test]
    fn round_trip() -> Result<()> {
        let s = [0.0f32, 0.5, -0.5, 1.0, -1.0, 2.0];
        let (back, sr) = decode_mono16(&encode_mono16(&s, 48_000)?)?;
        assert_eq!(sr, 48_000);
        for (a, b) in s.iter().zip(&back) {
            assert!((a.clamp(-1.0, 1.0) - b).abs() < 1e-4);
        }
        Ok(())
    }
}
