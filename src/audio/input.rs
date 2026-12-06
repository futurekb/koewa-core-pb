//! マイクからの入力。デバイスのレート・チャネル数のまま受け、モノラルにして、文字起こし用のレート（16 kHz）に変換して渡す。
//! cpal のコールバックは音声のスレッドで動くので、そこではモノラルにしてチャネルに送るだけにし、変換は受け取る側で行う。
//! cpal::Stream は作ったスレッドから動かせないので、MicStream もそのスレッドで使う。

use super::devices::{Direction, find};
use super::resample::StreamResampler;
use anyhow::{Result, bail};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// 文字起こしに渡すレート（Whisper と koewa-suite のマイクの既定）
pub const STT_SAMPLE_RATE: u32 = 16_000;
/// コールバックから受け取る側へ溜めておけるかたまりの数（1 つ 10 ms ほど。数秒ぶん）
const CHANNEL_CAPACITY: usize = 512;

pub struct MicStream {
    _stream: cpal::Stream,
    rx: Receiver<Vec<f32>>,
    resampler: StreamResampler,
    /// 受け取る側が遅れて捨てたかたまりの数
    dropped: Arc<AtomicU64>,
    /// デバイスが報告する入力の遅延（録った時刻からコールバックまで、µs）。報告が無ければ 0
    latency_us: Arc<AtomicU64>,
    /// ストリームのエラー（デバイスが外れたなど）。立っていたら read がエラーを返す
    failed: Arc<Mutex<Option<String>>>,
    pub device_name: String,
    pub device_rate: u32,
}

impl MicStream {
    /// name: デバイスの名前の一部（None なら既定）。開いたらすぐ録り始める。
    pub fn open(name: Option<&str>) -> Result<Self> {
        let device = find(Direction::Input, name)?;
        let device_name = device.name().unwrap_or_else(|_| "?".into());
        let cfg = device.default_input_config()?;
        let (rate, channels, format) = (cfg.sample_rate().0, cfg.channels() as usize, cfg.sample_format());
        let config: cpal::StreamConfig = cfg.into();
        let (tx, rx) = crossbeam_channel::bounded(CHANNEL_CAPACITY);
        let dropped = Arc::new(AtomicU64::new(0));
        let latency_us = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(Mutex::new(None));
        if channels == 0 {
            bail!("マイク {device_name} のチャネル数が 0");
        }
        let st = (dropped.clone(), latency_us.clone(), failed.clone());
        let stream = match format {
            SampleFormat::F32 => build::<f32>(&device, &config, channels, tx, st)?,
            SampleFormat::I16 => build::<i16>(&device, &config, channels, tx, st)?,
            SampleFormat::U16 => build::<u16>(&device, &config, channels, tx, st)?,
            SampleFormat::I32 => build::<i32>(&device, &config, channels, tx, st)?,
            f => bail!("マイクの形式 {f:?} は未対応"),
        };
        stream.play()?;
        tracing::info!("マイク: {device_name}（{rate} Hz・{channels} ch・{format:?}）");
        Ok(Self {
            _stream: stream,
            rx,
            resampler: StreamResampler::new(rate, STT_SAMPLE_RATE)?,
            dropped,
            latency_us,
            failed,
            device_name,
            device_rate: rate,
        })
    }

    /// 16 kHz・モノラルのかたまりを 1 つ待って返す。timeout までに来なければ空。
    pub fn read(&mut self, timeout: Duration) -> Result<Vec<f32>> {
        if let Some(e) = self.failed.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            bail!("マイクのストリームが止まった: {e}");
        }
        let mut out = Vec::new();
        match self.rx.recv_timeout(timeout) {
            Ok(chunk) => self.resampler.push(&chunk, &mut out)?,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("マイクのストリームが止まった"),
        }
        // 溜まっている分もまとめて
        while let Ok(chunk) = self.rx.try_recv() {
            self.resampler.push(&chunk, &mut out)?;
        }
        Ok(out)
    }

    pub fn dropped_chunks(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// デバイスが報告する入力の遅延（最後のコールバックの値）
    pub fn reported_latency(&self) -> Duration {
        Duration::from_micros(self.latency_us.load(Ordering::Relaxed))
    }
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    tx: Sender<Vec<f32>>,
    (dropped, latency_us, failed): (Arc<AtomicU64>, Arc<AtomicU64>, Arc<Mutex<Option<String>>>),
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], info: &cpal::InputCallbackInfo| {
            let ts = info.timestamp();
            if let Some(d) = ts.callback.duration_since(&ts.capture) {
                latency_us.store(d.as_micros() as u64, Ordering::Relaxed);
            }
            let mono: Vec<f32> = data
                .chunks(channels)
                .map(|f| f.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32)
                .collect();
            if let Err(TrySendError::Full(_)) = tx.try_send(mono) {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        },
        move |e| {
            tracing::error!("マイクのストリームのエラー: {e}");
            *failed.lock().unwrap_or_else(|p| p.into_inner()) = Some(e.to_string());
        },
        None,
    )?;
    Ok(stream)
}
