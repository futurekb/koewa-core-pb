//! 声紋（#120）。AI が黙っている間のユーザのターンから自動で作り、更新し続ける。
//! ターンごとのベクトルを溜め、その平均を声紋にする。声紋ができてからは、合わないターン（配信の声など）は入れない。
//! ターンのベクトルは保存のフォルダの voiceprint.json に残し、次に起動したときも使う。
//! 登録と保存は自分のスレッドで行う（読み上げを始めるまでの時間に足さない）。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::{Deserialize, Serialize};

use super::embed::{Embed, Embedder, dot, normalize};
use super::fbank::SAMPLE_RATE;

pub const FILE_NAME: &str = "voiceprint.json";
/// モデルが変わったら、昔のベクトルは使えない
const MODEL_ID: &str = "wespeaker-voxceleb-resnet34-LM";
/// この大きさ（dBFS）を超える 20 ms を声とみなす（spikes/speaker と同じ）
const VOICED_DB: f64 = -45.0;
const FRAME_SEC: f64 = 0.02;
/// これより声の短いターンは使わない（短いとベクトルがぶれる）
const MIN_TURN_SEC: f64 = 1.0;
/// 声紋を作るのに要るターンの数
pub const MIN_CLIPS: usize = 5;
/// 溜めるターンの数（古いものから捨てる。声やマイクが変わっても追いつく）
const MAX_CLIPS: usize = 30;
/// 声紋とこれ以上似たターンだけを入れる（1 秒以上のターンの本人の声はおよそ +0.5 以上だった）
const ACCEPT_MIN: f32 = 0.35;
/// 続けてこれだけのターンが合わなければ、声紋がユーザのものでない（作り始めに他人の声が多く混じった）とみなして作り直す
const RESET_AFTER_REJECTS: usize = 8;

/// 20 ms ごとに、VOICED_DB を超えた所だけをつなぐ
pub fn voiced_only(x: &[f32], rate: u32) -> Vec<f32> {
    let n = ((f64::from(rate) * FRAME_SEC) as usize).max(1);
    x.chunks_exact(n)
        .filter(|f| {
            let p = f.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n as f64;
            10.0 * (p + 1e-12).log10() > VOICED_DB
        })
        .flatten()
        .copied()
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Added {
    /// 入れた（声紋ができていれば、そのときの一致）
    Kept { score: Option<f32> },
    /// 声紋と合わない
    Rejected { score: f32 },
    /// 続けて合わなかったので、声紋を捨ててこのターンから作り直した（捨てる前のファイルは残す）
    Reset { score: f32 },
}

#[derive(Default, Serialize, Deserialize)]
pub struct Enrollment {
    model: String,
    clips: Vec<Vec<f32>>,
    #[serde(skip)]
    print: Option<Vec<f32>>,
    /// 続けて合わなかったターンの数
    #[serde(skip)]
    rejected_in_row: usize,
}

impl Enrollment {
    pub fn print(&self) -> Option<&[f32]> {
        self.print.as_deref()
    }
    pub fn len(&self) -> usize {
        self.clips.len()
    }
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    pub fn add(&mut self, e: Vec<f32>) -> Added {
        let score = self.print.as_deref().map(|p| dot(p, &e));
        if let Some(s) = score.filter(|s| *s < ACCEPT_MIN) {
            self.rejected_in_row += 1;
            if self.rejected_in_row < RESET_AFTER_REJECTS {
                return Added::Rejected { score: s };
            }
            self.clips.clear();
            self.clips.push(e);
            self.rejected_in_row = 0;
            self.recompute();
            return Added::Reset { score: s };
        }
        self.rejected_in_row = 0;
        self.clips.push(e);
        if self.clips.len() > MAX_CLIPS {
            self.clips.remove(0);
        }
        self.recompute();
        Added::Kept { score }
    }

    /// 平均から外れたターン（作り始めに混じった他人の声）を除いて、もう一度平均する
    fn recompute(&mut self) {
        self.print = None;
        if self.clips.len() < MIN_CLIPS {
            return;
        }
        let all = mean(self.clips.iter());
        let kept: Vec<&Vec<f32>> = self.clips.iter().filter(|c| dot(c, &all) >= ACCEPT_MIN).collect();
        if kept.len() >= MIN_CLIPS {
            self.print = Some(mean(kept.into_iter()));
        }
    }

    /// 読めないファイル・別のモデルのファイルは、名前を変えて残し、空から作る
    pub fn load(path: &Path) -> Result<Self> {
        let fresh = || Self { model: MODEL_ID.into(), ..Self::default() };
        if !path.exists() {
            return Ok(fresh());
        }
        let text = std::fs::read_to_string(path).with_context(|| format!("{} を読めない", path.display()))?;
        let mut e: Self = match serde_json::from_str(&text) {
            Ok(e) => e,
            Err(err) => {
                let kept = set_aside(path, "bad")?;
                tracing::error!("声紋: {} を読めないので {} に残して作り直す: {err}", path.display(), kept.display());
                return Ok(fresh());
            }
        };
        if e.model != MODEL_ID {
            let kept = set_aside(path, "bak")?;
            tracing::warn!("声紋: 別のモデル（{}）のものなので {} に残して作り直す", e.model, kept.display());
            return Ok(fresh());
        }
        e.recompute();
        Ok(e)
    }

    /// 書きかけで落ちても前のものが残るように、別の名前に書いてから置き換える
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("{} を作れない", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string(self)?).with_context(|| format!("{} に書けない", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("{} に置き換えられない", path.display()))?;
        Ok(())
    }
}

/// 声紋のファイルを「名前.日時.tag」に移す（消さずに残す）
pub fn set_aside(path: &Path, tag: &str) -> Result<PathBuf> {
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
    let to = path.with_extension(format!("json.{stamp}.{tag}"));
    std::fs::rename(path, &to).with_context(|| format!("{} を {} に移せない", path.display(), to.display()))?;
    Ok(to)
}

fn mean<'a>(clips: impl Iterator<Item = &'a Vec<f32>>) -> Vec<f32> {
    let mut sum: Vec<f32> = Vec::new();
    for c in clips {
        if sum.is_empty() {
            sum = vec![0.0; c.len()];
        }
        sum.iter_mut().zip(c).for_each(|(s, v)| *s += v);
    }
    normalize(&sum)
}

/// 登録のスレッド。声紋は shared で読む
pub struct Enroller {
    tx: Sender<Vec<f32>>,
    /// スレッドが止まったことを一度だけ伝える
    warned: AtomicBool,
    pub shared: Arc<RwLock<Option<Vec<f32>>>>,
}

impl Enroller {
    /// 声紋のファイルを読み、登録のスレッドを始める（モデルはスレッドの中で読む）
    pub fn spawn(model: PathBuf, file: PathBuf) -> Result<Self> {
        let enrollment = Enrollment::load(&file)?;
        match enrollment.print() {
            Some(_) => tracing::info!("声紋: ターン {} 個から作ったものを読んだ", enrollment.len()),
            None => tracing::info!("声紋: まだ無い（AI が黙っている間のターン {MIN_CLIPS} 個で作る。いまは {} 個）", enrollment.len()),
        }
        let shared = Arc::new(RwLock::new(enrollment.print().map(<[f32]>::to_vec)));
        let (tx, rx) = unbounded();
        let s = shared.clone();
        std::thread::Builder::new().name("voiceprint".into()).spawn(move || run(&model, &file, enrollment, &rx, &s))?;
        Ok(Self { tx, warned: AtomicBool::new(false), shared })
    }

    /// 本人のものらしいターンの音（16 kHz）を渡す
    pub fn offer(&self, audio: Vec<f32>) {
        // 送れないのはスレッドが止まったとき（声紋は今のまま続ける）
        if self.tx.send(audio).is_err() && !self.warned.swap(true, Ordering::Relaxed) {
            tracing::warn!("声紋: 登録のスレッドが止まっている");
        }
    }

    pub fn print(&self) -> Option<Vec<f32>> {
        self.shared.read().ok().and_then(|p| p.clone())
    }
}

fn run(model: &Path, file: &Path, mut enrollment: Enrollment, rx: &Receiver<Vec<f32>>, shared: &RwLock<Option<Vec<f32>>>) {
    let mut emb = match Embedder::load(model) {
        Ok(e) => e,
        Err(err) => {
            tracing::error!("声紋: 登録のモデルを読めない（登録しない）: {err:#}");
            return;
        }
    };
    for audio in rx {
        if let Err(err) = enroll_one(&mut emb, &mut enrollment, &audio, file, shared) {
            tracing::error!("声紋: 登録できない: {err:#}");
        }
    }
}

fn enroll_one(emb: &mut dyn Embed, enrollment: &mut Enrollment, audio: &[f32], file: &Path, shared: &RwLock<Option<Vec<f32>>>) -> Result<()> {
    let voiced = voiced_only(audio, SAMPLE_RATE as u32);
    let sec = voiced.len() as f64 / SAMPLE_RATE as f64;
    if sec < MIN_TURN_SEC {
        tracing::debug!("声紋: 声が {sec:.1} 秒だけなので使わない");
        return Ok(());
    }
    let had = enrollment.print().is_some();
    match enrollment.add(emb.embed(&voiced)?) {
        Added::Rejected { score } => {
            tracing::info!("声紋: 声 {sec:.1} 秒のターンは合わないので入れない（一致 {score:+.2}・しきい値 {ACCEPT_MIN:+.2}）");
            return Ok(());
        }
        Added::Reset { score } => {
            let kept = if file.exists() { set_aside(file, "bak")?.display().to_string() } else { "無し".into() };
            tracing::warn!("声紋: {RESET_AFTER_REJECTS} ターン続けて合わない（今回 {score:+.2}）ので、このターンから作り直す（前の声紋: {kept}）");
        }
        Added::Kept { score } => {
            let s = score.map_or("声紋はまだ無い".into(), |s| format!("一致 {s:+.2}"));
            tracing::info!("声紋: 声 {sec:.1} 秒のターンを入れた（{s}・{} 個）", enrollment.len());
        }
    }
    if !had && enrollment.print().is_some() {
        tracing::info!("声紋: できた（ここから、スピーカーでの割り込みは声紋で確かめる）");
    }
    if let Ok(mut p) = shared.write() {
        *p = enrollment.print().map(<[f32]>::to_vec);
    }
    enrollment.save(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(a: f32) -> Vec<f32> {
        vec![a.cos(), a.sin()]
    }

    #[test]
    fn makes_a_print_after_enough_turns_and_rejects_strangers() {
        let mut e = Enrollment::default();
        for i in 0..MIN_CLIPS - 1 {
            assert_eq!(e.add(unit(i as f32 * 0.05)), Added::Kept { score: None });
            assert!(e.print().is_none());
        }
        e.add(unit(0.1));
        assert!(e.print().is_some());
        // 直角（一致 0）のベクトルは入れない
        assert!(matches!(e.add(unit(std::f32::consts::FRAC_PI_2)), Added::Rejected { .. }));
        assert_eq!(e.len(), MIN_CLIPS);
    }

    #[test]
    fn a_stranger_in_the_first_turns_is_left_out_of_the_print() {
        let mut e = Enrollment::default();
        e.add(unit(std::f32::consts::PI * 0.75)); // 他人
        for _ in 0..MIN_CLIPS {
            e.add(unit(0.0));
        }
        let p = e.print().unwrap();
        assert!((p[0] - 1.0).abs() < 1e-5, "{p:?}");
    }

    #[test]
    fn keeps_only_the_latest_turns_and_round_trips() -> Result<()> {
        let mut e = Enrollment { model: MODEL_ID.into(), ..Enrollment::default() };
        for _ in 0..MAX_CLIPS + 3 {
            e.add(unit(0.0));
        }
        assert_eq!(e.len(), MAX_CLIPS);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(FILE_NAME);
        e.save(&path)?;
        let back = Enrollment::load(&path)?;
        assert_eq!(back.len(), MAX_CLIPS);
        assert!(back.print().is_some());
        Ok(())
    }

    #[test]
    fn rebuilds_after_a_run_of_mismatched_turns() {
        let mut e = Enrollment::default();
        for _ in 0..MIN_CLIPS {
            e.add(unit(0.0));
        }
        let other = std::f32::consts::FRAC_PI_2;
        for _ in 0..RESET_AFTER_REJECTS - 1 {
            assert!(matches!(e.add(unit(other)), Added::Rejected { .. }));
        }
        assert!(matches!(e.add(unit(other)), Added::Reset { .. }));
        assert_eq!(e.len(), 1);
        assert!(e.print().is_none());
    }

    #[test]
    fn a_broken_file_is_set_aside_and_enrollment_starts_over() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(FILE_NAME);
        std::fs::write(&path, "{ broken")?;
        let e = Enrollment::load(&path)?;
        assert!(e.is_empty() && !path.exists());
        let kept: Vec<_> = std::fs::read_dir(dir.path())?.flatten().map(|f| f.file_name().to_string_lossy().into_owned()).collect();
        assert!(kept.len() == 1 && kept[0].ends_with(".bad"), "{kept:?}");
        Ok(())
    }

    #[test]
    fn voiced_only_drops_quiet_frames() {
        let mut x = vec![0.0f32; 320];
        x.extend(std::iter::repeat_n(0.1f32, 320));
        assert_eq!(voiced_only(&x, 16_000).len(), 320);
    }
}
