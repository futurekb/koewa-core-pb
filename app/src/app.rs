//! 会話の画面。上に状態・開始と停止・選ぶもの、下に会話の記録（あなた・AI・捨てた文字起こし・時間の内訳）。
//! 会話は別のスレッドで動かし（koewa_core::conversation::talk::run）、出来事はチャンネルで受けて描く。

use crate::prefs::Prefs;
use crossbeam_channel::{Receiver, Sender};
use eframe::egui::{self, Color32, RichText};
use koewa_core::audio::devices::{self, Direction};
use koewa_core::audio::output::{MAX_VOLUME, Volume};
use koewa_core::config::Config;
use koewa_core::conversation::talk::{self, TalkEvent};
use koewa_core::tts::voice::list_voices;
use koewa_core::turn::manager::TurnState;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// 動いている間、画面を描き直す間隔
const REPAINT_EVERY: Duration = Duration::from_millis(100);
/// 会話の記録に残す行の数
const LOG_KEPT: usize = 500;
const COLOR_USER: Color32 = Color32::from_rgb(0x2b, 0x6c, 0xb0);
const COLOR_AI: Color32 = Color32::from_rgb(0x2f, 0x85, 0x5a);
const COLOR_DIM: Color32 = Color32::from_rgb(0x8a, 0x8a, 0x8a);
const COLOR_WARN: Color32 = Color32::from_rgb(0xc0, 0x56, 0x21);

enum UiEvent {
    Talk(TalkEvent),
    /// 会話が終わった（エラーなら中身）
    Ended(Option<String>),
}

/// 会話の出来事を koewa.log にも残す（画面を閉じたあとで振り返れるように。状態の変化は多いので debug）
fn log_event(ev: &UiEvent) {
    match ev {
        UiEvent::Talk(TalkEvent::State(s)) => tracing::debug!("状態: {s:?}"),
        UiEvent::Talk(TalkEvent::Ready { gpu_mib }) => tracing::info!("準備できた（GPU {gpu_mib:?} MiB）"),
        UiEvent::Talk(TalkEvent::User(t)) => tracing::info!("あなた: {t}"),
        UiEvent::Talk(TalkEvent::Reply(t)) => tracing::info!("AI: {t}"),
        UiEvent::Talk(TalkEvent::Dropped { text, reason }) => tracing::info!("捨てた: {text:?}（{reason}）"),
        UiEvent::Talk(TalkEvent::Interrupted { heard }) => tracing::info!("遮られた（聞こえたところまで: {heard:?}）"),
        UiEvent::Talk(TalkEvent::Timing(t)) => tracing::info!("時間: {t}"),
        UiEvent::Talk(TalkEvent::Info(t)) => tracing::info!("{t}"),
        UiEvent::Talk(TalkEvent::Warning(t)) => tracing::warn!("{t}"),
        UiEvent::Ended(Some(e)) => tracing::error!("会話が止まった: {e}"),
        UiEvent::Ended(None) => tracing::info!("会話を止めた"),
    }
}

enum Entry {
    User(String),
    Ai(String),
    Dropped { text: String, reason: String },
    Interrupted(String),
    Timing(String),
    Warning(String),
    System(String),
}

struct Running {
    stop: Arc<AtomicBool>,
    rx: Receiver<UiEvent>,
    handle: Option<std::thread::JoinHandle<()>>,
    started: Instant,
    ready: bool,
}

pub struct KoewaApp {
    config_path: PathBuf,
    config: Result<Config, String>,
    device: String,
    prefs_path: PathBuf,
    prefs: Prefs,
    mics: Vec<String>,
    speakers: Vec<String>,
    voices: Vec<PathBuf>,
    running: Option<Running>,
    /// デバイスの一覧（裏のスレッドで取る。WASAPI の列挙は Bluetooth があると遅い）
    device_lists: Option<Receiver<(Vec<String>, Vec<String>)>>,
    state: Option<TurnState>,
    gpu_mib: Option<usize>,
    log: Vec<Entry>,
    font_note: String,
    /// koewa.exe を作った日時（dist を入れ替えたか見分ける）
    built: String,
    /// AI の声の音量（会話のスレッドと共有。動いている間に変えても効く）
    volume: Volume,
}

impl KoewaApp {
    pub fn new(cc: &eframe::CreationContext<'_>, config_path: PathBuf, device: String) -> Self {
        let font_note = match crate::fonts::install(&cc.egui_ctx) {
            Ok(f) => {
                tracing::info!("フォント: {}（{} の {} 番目）", f.family, f.path.display(), f.index);
                format!("フォント: {}", f.family)
            }
            Err(e) => {
                tracing::error!("日本語のフォントを読めない: {e:#}");
                format!("日本語のフォントを読めない: {e:#}")
            }
        };
        let config = Config::load(&config_path).map_err(|e| format!("{e:#}"));
        let prefs_path = Prefs::path_next_to(&config_path);
        let prefs = Prefs::load(&prefs_path).unwrap_or_else(|e| {
            tracing::warn!("{e:#}");
            Prefs::default()
        });
        let (dtx, drx) = crossbeam_channel::bounded(1);
        let ctx = cc.egui_ctx.clone();
        let spawned = std::thread::Builder::new().name("devices".into()).spawn(move || {
            let list = |d: Direction| {
                devices::list(d).unwrap_or_else(|e| {
                    tracing::warn!("{d:?} のデバイスの一覧を取れない: {e:#}");
                    Vec::new()
                })
            };
            if dtx.send((list(Direction::Input), list(Direction::Output))).is_err() {
                tracing::debug!("画面がもう無い");
            }
            ctx.request_repaint();
        });
        if let Err(e) = &spawned {
            tracing::warn!("デバイスの一覧を取るスレッドを作れない: {e}");
        }
        let voices = match &config {
            Ok(c) => c.models.voice.parent().map_or_else(Vec::new, |d| {
                list_voices(d).unwrap_or_else(|e| {
                    tracing::warn!("声の一覧を取れない（{}）: {e:#}", d.display());
                    Vec::new()
                })
            }),
            Err(_) => Vec::new(),
        };
        let volume = Volume::new(prefs.volume.unwrap_or(MAX_VOLUME));
        let mut app = Self {
            config_path,
            config,
            device,
            prefs_path,
            prefs,
            mics: Vec::new(),
            speakers: Vec::new(),
            voices,
            running: None,
            device_lists: spawned.ok().map(|_| drx),
            state: None,
            gpu_mib: None,
            log: Vec::new(),
            font_note,
            built: built_at(),
            volume,
        };
        if let Err(e) = &app.config {
            app.push(Entry::Warning(format!("設定ファイルを読めない（koewa.example.toml を koewa.toml にコピーしてパスを書く）: {e}")));
        }
        // 前に選んだ声が、もう一覧に無い（フォルダを動かしたなど）
        if let Some(v) = app.prefs.voice.clone()
            && !app.voices.contains(&v)
        {
            app.push(Entry::Warning(format!("前に選んだ声が見つからないので、設定ファイルの声を使う: {}", v.display())));
            app.prefs.voice = None;
        }
        app
    }

    /// デバイスの一覧が届いていれば受け取る。前に選んだデバイスが無ければ知らせる（Bluetooth の待機中など。選んだものは残す）
    fn receive_devices(&mut self) {
        let Some(rx) = &self.device_lists else { return };
        let Ok((mics, speakers)) = rx.try_recv() else { return };
        self.device_lists = None;
        self.mics = mics;
        self.speakers = speakers;
        let missing: Vec<String> = [(&self.prefs.mic, &self.mics, "マイク"), (&self.prefs.speaker, &self.speakers, "スピーカー")]
            .into_iter()
            .filter_map(|(sel, list, what)| sel.as_ref().filter(|s| !list.iter().any(|d| d.contains(s.as_str()))).map(|s| format!("{what}「{s}」")))
            .collect();
        for m in missing {
            self.push(Entry::Warning(format!("{m} が今は見つからない（つながっていないか、待機中）")));
        }
    }

    fn push(&mut self, e: Entry) {
        self.log.push(e);
        let n = self.log.len();
        if n > LOG_KEPT {
            self.log.drain(..n - LOG_KEPT);
        }
    }

    /// 画面で選んだものを設定に重ねる
    fn effective_config(&self) -> Option<Config> {
        let mut c = self.config.as_ref().ok()?.clone();
        if let Some(m) = &self.prefs.mic {
            c.audio.mic = Some(m.clone());
        }
        if let Some(s) = &self.prefs.speaker {
            c.audio.speaker = Some(s.clone());
        }
        if let Some(v) = &self.prefs.voice {
            c.models.voice = v.clone();
        }
        if let Some(b) = self.prefs.barge_in {
            c.talk.barge_in = b;
        }
        if let Some(d) = self.prefs.duck {
            c.talk.duck = d;
        }
        Some(c)
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(cfg) = self.effective_config() else { return };
        if let Err(e) = self.prefs.save(&self.prefs_path) {
            self.push(Entry::Warning(format!("選んだものを保存できない: {e:#}")));
        }
        let (tx, rx): (Sender<UiEvent>, Receiver<UiEvent>) = crossbeam_channel::unbounded();
        let stop = Arc::new(AtomicBool::new(false));
        let (stop2, device, ctx2, volume) = (stop.clone(), self.device.clone(), ctx.clone(), self.volume.clone());
        let handle = std::thread::Builder::new().name("talk".into()).spawn(move || {
            let send = |e: UiEvent| {
                // 画面が閉じたあとは受け取る側が無い
                if tx.send(e).is_err() {
                    tracing::debug!("画面がもう無い");
                }
                ctx2.request_repaint();
            };
            let r = talk::run(&cfg, &device, stop2, volume, &mut |ev| send(UiEvent::Talk(ev)));
            if let Err(e) = &r {
                tracing::error!("会話が止まった: {e:#}");
            }
            send(UiEvent::Ended(r.err().map(|e| format!("{e:#}"))));
        });
        match handle {
            Ok(h) => {
                self.push(Entry::System("準備しています（llama-server と Whisper・TTS の読み込みに 20〜30 秒かかります）".into()));
                self.running = Some(Running { stop, rx, handle: Some(h), started: Instant::now(), ready: false });
            }
            Err(e) => self.push(Entry::Warning(format!("会話を始められない: {e}"))),
        }
    }

    fn stop(&mut self) {
        if let Some(r) = &self.running {
            r.stop.store(true, Ordering::Relaxed);
        }
    }

    fn drain(&mut self) {
        let Some(r) = &mut self.running else { return };
        let events: Vec<UiEvent> = r.rx.try_iter().collect();
        for ev in events {
            log_event(&ev);
            match ev {
                UiEvent::Talk(TalkEvent::Ready { gpu_mib }) => {
                    if let Some(r) = &mut self.running {
                        r.ready = true;
                    }
                    self.gpu_mib = gpu_mib;
                    self.push(Entry::System("準備できました。話しかけてください".into()));
                }
                UiEvent::Talk(TalkEvent::State(s)) => self.state = Some(s),
                UiEvent::Talk(TalkEvent::User(t)) => self.push(Entry::User(t)),
                UiEvent::Talk(TalkEvent::Reply(t)) => self.push(Entry::Ai(t)),
                UiEvent::Talk(TalkEvent::Dropped { text, reason }) => self.push(Entry::Dropped { text, reason }),
                UiEvent::Talk(TalkEvent::Interrupted { heard }) => self.push(Entry::Interrupted(heard)),
                UiEvent::Talk(TalkEvent::Timing(t)) => self.push(Entry::Timing(t)),
                UiEvent::Talk(TalkEvent::Info(i)) => self.push(Entry::System(i)),
                UiEvent::Talk(TalkEvent::Warning(w)) => self.push(Entry::Warning(w)),
                UiEvent::Ended(err) => {
                    if let Some(mut r) = self.running.take()
                        && let Some(h) = r.handle.take()
                        && h.join().is_err()
                    {
                        tracing::error!("会話のスレッドが panic した");
                    }
                    self.state = None;
                    self.gpu_mib = None;
                    match err {
                        Some(e) => self.push(Entry::Warning(format!("会話が止まった: {e}"))),
                        None => self.push(Entry::System("止めました".into())),
                    }
                }
            }
        }
    }

    fn status_text(&self) -> (String, Color32) {
        match (&self.running, self.state) {
            (None, _) => ("停止中".into(), COLOR_DIM),
            (Some(r), _) if !r.ready => (format!("準備中… {:.0} 秒", r.started.elapsed().as_secs_f64()), COLOR_WARN),
            (Some(_), Some(TurnState::Listening | TurnState::Holding)) => ("聞いています".into(), COLOR_USER),
            (Some(_), Some(TurnState::Committed | TurnState::Thinking)) => ("考えています".into(), COLOR_WARN),
            (Some(_), Some(TurnState::Speaking)) => ("話しています".into(), COLOR_AI),
            (Some(_), _) => ("待っています".into(), COLOR_DIM),
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.heading("Koewa");
            let (text, color) = self.status_text();
            ui.label(RichText::new(format!("● {text}")).color(color).strong());
            if let Some(m) = self.gpu_mib {
                ui.label(RichText::new(format!("GPU {m} MiB")).color(COLOR_DIM));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.running.is_some() {
                    if ui.button("停止").clicked() {
                        self.stop();
                    }
                } else if ui.add_enabled(self.config.is_ok(), egui::Button::new("開始")).clicked() {
                    self.start(ctx);
                }
                self.volume_slider(ui);
            });
        });
        let idle = self.running.is_none();
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal_wrapped(|ui| {
                combo(ui, "マイク", &mut self.prefs.mic, &self.mics);
                combo(ui, "スピーカー", &mut self.prefs.speaker, &self.speakers);
                let names: Vec<String> = self.voices.iter().map(|p| voice_name(p)).collect();
                let mut sel = self.prefs.voice.as_ref().map(|p| voice_name(p));
                if combo(ui, "声", &mut sel, &names) {
                    self.prefs.voice = sel.and_then(|n| self.voices.iter().find(|p| voice_name(p) == n).cloned());
                }
                let mut barge = self.prefs.barge_in.unwrap_or_else(|| self.config.as_ref().map(|c| c.talk.barge_in).unwrap_or(true));
                if ui.checkbox(&mut barge, "読み上げ中に話したら止める").changed() {
                    self.prefs.barge_in = Some(barge);
                }
                let mut duck = self.prefs.duck.unwrap_or_else(|| self.config.as_ref().map(|c| c.talk.duck).unwrap_or(false));
                let r = ui.add_enabled(barge, egui::Checkbox::new(&mut duck, "そのとき先に声を絞る"));
                if r.on_hover_text("割り込みかもしれない音が入ったら、確かめる間 AI の声を小さくする。スピーカーでは AI 自身の声でも絞ってしまい、声の大きさが揺れる（ヘッドホン向け）").changed() {
                    self.prefs.duck = Some(duck);
                }
            });
        });
    }

    /// AI の声の音量。会話の途中でも変えられる（デバイスの選択と違い、止めなくてよい）
    fn volume_slider(&mut self, ui: &mut egui::Ui) {
        let mut v = self.volume.get();
        let slider = egui::Slider::new(&mut v, 0.0..=MAX_VOLUME).show_value(false);
        let r = ui.add(slider).on_hover_text("AI の声（相づちも）の大きさ。会話の途中でも変えられます");
        if r.changed() {
            self.volume.set(v);
            self.prefs.volume = Some(self.volume.get());
        }
        // 離したときに残す（落ちても次に開いたとき同じ大きさで始まるように）
        // キーボード・クリックで変えたときは、変わったその場で残す
        let done = r.drag_stopped() || (r.changed() && !r.dragged());
        if done && let Err(e) = self.prefs.save(&self.prefs_path) {
            tracing::warn!("音量を保存できない: {e:#}");
        }
        ui.label(format!("音量 {:.0}%", v * 100.0));
    }

    fn history(&self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
            for e in &self.log {
                match e {
                    Entry::User(t) => {
                        ui.label(RichText::new("あなた").color(COLOR_USER).strong());
                        ui.label(RichText::new(t).size(17.0));
                    }
                    Entry::Ai(t) => {
                        ui.label(RichText::new("AI").color(COLOR_AI).strong());
                        ui.label(RichText::new(t).size(17.0));
                    }
                    Entry::Dropped { text, reason } => {
                        ui.label(RichText::new(format!("（聞き取りを捨てた: {text}・{reason}）")).color(COLOR_DIM).small());
                    }
                    Entry::Interrupted(h) => {
                        ui.label(RichText::new(format!("（遮られた。聞こえたところまで: {h}）")).color(COLOR_DIM).small());
                    }
                    Entry::Timing(t) => {
                        ui.label(RichText::new(t).color(COLOR_DIM).small());
                    }
                    Entry::Warning(w) => {
                        ui.label(RichText::new(w).color(COLOR_WARN));
                    }
                    Entry::System(s) => {
                        ui.label(RichText::new(s).color(COLOR_DIM));
                    }
                }
                ui.add_space(4.0);
            }
        });
    }
}

/// 名前を選ぶ（None は既定）。変わったら true
fn combo(ui: &mut egui::Ui, label: &str, value: &mut Option<String>, items: &[String]) -> bool {
    let mut changed = false;
    ui.label(label);
    egui::ComboBox::from_id_salt(label).selected_text(value.clone().unwrap_or_else(|| "（設定ファイルのとおり）".into())).show_ui(ui, |ui| {
        changed |= ui.selectable_value(value, None, "（設定ファイルのとおり）").changed();
        for it in items {
            changed |= ui.selectable_value(value, Some(it.clone()), it).changed();
        }
    });
    changed
}

/// koewa.exe の更新日時（ビルドした日時）。取れなければ「?」
fn built_at() -> String {
    let modified = std::env::current_exe().and_then(|e| e.metadata()).and_then(|m| m.modified());
    match modified {
        Ok(t) => chrono::DateTime::<chrono::Local>::from(t).format("%m/%d %H:%M").to_string(),
        Err(e) => {
            tracing::warn!("koewa.exe の更新日時を取れない: {e}");
            "?".into()
        }
    }
}

fn voice_name(p: &std::path::Path) -> String {
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    name.trim_end_matches(".speaker.safetensors").to_string()
}

impl eframe::App for KoewaApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.receive_devices();
        self.drain();
        if self.running.is_some() {
            ctx.request_repaint_after(REPAINT_EVERY);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("controls").show(ui, |ui| {
            ui.add_space(6.0);
            self.controls(ui, &ctx);
            ui.add_space(6.0);
        });
        egui::Panel::bottom("footer").show(ui, |ui| {
            // 名前だけ出し、フルパス（利用者名を含む）は指したときだけ
            let name = self.config_path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            ui.label(RichText::new(format!("設定: {name}・{}・ビルド {}", self.font_note, self.built)).color(COLOR_DIM).small())
                .on_hover_text(self.config_path.display().to_string());
        });
        egui::CentralPanel::default().show(ui, |ui| self.history(ui));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Err(e) = self.prefs.save(&self.prefs_path) {
            tracing::warn!("選んだものを保存できない: {e:#}");
        }
        // 会話を止めて、llama-server も止まるまで待つ（読み込み中でも 0.5 秒以内に抜ける）
        self.stop();
        if let Some(mut r) = self.running.take()
            && let Some(h) = r.handle.take()
            && h.join().is_err()
        {
            tracing::error!("会話のスレッドが panic した");
        }
    }
}
