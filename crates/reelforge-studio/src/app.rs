//! Studio UI: media bin, AI director, preview, review list, inspector, export.

use crate::jobs::{self, Job, Output};
use crate::player::{Cmd, Player};
use crate::timeline::{self, Timeline};
use eframe::egui::{self, Color32, RichText, TextureHandle, TextureOptions};
use reelforge::ai::director::Brief;
use reelforge::ai::ollama::Ollama;
use reelforge::captions::{build_cues, Cue};
use reelforge::edit::{self, History};
use reelforge::media::{self, Codec};
use reelforge::plan::{self, Action, EditPlan, Status};
use reelforge::project::*;
use reelforge::render::ExportOpts;
use reelforge::time::Time;
use std::path::PathBuf;

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Review,
    Inspector,
    Export,
}

pub struct Studio {
    project: Project,
    history: History,
    plan: Option<EditPlan>,
    path: Option<PathBuf>,
    version: u64,
    synced: u64,
    playhead: Time,
    playing: bool,
    selected: Option<ClipId>,
    timeline: Timeline,
    player: Player,
    texture: Option<TextureHandle>,
    cues: Vec<Cue>,
    jobs: Vec<Job>,
    brief: String,
    preset: Preset,
    use_llm: bool,
    ollama: Ollama,
    models: Vec<String>,
    ollama_ok: Option<bool>,
    revise_text: String,
    focus: Option<String>,
    tab: Tab,
    log: Vec<(Color32, String)>,
    codec: Codec,
    crf: u32,
    out_path: String,
    edit_snapshot_taken: bool,
}

impl Studio {
    pub fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>) -> Studio {
        let ctx = cc.egui_ctx.clone();
        ctx.set_visuals(egui::Visuals::dark());
        let mut s = Studio {
            project: Project::new("Untitled", Preset::Vertical1080),
            history: History::default(),
            plan: None,
            path: None,
            version: 1,
            synced: 0,
            playhead: Time::ZERO,
            playing: false,
            selected: None,
            timeline: Timeline::default(),
            player: Player::new(ctx.clone(), 720),
            texture: None,
            cues: vec![],
            jobs: vec![],
            brief: "45s Reel, punchy, hook in the first 2 seconds".into(),
            preset: Preset::Vertical1080,
            use_llm: true,
            ollama: Ollama::default(),
            models: vec![],
            ollama_ok: None,
            revise_text: String::new(),
            focus: None,
            tab: Tab::Review,
            log: vec![],
            codec: Codec::H264,
            crf: 18,
            out_path: dirs_home().join(if cfg!(target_os = "macos") { "Movies" } else { "Videos" }).join("reelforge-edit.mp4").to_string_lossy().to_string(),
            edit_snapshot_taken: false,
        };
        match media::check_ffmpeg() {
            Ok(v) => s.info(v),
            Err(e) => s.error(e.to_string()),
        }
        s.refresh_models();
        if let Some(p) = path {
            s.open(&p);
        }
        s
    }

    fn info(&mut self, m: impl Into<String>) {
        self.log.push((Color32::GRAY, m.into()));
    }
    fn error(&mut self, m: impl Into<String>) {
        self.log.push((Color32::from_rgb(255, 120, 110), m.into()));
    }

    fn refresh_models(&mut self) {
        match self.ollama.list_models() {
            Ok(m) => {
                self.ollama_ok = Some(true);
                if self.ollama.model.is_empty() {
                    self.ollama.model = self.ollama.text_model().unwrap_or_default();
                }
                self.models = m;
            }
            Err(_) => {
                self.ollama_ok = Some(false);
                self.use_llm = false;
            }
        }
    }

    /// Mutating edit with undo.
    fn edit(&mut self, label: &str, f: impl FnOnce(&mut Project)) {
        self.history.record(label, &self.project);
        f(&mut self.project);
        self.changed();
    }
    fn changed(&mut self) {
        self.version += 1;
    }

    fn import(&mut self, files: Vec<PathBuf>, role: Option<AssetRole>) {
        for f in files {
            match media::probe(&f) {
                Ok(info) => {
                    let role = role.unwrap_or(if !info.has_video { AssetRole::Music } else { AssetRole::Footage });
                    let first = self.project.assets.is_empty();
                    self.history.record("import", &self.project);
                    let id = self.project.add_asset(f.clone(), info, role);
                    if first && role == AssetRole::Footage {
                        self.project.name = f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    }
                    self.info(format!("Imported {} as {:?}", f.display(), role));
                    let _ = id;
                    self.changed();
                }
                Err(e) => self.error(format!("{}: {e}", f.display())),
            }
        }
    }

    fn add_to_timeline(&mut self, id: AssetId) {
        let Some(a) = self.project.asset(id).cloned() else { return };
        let track = match a.role {
            AssetRole::Footage => 0,
            AssetRole::Broll => 1,
            _ => 2,
        };
        let dur = if a.info.is_still { Time::from_secs(3.0) } else { a.info.duration };
        let clip = Clip {
            id: 0,
            asset: id,
            start: self.playhead,
            src_in: Time::ZERO,
            src_out: self.project.settings.fps.snap(dur),
            gain_db: if a.role == AssetRole::Music { -16.0 } else { 0.0 },
            fit: if track == 1 || a.info.aspect() > 1.0 { Fit::Fill } else { Fit::Fill },
            reframe: a.subject_path.is_some(),
            zooms: vec![],
            transition_in: None,
            fade_in: Time::ZERO,
            fade_out: Time::ZERO,
            mute: track == 1,
            decision: None,
        };
        self.edit("add clip", |p| {
            if track == 0 {
                edit::append(p, 0, clip);
            } else {
                edit::overwrite(p, track, clip);
            }
        });
    }

    fn open(&mut self, path: &std::path::Path) {
        match Project::load(path) {
            Ok(p) => {
                self.project = p;
                self.plan = std::fs::read_to_string(plan_path_for(path)).ok().and_then(|s| EditPlan::from_json(&s).ok());
                self.path = Some(path.to_path_buf());
                self.history = History::default();
                self.preset = Preset::ALL
                    .into_iter()
                    .find(|pr| {
                        let s = pr.settings();
                        s.width == self.project.settings.width && s.height == self.project.settings.height && s.fps == self.project.settings.fps
                    })
                    .unwrap_or(Preset::Vertical1080);
                self.changed();
                self.info(format!("Opened {}", path.display()));
            }
            Err(e) => self.error(format!("Could not open {}: {e}", path.display())),
        }
    }

    fn save(&mut self, as_new: bool) {
        let path = if as_new || self.path.is_none() {
            rfd::FileDialog::new().add_filter("ReelForge project", &["json"]).set_file_name(format!("{}.reelforge.json", self.project.name)).save_file()
        } else {
            self.path.clone()
        };
        let Some(path) = path else { return };
        match self.project.save(&path) {
            Ok(()) => {
                if let Some(pl) = &self.plan {
                    let _ = std::fs::write(plan_path_for(&path), pl.to_json());
                }
                self.info(format!("Saved {}", path.display()));
                self.path = Some(path);
            }
            Err(e) => self.error(format!("Save failed: {e}")),
        }
    }

    fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    fn run_ai(&mut self, ctx: &egui::Context, revise: Option<(String, Option<String>)>) {
        if !self.project.assets.iter().any(|a| a.role == AssetRole::Footage) {
            self.error("Import some footage first.");
            return;
        }
        let brief = Brief::parse(&self.brief, Some(self.preset));
        let o = if self.use_llm { Some(self.ollama.clone()) } else { None };
        let rev = match (revise, &self.plan) {
            (Some((instr, focus)), Some(pl)) => Some((pl.clone(), instr, focus)),
            _ => None,
        };
        self.jobs.push(jobs::direct(ctx.clone(), self.project.clone(), brief, o, rev));
    }

    fn apply_plan(&mut self) {
        if let Some(pl) = self.plan.clone() {
            self.history.record("review", &self.project);
            plan::compile(&pl, &mut self.project);
            self.changed();
        }
    }

    fn poll_jobs(&mut self) {
        let mut done = vec![];
        for (i, j) in self.jobs.iter().enumerate() {
            if let Some(r) = j.state.lock().unwrap().result.take() {
                done.push((i, r));
            }
        }
        for (i, r) in done.into_iter().rev() {
            let name = self.jobs.remove(i).name;
            match r {
                Ok(Output::Analyzed(assets, warns)) => {
                    for a in assets {
                        if let Some(x) = self.project.asset_mut(a.id) {
                            *x = a;
                        }
                    }
                    for w in warns {
                        self.error(w);
                    }
                    self.info("Analysis finished.");
                    self.changed();
                }
                Ok(Output::Directed { project, plan, warnings }) => {
                    for w in warnings {
                        self.error(w);
                    }
                    for n in &plan.notes {
                        self.info(n.clone());
                    }
                    self.history.record("AI edit", &self.project);
                    // keep assets added while the job ran
                    let mut p = project;
                    for a in &self.project.assets {
                        if p.asset(a.id).is_none() {
                            p.assets.push(a.clone());
                        }
                    }
                    self.project = p;
                    self.info(format!("AI edit ready: {} decisions, {:.1}s. Review them on the right.", plan.decisions.len(), self.project.duration().secs()));
                    self.plan = Some(plan);
                    self.tab = Tab::Review;
                    self.playhead = Time::ZERO;
                    self.player.send(Cmd::Seek(Time::ZERO));
                    self.changed();
                }
                Ok(Output::Exported(rep)) => {
                    let mut m = format!("Exported {:.1}s in {:.0}s → {}", rep.seconds, rep.elapsed, self.out_path);
                    if let Some(l) = rep.loudness {
                        m.push_str(&format!(" · {:.1} LUFS, {:.1} dBTP", l.output_lufs, l.output_true_peak));
                    }
                    self.info(m);
                }
                Err(e) => self.error(format!("{name} failed: {e}")),
            }
        }
    }

    fn sync_player(&mut self) {
        if self.synced != self.version {
            self.synced = self.version;
            self.cues = build_cues(&self.project);
            self.player.send(Cmd::SetProject(self.project.clone(), self.version));
        }
    }

    fn seek(&mut self, t: Time) {
        let t = t.clamp(Time::ZERO, self.project.duration());
        self.playhead = t;
        self.playing = false;
        self.player.send(Cmd::Seek(t));
    }

    fn toggle_play(&mut self) {
        if self.playing {
            self.player.send(Cmd::Stop);
            self.playing = false;
        } else {
            let t = if self.playhead >= self.project.duration() { Time::ZERO } else { self.playhead };
            self.player.send(Cmd::Play(t));
            self.playing = true;
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let fps = self.project.settings.fps;
        let (space, s, del, undo, redo, left, right, home, end) = ctx.input(|i| {
            let cmd = i.modifiers.command;
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::S) && !cmd,
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Z) && cmd && !i.modifiers.shift,
                (i.key_pressed(egui::Key::Z) && cmd && i.modifiers.shift) || (i.key_pressed(egui::Key::Y) && cmd),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::Home),
                i.key_pressed(egui::Key::End),
            )
        });
        if space {
            self.toggle_play();
        }
        if s {
            let t = self.playhead;
            match self.selected {
                Some(id) => self.edit("split", |p| {
                    edit::split(p, id, t);
                }),
                None => self.edit("split", |p| {
                    edit::split_all(p, t);
                }),
            }
        }
        if del {
            if let Some(id) = self.selected.take() {
                self.edit("delete", |p| {
                    edit::delete(p, id, true);
                });
            }
        }
        if undo {
            if let Some(l) = self.history.undo(&mut self.project) {
                self.info(format!("Undo {l}"));
                self.changed();
            }
        }
        if redo {
            if let Some(l) = self.history.redo(&mut self.project) {
                self.info(format!("Redo {l}"));
                self.changed();
            }
        }
        if left {
            self.seek(self.playhead - fps.frame_duration());
        }
        if right {
            self.seek(self.playhead + fps.frame_duration());
        }
        if home {
            self.seek(Time::ZERO);
        }
        if end {
            self.seek(self.project.duration());
        }
    }

    fn media_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Media");
        ui.horizontal_wrapped(|ui| {
            for (label, role) in [("+ Footage", AssetRole::Footage), ("+ B-roll", AssetRole::Broll), ("+ Music", AssetRole::Music)] {
                if ui.button(label).clicked() {
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter("Media", &["mp4", "mov", "m4v", "mkv", "webm", "avi", "mp3", "wav", "m4a", "aac", "flac", "png", "jpg", "jpeg"])
                        .pick_files()
                    {
                        self.import(files, Some(role));
                    }
                }
            }
        });
        ui.label(RichText::new("or drop files on the window").weak().small());
        ui.separator();
        let mut add = None;
        let mut role_change = None;
        let mut remove = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for a in &self.project.assets {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(&a.name).strong());
                    let kind = if a.info.has_video {
                        format!("{}x{} · {:.1}s", a.info.width, a.info.height, a.info.duration.secs())
                    } else {
                        format!("audio · {:.1}s", a.info.duration.secs())
                    };
                    ui.label(RichText::new(kind).small().weak());
                    let mut badges = vec![];
                    if a.analysis.is_some() {
                        badges.push("analysed".to_string());
                    }
                    if let Some(t) = &a.transcript {
                        badges.push(format!("{} words", t.words.len()));
                    }
                    if let Some(b) = a.bpm {
                        badges.push(format!("{b:.0} BPM"));
                    }
                    if !badges.is_empty() {
                        ui.label(RichText::new(badges.join(" · ")).small().color(Color32::from_rgb(120, 200, 140)));
                    }
                    if let Some(d) = &a.description {
                        ui.label(RichText::new(d).small().italics());
                    }
                    ui.horizontal(|ui| {
                        let mut r = a.role;
                        egui::ComboBox::from_id_salt(("role", a.id)).selected_text(format!("{:?}", r)).width(80.0).show_ui(ui, |ui| {
                            for x in [AssetRole::Footage, AssetRole::Broll, AssetRole::Music, AssetRole::Sfx] {
                                ui.selectable_value(&mut r, x, format!("{x:?}"));
                            }
                        });
                        if r != a.role {
                            role_change = Some((a.id, r));
                        }
                        if ui.small_button("Add").on_hover_text("Add to the timeline at the playhead").clicked() {
                            add = Some(a.id);
                        }
                        if ui.small_button("x").on_hover_text("Remove from project").clicked() {
                            remove = Some(a.id);
                        }
                    });
                });
            }
        });
        if let Some(id) = add {
            self.add_to_timeline(id);
        }
        if let Some((id, r)) = role_change {
            self.edit("role", |p| {
                if let Some(a) = p.asset_mut(id) {
                    a.role = r;
                    a.analysis = None;
                }
            });
        }
        if let Some(id) = remove {
            self.edit("remove media", |p| {
                p.assets.retain(|a| a.id != id);
                for t in &mut p.tracks {
                    t.clips.retain(|c| c.asset != id);
                }
            });
        }
        if !self.project.assets.is_empty() && ui.add_enabled(!self.busy(), egui::Button::new("Analyse all")).clicked() {
            let assets = self.project.assets.clone();
            self.jobs.push(jobs::analyze(ui.ctx().clone(), assets, self.ollama.clone()));
        }
    }

    fn director_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("AI director").strong());
            ui.add(
                egui::TextEdit::singleline(&mut self.brief)
                    .hint_text("e.g. 45s Reel, punchy, hook in first 2s")
                    .desired_width((ui.available_width() - 700.0).max(160.0)),
            );
            egui::ComboBox::from_id_salt("preset").selected_text(self.preset.label()).width(210.0).show_ui(ui, |ui| {
                for p in Preset::ALL {
                    ui.selectable_value(&mut self.preset, p, p.label());
                }
            });
            ui.add_enabled_ui(self.ollama_ok == Some(true), |ui| {
                ui.checkbox(&mut self.use_llm, "Local LLM");
                egui::ComboBox::from_id_salt("model")
                    .selected_text(if self.ollama.model.is_empty() { "model" } else { &self.ollama.model })
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for m in &self.models {
                            ui.selectable_value(&mut self.ollama.model, m.clone(), m);
                        }
                    });
            });
            if self.ollama_ok == Some(false)
                && ui
                    .small_button("Retry Ollama")
                    .on_hover_text(
                        "Ollama not reachable at localhost:11434. Start it with `ollama serve`, then retry. Without it the built-in director is used.",
                    )
                    .clicked()
            {
                self.refresh_models();
            }
            let go = ui.add_enabled(!self.busy(), egui::Button::new(RichText::new("Edit with AI").strong()).fill(Color32::from_rgb(98, 70, 200)));
            if go.clicked() {
                self.run_ai(ui.ctx(), None);
            }
        });
    }

    fn review_tab(&mut self, ui: &mut egui::Ui) {
        let Some(plan) = self.plan.clone() else {
            ui.label("No AI edit yet. Import footage, write a brief, and press Edit with AI.");
            ui.add_space(8.0);
            ui.label(RichText::new("The AI will pick the best moments, order them with a hook first, tighten pauses and filler words, add punch-ins, captions, b-roll, music with ducking, reframing, colour and loudness. Every choice shows up here for you to approve, reject or re-prompt.").weak());
            return;
        };
        if !plan.title.is_empty() {
            ui.label(RichText::new(&plan.title).heading());
        }
        let n_ok = plan.decisions.iter().filter(|d| d.status == Status::Approved).count();
        let n_no = plan.decisions.iter().filter(|d| d.status == Status::Rejected).count();
        ui.label(format!("{} decisions · {} approved · {} rejected · {:.1}s edit", plan.decisions.len(), n_ok, n_no, self.project.duration().secs()));
        ui.horizontal(|ui| {
            if ui.button("Approve all").clicked() {
                if let Some(p) = &mut self.plan {
                    for d in &mut p.decisions {
                        if d.status == Status::Proposed {
                            d.status = Status::Approved;
                        }
                    }
                }
            }
            if ui.button("Copy plan JSON").clicked() {
                ui.ctx().copy_text(plan.to_json());
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            let hint = match &self.focus {
                Some(f) => format!("What should change about {f}?"),
                None => "Tell the AI what to change (e.g. tighten the middle, more energy)".to_string(),
            };
            ui.add(egui::TextEdit::singleline(&mut self.revise_text).hint_text(hint).desired_width(ui.available_width() - 70.0));
            if ui.add_enabled(!self.busy() && !self.revise_text.trim().is_empty(), egui::Button::new("Revise")).clicked() {
                let instr = std::mem::take(&mut self.revise_text);
                let focus = self.focus.take();
                self.run_ai(ui.ctx(), Some((instr, focus)));
            }
        });
        if self.focus.is_some() && ui.small_button("clear focus").clicked() {
            self.focus = None;
        }
        ui.separator();
        let mut changed = false;
        let mut seek_to: Option<String> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            let plan = self.plan.as_mut().unwrap();
            for i in 0..plan.decisions.len() {
                let eff = plan.effective(&plan.decisions[i]);
                let d = &mut plan.decisions[i];
                let (icon, col) = match d.status {
                    Status::Approved => ("OK", Color32::from_rgb(110, 210, 130)),
                    Status::Rejected => ("NO", Color32::from_rgb(230, 110, 100)),
                    Status::Proposed => ("AI", Color32::from_rgb(200, 200, 120)),
                };
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(icon).color(col).strong());
                        ui.label(RichText::new(d.action.kind()).small().background_color(Color32::from_rgb(50, 50, 70)));
                        let text = d.summary(Some(&self.project));
                        let lbl = if eff { RichText::new(text) } else { RichText::new(text).strikethrough().weak() };
                        if ui.add(egui::Label::new(lbl).wrap().sense(egui::Sense::click())).on_hover_text("Click to jump to it").clicked() {
                            seek_to = Some(d.action.parent().map(String::from).unwrap_or(d.id.clone()));
                        }
                    });
                    if !d.reason.is_empty() {
                        ui.label(RichText::new(format!("Why: {}", d.reason)).small().weak());
                    }
                    ui.horizontal(|ui| {
                        if ui.small_button("Keep").clicked() {
                            d.status = Status::Approved;
                            changed = true;
                        }
                        if ui.small_button("Reject").clicked() {
                            d.status = Status::Rejected;
                            changed = true;
                        }
                        if d.status != Status::Proposed && ui.small_button("Reset").clicked() {
                            d.status = Status::Proposed;
                            changed = true;
                        }
                        if ui.small_button("Re-prompt").on_hover_text("Ask the AI to redo this decision").clicked() {
                            self.focus = Some(d.id.clone());
                        }
                        ui.label(RichText::new(format!("{:?}", d.by)).small().weak());
                    });
                });
            }
        });
        if let Some(id) = seek_to {
            if let Some(c) = self.project.tracks.iter().flat_map(|t| t.clips.iter()).filter(|c| c.decision.as_deref() == Some(&id)).min_by_key(|c| c.start) {
                let t = c.start;
                self.seek(t);
            }
        }
        if changed {
            self.apply_plan();
        }
    }

    fn inspector_tab(&mut self, ui: &mut egui::Ui) {
        if let Some(id) = self.selected {
            if let Some((ti, ci)) = self.project.find_clip(id) {
                let mut c = self.project.tracks[ti].clips[ci].clone();
                let before = format!("{:?}", c);
                ui.label(RichText::new(format!("Clip · {}", self.project.asset(c.asset).map(|a| a.name.as_str()).unwrap_or(""))).strong());
                ui.label(format!("{} → {} on the timeline, source {:.2}s–{:.2}s", c.start.short(), c.end().short(), c.src_in.secs(), c.src_out.secs()));
                ui.add(egui::Slider::new(&mut c.gain_db, -40.0..=12.0).text("gain dB"));
                ui.checkbox(&mut c.mute, "mute audio");
                egui::ComboBox::from_label("framing").selected_text(format!("{:?}", c.fit)).show_ui(ui, |ui| {
                    for f in [Fit::Fill, Fit::FitBlur, Fit::FitBlack] {
                        ui.selectable_value(&mut c.fit, f, format!("{f:?}"));
                    }
                });
                ui.checkbox(&mut c.reframe, "follow subject (auto-reframe)");
                let mut tr = c.transition_in.map(|t| t.kind);
                egui::ComboBox::from_label("transition in").selected_text(tr.map(|k| format!("{k:?}")).unwrap_or("Cut".into())).show_ui(ui, |ui| {
                    ui.selectable_value(&mut tr, None, "Cut");
                    for k in [TransitionKind::Dissolve, TransitionKind::DipBlack, TransitionKind::Flash, TransitionKind::Punch] {
                        ui.selectable_value(&mut tr, Some(k), format!("{k:?}"));
                    }
                });
                c.transition_in = tr.map(|k| Transition { kind: k, duration: c.transition_in.map(|t| t.duration).unwrap_or(Time::from_secs(0.3)) });
                ui.label(format!("{} zoom(s)", c.zooms.len()));
                ui.horizontal(|ui| {
                    if ui.button("+ punch-in at playhead").clicked() {
                        let rel = (self.playhead - c.start).max(Time::ZERO);
                        c.zooms.push(ZoomKey { at: rel, duration: Time::from_secs(1.5), scale: 1.15, ramp: Time::from_secs(0.25) });
                    }
                    if !c.zooms.is_empty() && ui.button("clear zooms").clicked() {
                        c.zooms.clear();
                    }
                });
                if format!("{:?}", c) != before {
                    self.edit("clip properties", |p| p.tracks[ti].clips[ci] = c);
                }
                ui.separator();
            }
        }
        let mut cap = self.project.captions.clone();
        let mut grade = self.project.grade;
        let mut settings = self.project.settings.clone();
        ui.label(RichText::new("Captions").strong());
        ui.checkbox(&mut cap.enabled, "burn in captions");
        egui::ComboBox::from_label("style").selected_text(format!("{:?}", cap.preset)).show_ui(ui, |ui| {
            for p in [CaptionPreset::BoldPop, CaptionPreset::Clean, CaptionPreset::Karaoke] {
                ui.selectable_value(&mut cap.preset, p, format!("{p:?}"));
            }
        });
        ui.checkbox(&mut cap.uppercase, "uppercase");
        ui.add(egui::Slider::new(&mut cap.size, 0.02..=0.1).text("size"));
        ui.add(egui::Slider::new(&mut cap.y, 0.1..=0.95).text("position"));
        ui.add(egui::Slider::new(&mut cap.max_words, 1..=10).text("words per caption"));
        ui.separator();
        ui.label(RichText::new("Colour").strong());
        ui.add(egui::Slider::new(&mut grade.exposure, -2.0..=2.0).text("exposure (stops)"));
        ui.add(egui::Slider::new(&mut grade.contrast, 0.6..=1.6).text("contrast"));
        ui.add(egui::Slider::new(&mut grade.saturation, 0.0..=2.0).text("saturation"));
        ui.add(egui::Slider::new(&mut grade.temperature, -0.5..=0.5).text("temperature"));
        ui.add(egui::Slider::new(&mut grade.lift, 0.0..=0.1).text("fade"));
        ui.separator();
        ui.label(RichText::new("Audio").strong());
        ui.checkbox(&mut settings.normalize_loudness, "normalise loudness (EBU R128)");
        ui.add(egui::Slider::new(&mut settings.loudness_lufs, -24.0..=-9.0).text("target LUFS"));
        if format!("{:?}{:?}{:?}", cap, grade, settings) != format!("{:?}{:?}{:?}", self.project.captions, self.project.grade, self.project.settings) {
            self.edit("look", |p| {
                p.captions = cap;
                p.grade = grade;
                p.settings = settings;
            });
        }
    }

    fn export_tab(&mut self, ui: &mut egui::Ui) {
        ui.label(format!("{} · {:.1}s", self.preset.label(), self.project.duration().secs()));
        if self.project.settings.width != self.preset.settings().width || self.project.settings.height != self.preset.settings().height {
            if ui.button(format!("Switch timeline to {}", self.preset.label())).clicked() {
                let pr = self.preset;
                self.edit("preset", |p| p.apply_preset(pr));
            }
        }
        egui::ComboBox::from_label("codec").selected_text(format!("{:?}", self.codec)).show_ui(ui, |ui| {
            for c in [Codec::H264, Codec::Hevc, Codec::H264Hardware, Codec::ProRes] {
                ui.selectable_value(&mut self.codec, c, format!("{c:?}"));
            }
        });
        ui.add(egui::Slider::new(&mut self.crf, 12..=28).text("quality (CRF, lower = better)"));
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut self.out_path);
            if ui.button("…").clicked() {
                if let Some(p) = rfd::FileDialog::new().add_filter("Video", &["mp4", "mov"]).set_file_name(format!("{}.mp4", self.project.name)).save_file() {
                    self.out_path = p.to_string_lossy().to_string();
                }
            }
        });
        if ui.add_enabled(!self.busy() && self.project.duration() > Time::ZERO, egui::Button::new(RichText::new("Export").strong())).clicked() {
            let mut o = ExportOpts::new(&self.out_path);
            o.codec = self.codec;
            o.crf = self.crf;
            self.jobs.push(jobs::export(ui.ctx().clone(), self.project.clone(), o));
        }
        ui.label(RichText::new("Exports H.264/HEVC with BT.709 tags, audio normalised to the target loudness with a -1 dBTP true-peak limit, and an .srt caption file alongside.").small().weak());
    }
}

fn dirs_home() -> PathBuf {
    reelforge::ai::whisper::home()
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_jobs();
        // dropped files
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if !dropped.is_empty() {
            self.import(dropped, None);
        }
        self.shortcuts(&ctx);
        self.sync_player();
        {
            let mut sh = self.player.shared.lock().unwrap();
            if sh.new_frame {
                sh.new_frame = false;
                if let Some((t, f)) = &sh.frame {
                    let img = egui::ColorImage::from_rgba_unmultiplied([f.w as usize, f.h as usize], &f.data);
                    match &mut self.texture {
                        Some(tex) => tex.set(img, TextureOptions::LINEAR),
                        None => self.texture = Some(ctx.load_texture("preview", img, TextureOptions::LINEAR)),
                    }
                    if self.playing {
                        self.playhead = *t;
                    }
                }
            }
            if self.playing
                && !sh.playing
                && sh.frame.is_some()
                && self.playhead >= self.project.duration() - Time(self.project.settings.fps.frame_duration().0 * 2)
            {
                self.playing = false;
            }
        }

        egui::Panel::top("top").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("ReelForge").strong().color(Color32::from_rgb(170, 140, 255)));
                if ui.button("Open").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("ReelForge project", &["json"]).pick_file() {
                        self.open(&p);
                    }
                }
                if ui.button("Save").clicked() {
                    self.save(false);
                }
                if ui.button("Save as").clicked() {
                    self.save(true);
                }
                ui.separator();
                if ui.add_enabled(self.history.can_undo(), egui::Button::new("Undo")).on_hover_text("Undo (Cmd/Ctrl+Z)").clicked() {
                    self.history.undo(&mut self.project);
                    self.changed();
                }
                if ui.add_enabled(self.history.can_redo(), egui::Button::new("Redo")).on_hover_text("Redo").clicked() {
                    self.history.redo(&mut self.project);
                    self.changed();
                }
                ui.separator();
                ui.label(RichText::new(&self.project.name).weak());
            });
            ui.add_space(2.0);
            self.director_bar(ui);
            for j in &self.jobs {
                let st = j.state.lock().unwrap();
                ui.horizontal(|ui| {
                    ui.add(egui::ProgressBar::new(st.progress).desired_width(260.0).text(format!("{} · {}", j.name, st.message)));
                    if j.name == "Export" && ui.small_button("Cancel").clicked() {
                        j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        egui::Panel::bottom("log").default_size(70.0).resizable(true).show(ui, |ui| {
            egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                for (c, m) in self.log.iter().rev().take(200).collect::<Vec<_>>().into_iter().rev() {
                    ui.label(RichText::new(m).color(*c).small());
                }
            });
        });
        egui::Panel::bottom("timeline").default_size(300.0).resizable(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button(if self.playing { "Pause" } else { "Play" }).clicked() {
                    self.toggle_play();
                }
                ui.label(
                    RichText::new(format!(
                        "{} / {}",
                        self.playhead.timecode(self.project.settings.fps),
                        self.project.duration().timecode(self.project.settings.fps)
                    ))
                    .monospace(),
                );
                if ui.button("Split").on_hover_text("S").clicked() {
                    let t = self.playhead;
                    let sel = self.selected;
                    self.edit("split", |p| match sel {
                        Some(id) => {
                            edit::split(p, id, t);
                        }
                        None => {
                            edit::split_all(p, t);
                        }
                    });
                }
                if ui.add_enabled(self.selected.is_some(), egui::Button::new("Delete")).on_hover_text("Delete / Backspace (ripple)").clicked() {
                    if let Some(id) = self.selected.take() {
                        self.edit("delete", |p| {
                            edit::delete(p, id, true);
                        });
                    }
                }
                if ui.button("Fit").clicked() {
                    let w = ui.available_width() + 400.0;
                    self.timeline.fit(&self.project, w);
                }
                ui.add(egui::Slider::new(&mut self.timeline.pps, 2.0..=600.0).logarithmic(true).show_value(false).text("zoom"));
                let st = self.player.shared.lock().unwrap().status.clone();
                if !st.is_empty() {
                    ui.label(RichText::new(st).weak());
                }
            });
            egui::ScrollArea::vertical().show(ui, |ui| {
                let acts = self.timeline.ui(ui, &self.project, self.playhead, self.selected, &self.cues);
                for a in acts {
                    match a {
                        timeline::Action::Seek(t) => self.seek(t),
                        timeline::Action::Select(s) => self.selected = s,
                        timeline::Action::BeginEdit => {
                            self.history.record("drag", &self.project);
                            self.edit_snapshot_taken = true;
                        }
                        timeline::Action::Move { clip, track, start } => {
                            if !edit::move_clip(&mut self.project, clip, track, start) {
                                self.error("That spot is taken on the track.");
                            }
                            self.changed();
                        }
                        timeline::Action::TrimStart { clip, t } => {
                            edit::trim_start(&mut self.project, clip, t);
                            self.changed();
                        }
                        timeline::Action::TrimEnd { clip, t } => {
                            edit::trim_end(&mut self.project, clip, t);
                            self.changed();
                        }
                    }
                }
            });
        });
        egui::Panel::left("media").default_size(250.0).resizable(true).show(ui, |ui| self.media_panel(ui));
        egui::Panel::right("side").default_size(380.0).resizable(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Review, "Review AI edit");
                ui.selectable_value(&mut self.tab, Tab::Inspector, "Inspector");
                ui.selectable_value(&mut self.tab, Tab::Export, "Export");
            });
            ui.separator();
            match self.tab {
                Tab::Review => self.review_tab(ui),
                Tab::Inspector => egui::ScrollArea::vertical().show(ui, |ui| self.inspector_tab(ui)).inner,
                Tab::Export => self.export_tab(ui),
            }
        });
        egui::CentralPanel::default().show(ui, |ui| {
            let avail = ui.available_size();
            let aspect = self.project.settings.width as f32 / self.project.settings.height as f32;
            let (w, h) = if avail.x / avail.y > aspect { (avail.y * aspect, avail.y) } else { (avail.x, avail.x / aspect) };
            ui.centered_and_justified(|ui| match &self.texture {
                Some(tex) if !self.project.assets.is_empty() => {
                    ui.add(egui::Image::new((tex.id(), egui::vec2(w, h))));
                }
                _ => {
                    ui.label(RichText::new("Drop footage here, then press Edit with AI").size(18.0).weak());
                }
            });
        });
        if self.playing || self.busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.player.send(Cmd::Quit);
    }
}

#[allow(dead_code)]
fn unused(_: Action) {}
