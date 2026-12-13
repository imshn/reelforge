//! The project / timeline data model. Everything here is plain data
//! (serde JSON on disk) so the AI, the UI and the CLI all share one contract.

use crate::ai::transcript::Transcript;
use crate::time::{Rational, Time};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub type AssetId = u32;
pub type ClipId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AssetRole {
    /// Primary footage (talking head, vlog, podcast…).
    #[default]
    Footage,
    /// Cutaway footage or stills for b-roll.
    Broll,
    /// Background music.
    Music,
    /// Sound effects.
    Sfx,
}

/// What ffprobe told us about a file.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MediaInfo {
    pub duration: Time,
    pub has_video: bool,
    pub has_audio: bool,
    /// Display width/height (after applying rotation metadata).
    pub width: u32,
    pub height: u32,
    pub fps: Option<Rational>,
    pub rotation: i32,
    pub sample_rate: u32,
    pub channels: u32,
    pub video_codec: String,
    pub audio_codec: String,
    pub is_still: bool,
    /// Colour metadata, used to pick the right YUV→RGB matrix.
    pub color_space: String,
    pub color_transfer: String,
    pub color_range: String,
}

impl MediaInfo {
    pub fn aspect(&self) -> f64 {
        if self.height == 0 {
            16.0 / 9.0
        } else {
            self.width as f64 / self.height as f64
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Asset {
    pub id: AssetId,
    pub path: PathBuf,
    pub name: String,
    pub role: AssetRole,
    pub info: MediaInfo,
    /// Word-level transcript in *source* time (from local Whisper).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<Transcript>,
    /// Text description from a local vision model (used to place b-roll).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Subject track for auto-reframe, in source time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_path: Option<SubjectPath>,
    /// Estimated tempo for music.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bpm: Option<f32>,
    /// Results of footage analysis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<Analysis>,
}

/// What the analyzer found in a source file (all times in source time).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Analysis {
    /// Pauses worth cutting.
    pub silences: Vec<crate::time::Range>,
    /// Shot boundaries.
    pub scenes: Vec<Time>,
    pub loudness_lufs: f32,
    /// Median scene brightness (sRGB 0..1), for auto exposure.
    pub mean_luma: f32,
    /// Beat times (music).
    pub beats: Vec<f32>,
    /// RMS level per 100 ms in dBFS (energy curve for highlight picking).
    pub energy_db: Vec<f32>,
}

impl Analysis {
    /// Mean energy (dBFS) over a source range.
    pub fn energy_in(&self, r: crate::time::Range) -> f32 {
        let a = (r.start.secs() * 10.0).floor().max(0.0) as usize;
        let b = ((r.end.secs() * 10.0).ceil() as usize).min(self.energy_db.len());
        if b <= a {
            return -60.0;
        }
        let lin: f32 = self.energy_db[a..b].iter().map(|d| 10f32.powf(d / 10.0)).sum::<f32>() / (b - a) as f32;
        10.0 * lin.max(1e-12).log10()
    }
}

/// Smoothed position of the subject of interest, normalised 0..1 in the source frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SubjectPath {
    pub times: Vec<Time>,
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
}

impl SubjectPath {
    /// Linear interpolation of the smoothed path at time `t`.
    pub fn at(&self, t: Time) -> (f32, f32) {
        if self.times.is_empty() {
            return (0.5, 0.5);
        }
        let i = self.times.partition_point(|&x| x <= t);
        if i == 0 {
            return (self.cx[0], self.cy[0]);
        }
        if i >= self.times.len() {
            let l = self.times.len() - 1;
            return (self.cx[l], self.cy[l]);
        }
        let (t0, t1) = (self.times[i - 1], self.times[i]);
        let a = ((t - t0).0 as f64 / (t1 - t0).0.max(1) as f64) as f32;
        (self.cx[i - 1] + (self.cx[i] - self.cx[i - 1]) * a, self.cy[i - 1] + (self.cy[i] - self.cy[i - 1]) * a)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrackKind {
    #[default]
    Video,
    Audio,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    pub kind: TrackKind,
    pub name: String,
    pub clips: Vec<Clip>,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub hidden: bool,
    /// Music tracks get ducked under speech from the main track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ducking: Option<Ducking>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Ducking {
    /// How far music drops while someone speaks (dB, positive number).
    pub depth_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
}

impl Default for Ducking {
    fn default() -> Self {
        Ducking { depth_db: 14.0, attack_ms: 60.0, release_ms: 400.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    /// Crop to fill the frame (follows the subject when reframe is on).
    #[default]
    Fill,
    /// Show the whole source, padded with a blurred copy of itself.
    FitBlur,
    /// Show the whole source on black.
    FitBlack,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionKind {
    /// Cross-dissolve from the previous clip (in linear light).
    Dissolve,
    /// Dip through black.
    DipBlack,
    /// Quick white flash.
    Flash,
    /// Zoom punch: the incoming clip starts 12% zoomed and eases out.
    Punch,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    pub kind: TransitionKind,
    pub duration: Time,
}

/// A zoom/punch-in keyed relative to the clip's start.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoomKey {
    pub at: Time,
    pub duration: Time,
    /// 1.0 = no zoom, 1.25 = 25% punch-in.
    pub scale: f32,
    /// Ramp time in and out (smootherstep); zero = hard punch.
    pub ramp: Time,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Clip {
    pub id: ClipId,
    pub asset: AssetId,
    /// Position on the timeline.
    pub start: Time,
    /// Range used from the source.
    pub src_in: Time,
    pub src_out: Time,
    #[serde(default)]
    pub gain_db: f32,
    #[serde(default)]
    pub fit: Fit,
    /// Follow the subject (auto-reframe) when the clip is cropped.
    #[serde(default)]
    pub reframe: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zooms: Vec<ZoomKey>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_in: Option<Transition>,
    /// Audio fade in/out lengths (clicks at jump cuts are always removed separately).
    #[serde(default)]
    pub fade_in: Time,
    #[serde(default)]
    pub fade_out: Time,
    /// Ignore this clip's audio (b-roll is usually muted).
    #[serde(default)]
    pub mute: bool,
    /// Which edit-plan decision produced this clip, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
}

impl Clip {
    pub fn duration(&self) -> Time {
        self.src_out - self.src_in
    }
    pub fn end(&self) -> Time {
        self.start + self.duration()
    }
    pub fn contains(&self, t: Time) -> bool {
        t >= self.start && t < self.end()
    }
    /// Map a timeline time to a source time.
    pub fn to_source(&self, t: Time) -> Time {
        self.src_in + (t - self.start)
    }
    /// Map a source time to a timeline time.
    pub fn to_timeline(&self, src: Time) -> Time {
        self.start + (src - self.src_in)
    }
    /// Zoom factor at a time relative to clip start.
    pub fn zoom_at(&self, rel: Time) -> f32 {
        let mut z = 1.0f32;
        for k in &self.zooms {
            if rel < k.at || rel >= k.at + k.duration {
                continue;
            }
            let ramp = k.ramp.0.max(1) as f64;
            let a = ((rel - k.at).0 as f64 / ramp).min(1.0);
            let b = (((k.at + k.duration) - rel).0 as f64 / ramp).min(1.0);
            let w = if k.ramp == Time::ZERO { 1.0 } else { smootherstep(a.min(b)) };
            z = z.max(1.0 + (k.scale - 1.0) * w as f32);
        }
        z
    }
}

/// Ken Perlin's smootherstep: C2-continuous ease (zero velocity *and* acceleration at both ends).
pub fn smootherstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    pub fps: Rational,
    pub sample_rate: u32,
    /// Integrated loudness target (EBU R128). Reels/Shorts/YouTube normalise to about -14 LUFS.
    pub loudness_lufs: f32,
    pub true_peak_db: f32,
    pub normalize_loudness: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Preset::Vertical1080.settings()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    /// 1080x1920 @30 — Reels, Shorts, TikTok.
    Vertical1080,
    /// 1080x1920 @60.
    Vertical1080p60,
    /// 1080x1080 square.
    Square1080,
    /// 1920x1080 @30 — YouTube long-form.
    Landscape1080,
    /// 3840x2160 @30.
    Landscape4k,
}

impl Preset {
    pub const ALL: [Preset; 5] = [Preset::Vertical1080, Preset::Vertical1080p60, Preset::Square1080, Preset::Landscape1080, Preset::Landscape4k];

    pub fn settings(self) -> Settings {
        let (w, h, fps) = match self {
            Preset::Vertical1080 => (1080, 1920, 30),
            Preset::Vertical1080p60 => (1080, 1920, 60),
            Preset::Square1080 => (1080, 1080, 30),
            Preset::Landscape1080 => (1920, 1080, 30),
            Preset::Landscape4k => (3840, 2160, 30),
        };
        Settings { width: w, height: h, fps: Rational::fps(fps), sample_rate: 48_000, loudness_lufs: -14.0, true_peak_db: -1.0, normalize_loudness: true }
    }
    pub fn label(self) -> &'static str {
        match self {
            Preset::Vertical1080 => "Reels / Shorts 1080x1920 30fps",
            Preset::Vertical1080p60 => "Reels / Shorts 1080x1920 60fps",
            Preset::Square1080 => "Square 1080x1080",
            Preset::Landscape1080 => "YouTube 1920x1080",
            Preset::Landscape4k => "YouTube 4K 3840x2160",
        }
    }
    pub fn is_vertical(self) -> bool {
        matches!(self, Preset::Vertical1080 | Preset::Vertical1080p60)
    }
    pub fn parse(s: &str) -> Option<Preset> {
        Some(match s.to_ascii_lowercase().as_str() {
            "reels" | "shorts" | "tiktok" | "vertical" | "9:16" | "vertical1080" => Preset::Vertical1080,
            "vertical60" | "reels60" | "shorts60" => Preset::Vertical1080p60,
            "square" | "1:1" => Preset::Square1080,
            "youtube" | "landscape" | "16:9" | "1080p" => Preset::Landscape1080,
            "4k" | "uhd" => Preset::Landscape4k,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CaptionPreset {
    /// Big heavy uppercase words, active word highlighted, pop-in animation.
    #[default]
    BoldPop,
    /// Clean sentence-case subtitles.
    Clean,
    /// Karaoke: whole line visible, words light up as spoken.
    Karaoke,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaptionStyle {
    pub enabled: bool,
    pub preset: CaptionPreset,
    pub uppercase: bool,
    /// Font size as a fraction of output height.
    pub size: f32,
    pub color: [u8; 3],
    pub highlight: [u8; 3],
    pub stroke: f32,
    /// Vertical position of the caption centre, 0 = top, 1 = bottom.
    pub y: f32,
    pub max_words: usize,
    /// Words to render in the highlight colour regardless of timing.
    #[serde(default)]
    pub emphasis: Vec<String>,
}

impl Default for CaptionStyle {
    fn default() -> Self {
        CaptionStyle {
            enabled: true,
            preset: CaptionPreset::BoldPop,
            uppercase: true,
            size: 0.052,
            color: [255, 255, 255],
            highlight: [255, 214, 0],
            stroke: 0.16,
            y: 0.70,
            max_words: 3,
            emphasis: vec![],
        }
    }
}

impl CaptionStyle {
    pub fn for_preset(p: CaptionPreset, vertical: bool) -> CaptionStyle {
        let mut s = CaptionStyle { preset: p, ..Default::default() };
        match p {
            CaptionPreset::BoldPop => {
                if !vertical {
                    s.size = 0.07;
                    s.y = 0.82;
                    s.max_words = 4;
                }
            }
            CaptionPreset::Clean => {
                s.uppercase = false;
                s.size = if vertical { 0.036 } else { 0.05 };
                s.highlight = s.color;
                s.stroke = 0.12;
                s.max_words = if vertical { 6 } else { 9 };
                s.y = if vertical { 0.74 } else { 0.88 };
            }
            CaptionPreset::Karaoke => {
                s.uppercase = false;
                s.size = if vertical { 0.044 } else { 0.06 };
                s.max_words = if vertical { 5 } else { 8 };
                s.highlight = [64, 224, 255];
                s.y = if vertical { 0.72 } else { 0.86 };
            }
        }
        s
    }
}

/// On-screen text (hook titles, call-outs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextOverlay {
    pub id: u64,
    pub start: Time,
    pub end: Time,
    pub text: String,
    /// Vertical centre, 0..1.
    pub y: f32,
    /// Font size as fraction of output height.
    pub size: f32,
    pub color: [u8; 3],
    /// Draw on a rounded pill background.
    pub boxed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
}

/// A simple global grade, applied in linear light.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Grade {
    /// Exposure in stops.
    pub exposure: f32,
    /// Contrast around 18% grey in log space (1 = neutral).
    pub contrast: f32,
    /// Saturation (1 = neutral), Rec.709 luma preserving.
    pub saturation: f32,
    /// White balance: positive = warmer.
    pub temperature: f32,
    /// Lift the darkest values (fade), 0..0.1.
    pub lift: f32,
}

impl Default for Grade {
    fn default() -> Self {
        Grade { exposure: 0.0, contrast: 1.0, saturation: 1.0, temperature: 0.0, lift: 0.0 }
    }
}

impl Grade {
    pub fn is_identity(&self) -> bool {
        *self == Grade::default()
    }
    pub fn look(name: &str) -> Grade {
        match name {
            "punchy" | "vibrant" => Grade { contrast: 1.12, saturation: 1.18, ..Default::default() },
            "warm" => Grade { temperature: 0.12, saturation: 1.06, contrast: 1.05, ..Default::default() },
            "cool" => Grade { temperature: -0.1, contrast: 1.05, ..Default::default() },
            "cinematic" => Grade { contrast: 1.15, saturation: 0.9, temperature: 0.04, lift: 0.015, ..Default::default() },
            "bw" | "mono" => Grade { saturation: 0.0, contrast: 1.15, ..Default::default() },
            _ => Grade::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    pub version: u32,
    pub name: String,
    pub settings: Settings,
    pub assets: Vec<Asset>,
    pub tracks: Vec<Track>,
    #[serde(default)]
    pub captions: CaptionStyle,
    #[serde(default)]
    pub texts: Vec<TextOverlay>,
    #[serde(default)]
    pub grade: Grade,
    #[serde(default)]
    pub next_id: u64,
}

impl Default for Project {
    fn default() -> Self {
        Project::new("Untitled", Preset::Vertical1080)
    }
}

impl Project {
    pub fn new(name: &str, preset: Preset) -> Project {
        let mut p = Project {
            version: 1,
            name: name.to_string(),
            settings: preset.settings(),
            assets: vec![],
            tracks: vec![],
            captions: CaptionStyle::for_preset(CaptionPreset::BoldPop, preset.is_vertical()),
            texts: vec![],
            grade: Grade::default(),
            next_id: 1,
        };
        p.ensure_default_tracks();
        p
    }

    pub fn ensure_default_tracks(&mut self) {
        if self.tracks.is_empty() {
            self.tracks.push(Track { id: 0, kind: TrackKind::Video, name: "Main".into(), clips: vec![], muted: false, hidden: false, ducking: None });
            self.tracks.push(Track { id: 1, kind: TrackKind::Video, name: "B-roll".into(), clips: vec![], muted: true, hidden: false, ducking: None });
            self.tracks.push(Track {
                id: 2,
                kind: TrackKind::Audio,
                name: "Music".into(),
                clips: vec![],
                muted: false,
                hidden: false,
                ducking: Some(Ducking::default()),
            });
        }
    }

    pub fn fresh_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    pub fn asset(&self, id: AssetId) -> Option<&Asset> {
        self.assets.iter().find(|a| a.id == id)
    }
    pub fn asset_mut(&mut self, id: AssetId) -> Option<&mut Asset> {
        self.assets.iter_mut().find(|a| a.id == id)
    }

    pub fn add_asset(&mut self, path: PathBuf, info: MediaInfo, role: AssetRole) -> AssetId {
        let id = self.assets.iter().map(|a| a.id + 1).max().unwrap_or(1);
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| format!("asset {id}"));
        self.assets.push(Asset { id, path, name, role, info, transcript: None, description: None, subject_path: None, bpm: None, analysis: None });
        id
    }

    pub fn duration(&self) -> Time {
        let clips = self.tracks.iter().flat_map(|t| t.clips.iter()).map(|c| c.end()).max().unwrap_or(Time::ZERO);
        let texts = self.texts.iter().map(|t| t.end).max().unwrap_or(Time::ZERO);
        // Music and b-roll never extend the edit beyond the main story.
        let main = self.tracks.first().and_then(|t| t.clips.iter().map(|c| c.end()).max());
        main.unwrap_or(clips).max(texts.min(clips))
    }

    pub fn find_clip(&self, id: ClipId) -> Option<(usize, usize)> {
        for (ti, t) in self.tracks.iter().enumerate() {
            if let Some(ci) = t.clips.iter().position(|c| c.id == id) {
                return Some((ti, ci));
            }
        }
        None
    }

    pub fn clip(&self, id: ClipId) -> Option<&Clip> {
        self.find_clip(id).map(|(t, c)| &self.tracks[t].clips[c])
    }

    pub fn apply_preset(&mut self, preset: Preset) {
        let s = preset.settings();
        self.settings.width = s.width;
        self.settings.height = s.height;
        self.settings.fps = s.fps;
        let p = self.captions.preset;
        let enabled = self.captions.enabled;
        let emph = std::mem::take(&mut self.captions.emphasis);
        self.captions = CaptionStyle::for_preset(p, preset.is_vertical());
        self.captions.enabled = enabled;
        self.captions.emphasis = emph;
    }

    pub fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        std::fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }
    pub fn load(path: &std::path::Path) -> anyhow::Result<Project> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

/// Where the edit plan of a project file lives: `name.reelforge.json` → `name.plan.json`.
pub fn plan_path_for(project_file: &std::path::Path) -> PathBuf {
    let name = project_file.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let stem = name.strip_suffix(".reelforge.json").or_else(|| name.strip_suffix(".json")).unwrap_or(&name).to_string();
    project_file.with_file_name(format!("{stem}.plan.json"))
}
