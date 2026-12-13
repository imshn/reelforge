//! The **edit plan**: the contract between the AI director and the engine.
//!
//! An edit plan is a list of *decisions* (cut this, zoom here, put this b-roll
//! there, use this music…), each with a reason and a review status. The engine
//! compiles approved/proposed decisions into a timeline deterministically, so
//! a human can review the AI's edit one decision at a time: approve, reject or
//! re-prompt, and the timeline is rebuilt instantly.
//!
//! Plans are plain JSON (schema `reelforge.editplan/1`) so they can be written
//! by a local LLM, by a script, or by hand.

use crate::edit;
use crate::project::*;
use crate::time::{merge_ranges, subtract_ranges, Range, Time};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const SCHEMA: &str = "reelforge.editplan/1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Suggested by the AI, included until rejected.
    #[default]
    Proposed,
    Approved,
    Rejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Author {
    #[default]
    Llm,
    Heuristic,
    Human,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReframeMode {
    /// Crop to the output shape and follow the subject.
    #[default]
    Auto,
    /// Crop to the centre.
    Center,
    /// Show the whole frame over a blurred copy.
    Fit,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    /// A piece of source footage in the story, in plan order.
    Segment {
        asset: AssetId,
        /// Source seconds.
        start: f64,
        end: f64,
        #[serde(default)]
        text: String,
        /// Remove pauses and filler words inside the segment (jump cuts).
        #[serde(default)]
        tighten: bool,
    },
    /// On-screen hook title at the start.
    Hook {
        text: String,
        seconds: f64,
    },
    /// Punch-in on a segment; `at` is source seconds from the segment start.
    Zoom {
        segment: String,
        at: f64,
        seconds: f64,
        scale: f32,
    },
    /// Cutaway over a segment.
    Broll {
        asset: AssetId,
        src_start: f64,
        segment: String,
        at: f64,
        seconds: f64,
    },
    /// Background music, ducked under speech.
    Music {
        asset: AssetId,
        src_start: f64,
        gain_db: f32,
        duck_db: f32,
    },
    Captions {
        preset: CaptionPreset,
        uppercase: bool,
        #[serde(default)]
        emphasis: Vec<String>,
    },
    /// Transition into a segment.
    Transition {
        segment: String,
        kind: TransitionKind,
        seconds: f64,
    },
    Reframe {
        mode: ReframeMode,
    },
    Grade {
        look: String,
        exposure: f32,
    },
    Loudness {
        lufs: f32,
    },
}

impl Action {
    pub fn kind(&self) -> &'static str {
        match self {
            Action::Segment { .. } => "cut",
            Action::Hook { .. } => "hook",
            Action::Zoom { .. } => "zoom",
            Action::Broll { .. } => "b-roll",
            Action::Music { .. } => "music",
            Action::Captions { .. } => "captions",
            Action::Transition { .. } => "transition",
            Action::Reframe { .. } => "reframe",
            Action::Grade { .. } => "colour",
            Action::Loudness { .. } => "loudness",
        }
    }
    /// The segment this decision depends on, if any.
    pub fn parent(&self) -> Option<&str> {
        match self {
            Action::Zoom { segment, .. } | Action::Broll { segment, .. } | Action::Transition { segment, .. } => Some(segment),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decision {
    pub id: String,
    #[serde(default)]
    pub status: Status,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub by: Author,
    #[serde(flatten)]
    pub action: Action,
}

impl Decision {
    pub fn new(id: impl Into<String>, by: Author, reason: impl Into<String>, action: Action) -> Decision {
        Decision { id: id.into(), status: Status::Proposed, reason: reason.into(), by, action }
    }
    pub fn active(&self) -> bool {
        self.status != Status::Rejected
    }
    /// One-line human summary for the review list.
    pub fn summary(&self, p: Option<&Project>) -> String {
        let name = |a: &AssetId| p.and_then(|p| p.asset(*a)).map(|a| a.name.clone()).unwrap_or_else(|| format!("asset {a}"));
        match &self.action {
            Action::Segment { asset, start, end, text, tighten } => {
                let t =
                    if text.len() > 70 { format!("{}…", &text[..text.char_indices().nth(70).map(|(i, _)| i).unwrap_or(text.len())]) } else { text.clone() };
                format!("Keep {} {:.1}s–{:.1}s{}: “{}”", name(asset), start, end, if *tighten { " (tightened)" } else { "" }, t)
            }
            Action::Hook { text, seconds } => format!("Hook title for {seconds:.1}s: “{text}”"),
            Action::Zoom { segment, at, scale, .. } => format!("Zoom {:.0}% in {segment} at +{at:.1}s", (scale - 1.0) * 100.0),
            Action::Broll { asset, segment, seconds, .. } => format!("B-roll {} over {segment} for {seconds:.1}s", name(asset)),
            Action::Music { asset, gain_db, duck_db, .. } => format!("Music {} at {gain_db:.0} dB, ducked {duck_db:.0} dB under speech", name(asset)),
            Action::Captions { preset, uppercase, .. } => format!("Captions: {:?}{}", preset, if *uppercase { ", uppercase" } else { "" }),
            Action::Transition { segment, kind, seconds } => format!("{:?} into {segment} ({seconds:.2}s)", kind),
            Action::Reframe { mode } => format!("Reframe: {:?}", mode),
            Action::Grade { look, exposure } => format!("Colour: {look}, exposure {exposure:+.2} stops"),
            Action::Loudness { lufs } => format!("Loudness normalised to {lufs:.0} LUFS"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EditPlan {
    pub schema: String,
    pub brief: String,
    pub preset: Preset,
    #[serde(default)]
    pub target_seconds: Option<f64>,
    #[serde(default)]
    pub title: String,
    pub decisions: Vec<Decision>,
    /// Model used, warnings, validation notes.
    #[serde(default)]
    pub notes: Vec<String>,
}

impl EditPlan {
    pub fn new(brief: &str, preset: Preset) -> EditPlan {
        EditPlan { schema: SCHEMA.into(), brief: brief.into(), preset, target_seconds: None, title: String::new(), decisions: vec![], notes: vec![] }
    }
    pub fn get(&self, id: &str) -> Option<&Decision> {
        self.decisions.iter().find(|d| d.id == id)
    }
    pub fn set_status(&mut self, id: &str, s: Status) {
        if let Some(d) = self.decisions.iter_mut().find(|d| d.id == id) {
            d.status = s;
        }
    }
    /// A decision is effective if it and the segment it depends on are not rejected.
    pub fn effective(&self, d: &Decision) -> bool {
        d.active() && d.action.parent().map(|p| self.get(p).map(|s| s.active()).unwrap_or(false)).unwrap_or(true)
    }
    /// Estimated story length (sum of active segments before tightening).
    pub fn rough_duration(&self) -> f64 {
        self.decisions
            .iter()
            .filter(|d| d.active())
            .filter_map(|d| if let Action::Segment { start, end, .. } = d.action { Some(end - start) } else { None })
            .sum()
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }
    pub fn from_json(s: &str) -> anyhow::Result<EditPlan> {
        let p: EditPlan = serde_json::from_str(s)?;
        anyhow::ensure!(p.schema == SCHEMA, "unsupported plan schema {}", p.schema);
        Ok(p)
    }
}

/// Where each segment landed on the timeline: (source range, timeline start) pieces.
pub type SegmentMap = HashMap<String, Vec<(AssetId, Range, Time)>>;

/// Remove pauses and filler words inside `r` (keeping natural breathing room).
pub fn tighten_ranges(asset: &Asset, r: Range) -> Vec<Range> {
    let mut cuts: Vec<Range> = vec![];
    if let Some(an) = &asset.analysis {
        cuts.extend(an.silences.iter().cloned());
    }
    if let Some(tr) = &asset.transcript {
        let pad = Time::from_secs(0.03);
        cuts.extend(tr.filler_ranges(false).into_iter().map(|f| Range::new(f.start - pad, f.end + pad)));
        // never cut through a real word
        let words: Vec<Range> =
            tr.words_in(r).filter(|w| !crate::ai::transcript::FILLERS.contains(&w.norm().as_str())).map(|w| Range::new(w.start, w.end)).collect();
        cuts = cuts.into_iter().flat_map(|c| subtract_ranges(c, &words)).collect();
    }
    let keep = subtract_ranges(r, &merge_ranges(cuts, Time::from_secs(0.02)));
    // drop slivers and bridge tiny gaps (avoids stutter)
    let keep: Vec<Range> = merge_ranges(keep, Time::from_secs(0.12)).into_iter().filter(|k| k.duration() >= Time::from_secs(0.18)).collect();
    if keep.is_empty() {
        vec![r]
    } else {
        keep
    }
}

/// Rebuild the project's edit from a plan. Clips created by earlier plan
/// compiles are replaced; anything the user added by hand stays.
pub fn compile(plan: &EditPlan, p: &mut Project) -> SegmentMap {
    p.apply_preset(plan.preset);
    p.ensure_default_tracks();
    for t in &mut p.tracks {
        t.clips.retain(|c| c.decision.is_none());
    }
    p.texts.retain(|t| t.decision.is_none());

    let mut reframe = ReframeMode::Auto;
    let mut captions_set = false;
    let mut grade_set = false;
    for d in plan.decisions.iter().filter(|d| plan.effective(d)) {
        match &d.action {
            Action::Reframe { mode } => reframe = *mode,
            Action::Captions { preset, uppercase, emphasis } => {
                p.captions = CaptionStyle::for_preset(*preset, plan.preset.is_vertical());
                p.captions.uppercase = *uppercase;
                p.captions.emphasis = emphasis.clone();
                captions_set = true;
            }
            Action::Grade { look, exposure } => {
                p.grade = Grade::look(look);
                p.grade.exposure = *exposure;
                grade_set = true;
            }
            Action::Loudness { lufs } => {
                p.settings.loudness_lufs = *lufs;
                p.settings.normalize_loudness = true;
            }
            _ => {}
        }
    }
    if !captions_set {
        p.captions.enabled = false;
    }
    if !grade_set {
        p.grade = Grade::default();
    }
    let out_aspect = p.settings.width as f64 / p.settings.height as f64;

    // 1. story: segments in plan order on the main track
    let mut map: SegmentMap = HashMap::new();
    let mut t = p.tracks[0].clips.iter().map(|c| c.end()).max().unwrap_or(Time::ZERO);
    let fps = p.settings.fps;
    for d in plan.decisions.iter().filter(|d| d.active()) {
        let Action::Segment { asset, start, end, tighten, .. } = &d.action else { continue };
        let Some(a) = p.asset(*asset).cloned() else { continue };
        let r = Range::secs(start.max(0.0), end.min(a.info.duration.secs().max(*start + 0.05)));
        if r.duration() < edit::MIN_CLIP {
            continue;
        }
        let pieces = if *tighten { tighten_ranges(&a, r) } else { vec![r] };
        let (fit, follow) = match reframe {
            ReframeMode::Fit => (Fit::FitBlur, false),
            ReframeMode::Center => (Fit::Fill, false),
            ReframeMode::Auto => (Fit::Fill, (a.info.aspect() - out_aspect).abs() > 0.05),
        };
        for piece in pieces {
            let piece = Range::new(fps.snap(piece.start), fps.snap(piece.end));
            if piece.duration() < edit::MIN_CLIP {
                continue;
            }
            let id = p.fresh_id();
            p.tracks[0].clips.push(Clip {
                id,
                asset: *asset,
                start: t,
                src_in: piece.start,
                src_out: piece.end,
                gain_db: 0.0,
                fit,
                reframe: follow,
                zooms: vec![],
                transition_in: None,
                fade_in: Time::ZERO,
                fade_out: Time::ZERO,
                mute: false,
                decision: Some(d.id.clone()),
            });
            map.entry(d.id.clone()).or_default().push((*asset, piece, t));
            t += piece.duration();
        }
    }
    let story_end = t;

    // helper: source time within a segment → timeline time
    let locate = |map: &SegmentMap, seg: &str, src: Time| -> Option<Time> {
        let pieces = map.get(seg)?;
        for (_, r, tl) in pieces {
            if src < r.end {
                return Some(*tl + (src.max(r.start) - r.start));
            }
        }
        pieces.last().map(|(_, r, tl)| *tl + r.duration())
    };
    let seg_start = |seg: &str| -> Option<Time> {
        plan.get(seg).and_then(|d| if let Action::Segment { start, .. } = d.action { Some(Time::from_secs(start)) } else { None })
    };

    for d in plan.decisions.iter().filter(|d| plan.effective(d)) {
        match &d.action {
            Action::Zoom { segment, at, seconds, scale } => {
                let Some(s0) = seg_start(segment) else { continue };
                let Some(tl) = locate(&map, segment, s0 + Time::from_secs(*at)) else { continue };
                let dur = Time::from_secs(seconds.clamp(0.2, 10.0));
                // apply to every main-track clip the zoom overlaps
                for c in p.tracks[0].clips.iter_mut() {
                    let ov = Range::new(tl, tl + dur).intersect(&Range::new(c.start, c.end()));
                    if let Some(ov) = ov {
                        let ramp = if *scale > 1.25 { Time::ZERO } else { Time::from_secs((seconds / 4.0).min(0.3)) };
                        c.zooms.push(ZoomKey { at: ov.start - c.start, duration: ov.duration(), scale: scale.clamp(1.0, 2.0), ramp });
                    }
                }
            }
            Action::Transition { segment, kind, seconds } => {
                if let Some(pieces) = map.get(segment) {
                    let tl = pieces[0].2;
                    if tl > Time::ZERO {
                        if let Some(c) = p.tracks[0].clips.iter_mut().find(|c| c.start == tl) {
                            c.transition_in = Some(Transition { kind: *kind, duration: Time::from_secs(seconds.clamp(0.05, 1.5)) });
                        }
                    }
                }
            }
            Action::Broll { asset, src_start, segment, at, seconds } => {
                let Some(a) = p.asset(*asset).cloned() else { continue };
                let Some(s0) = seg_start(segment) else { continue };
                let Some(tl) = locate(&map, segment, s0 + Time::from_secs(*at)) else { continue };
                let mut dur = Time::from_secs(seconds.clamp(0.5, 15.0)).min(story_end - tl);
                let src_in = Time::from_secs(*src_start).clamp(Time::ZERO, a.info.duration);
                if !a.info.is_still {
                    dur = dur.min(a.info.duration - src_in);
                }
                if dur < Time::from_secs(0.4) {
                    continue;
                }
                let id = p.fresh_id();
                let clip = Clip {
                    id,
                    asset: *asset,
                    start: fps.snap(tl),
                    src_in,
                    src_out: src_in + dur,
                    gain_db: 0.0,
                    fit: if reframe == ReframeMode::Fit { Fit::FitBlur } else { Fit::Fill },
                    reframe: false,
                    zooms: vec![ZoomKey { at: Time::ZERO, duration: dur, scale: 1.06, ramp: dur }],
                    transition_in: Some(Transition { kind: TransitionKind::Dissolve, duration: Time::from_secs(0.15) }),
                    fade_in: Time::ZERO,
                    fade_out: Time::ZERO,
                    mute: true,
                    decision: Some(d.id.clone()),
                };
                edit::overwrite(p, 1, clip);
            }
            Action::Music { asset, src_start, gain_db, duck_db } => {
                let Some(a) = p.asset(*asset).cloned() else { continue };
                let mut tl = Time::ZERO;
                let mut src = Time::from_secs(*src_start).clamp(Time::ZERO, a.info.duration);
                // loop the track if the story is longer than the song
                while tl < story_end && a.info.duration > Time::from_secs(1.0) {
                    let len = (a.info.duration - src).min(story_end - tl);
                    if len < Time::from_secs(0.2) {
                        break;
                    }
                    let id = p.fresh_id();
                    let last = tl + len >= story_end;
                    p.tracks[2].clips.push(Clip {
                        id,
                        asset: *asset,
                        start: tl,
                        src_in: src,
                        src_out: src + len,
                        gain_db: *gain_db,
                        fit: Fit::Fill,
                        reframe: false,
                        zooms: vec![],
                        transition_in: None,
                        fade_in: Time::from_secs(0.4),
                        fade_out: if last { Time::from_secs(1.5).min(len) } else { Time::from_secs(0.4) },
                        mute: false,
                        decision: Some(d.id.clone()),
                    });
                    tl += len;
                    src = Time::ZERO;
                }
                p.tracks[2].ducking = if *duck_db > 0.0 { Some(Ducking { depth_db: *duck_db, ..Default::default() }) } else { None };
            }
            Action::Hook { text, seconds } => {
                let id = p.fresh_id();
                let vertical = plan.preset.is_vertical();
                p.texts.push(TextOverlay {
                    id,
                    start: Time::ZERO,
                    end: Time::from_secs(seconds.clamp(0.5, 8.0)).min(story_end.max(Time::from_secs(0.5))),
                    text: text.clone(),
                    y: if vertical { 0.2 } else { 0.15 },
                    size: if vertical { 0.034 } else { 0.06 },
                    color: [255, 255, 255],
                    boxed: true,
                    decision: Some(d.id.clone()),
                });
            }
            _ => {}
        }
    }
    for tr in &mut p.tracks {
        tr.clips.sort_by_key(|c| c.start);
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::transcript::{Transcript, Word};

    pub fn sample_project() -> Project {
        let mut p = Project::new("t", Preset::Vertical1080);
        let info = MediaInfo { duration: Time::from_secs(30.0), has_video: true, has_audio: true, width: 1920, height: 1080, ..Default::default() };
        let a = p.add_asset("talk.mp4".into(), info.clone(), AssetRole::Footage);
        let words =
            [("Hello", 0.5, 0.9), ("um", 1.0, 1.3), ("everyone.", 1.4, 2.0), ("Today", 4.0, 4.4), ("we", 4.4, 4.6), ("build", 4.6, 5.0), ("things.", 5.0, 5.6)];
        p.asset_mut(a).unwrap().transcript = Some(Transcript {
            language: "en".into(),
            model: "t".into(),
            words: words.iter().map(|(t, s, e)| Word { text: t.to_string(), start: Time::from_secs(*s), end: Time::from_secs(*e), prob: 1.0 }).collect(),
        });
        p.asset_mut(a).unwrap().analysis = Some(Analysis { silences: vec![Range::secs(2.1, 3.9)], ..Default::default() });
        let b = p.add_asset("city.mp4".into(), info.clone(), AssetRole::Broll);
        let mut minfo = info;
        minfo.duration = Time::from_secs(1.5);
        minfo.has_video = false;
        let m = p.add_asset("beat.mp3".into(), minfo, AssetRole::Music);
        let _ = (b, m);
        p
    }

    fn plan() -> EditPlan {
        let mut pl = EditPlan::new("test", Preset::Vertical1080);
        pl.decisions = vec![
            Decision::new("s1", Author::Human, "", Action::Segment { asset: 1, start: 4.0, end: 5.6, text: "Today we build things.".into(), tighten: false }),
            Decision::new("s2", Author::Human, "", Action::Segment { asset: 1, start: 0.4, end: 5.0, text: "".into(), tighten: true }),
            Decision::new("z1", Author::Human, "", Action::Zoom { segment: "s2".into(), at: 0.1, seconds: 1.0, scale: 1.2 }),
            Decision::new("b1", Author::Human, "", Action::Broll { asset: 2, src_start: 1.0, segment: "s1".into(), at: 0.5, seconds: 1.0 }),
            Decision::new("m1", Author::Human, "", Action::Music { asset: 3, src_start: 0.0, gain_db: -12.0, duck_db: 12.0 }),
            Decision::new("c1", Author::Human, "", Action::Captions { preset: CaptionPreset::BoldPop, uppercase: true, emphasis: vec![] }),
            Decision::new("t1", Author::Human, "", Action::Transition { segment: "s2".into(), kind: TransitionKind::Punch, seconds: 0.2 }),
            Decision::new("h1", Author::Human, "", Action::Hook { text: "Watch this".into(), seconds: 2.0 }),
        ];
        pl
    }

    #[test]
    fn compiles_story_overlays_and_music() {
        let mut p = sample_project();
        let pl = plan();
        let map = compile(&pl, &mut p);
        // s1 = 1.6 s; s2 tightened: pause 2.1–3.9 and "um" removed
        assert_eq!(map["s1"].len(), 1);
        assert!(map["s2"].len() >= 2, "{:?}", map["s2"]);
        let story: f64 = p.tracks[0].clips.iter().map(|c| c.duration().secs()).sum();
        assert!(story < 1.6 + 4.6 - 1.5, "story {story}");
        assert_eq!(p.tracks[1].clips.len(), 1);
        assert!(p.tracks[1].clips[0].mute);
        // music loops (1.5 s song) to cover the story
        assert!(p.tracks[2].clips.len() >= 2);
        assert_eq!(p.tracks[2].clips.last().unwrap().end(), p.tracks[0].clips.last().unwrap().end());
        assert!(p.tracks[0].clips.iter().any(|c| !c.zooms.is_empty()));
        assert!(p.tracks[0].clips.iter().any(|c| c.transition_in.is_some()));
        assert_eq!(p.texts.len(), 1);
        assert!(p.captions.enabled);
        // reframe is automatic for 16:9 → 9:16
        assert!(p.tracks[0].clips.iter().all(|c| c.reframe));
        // JSON round-trip of the contract
        let back = EditPlan::from_json(&pl.to_json()).unwrap();
        assert_eq!(back.decisions.len(), pl.decisions.len());
    }

    #[test]
    fn rejecting_a_segment_drops_its_dependents() {
        let mut p = sample_project();
        let mut pl = plan();
        pl.set_status("s2", Status::Rejected);
        compile(&pl, &mut p);
        assert!(p.tracks[0].clips.iter().all(|c| c.zooms.is_empty()));
        assert!(p.tracks[0].clips.iter().all(|c| c.decision.as_deref() == Some("s1")));
        // recompiling is idempotent
        compile(&pl, &mut p);
        assert_eq!(p.tracks[0].clips.len(), 1);
    }
}
