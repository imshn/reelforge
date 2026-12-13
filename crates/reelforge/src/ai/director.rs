//! The AI director: footage + brief → edit plan.
//!
//! With a local LLM (Ollama) the director writes the plan from a structured
//! "footage report" (every spoken moment with timing, energy and pace, plus the
//! b-roll and music library). Output is schema-constrained JSON that we then
//! validate and map back to exact, word-aligned source times. Without an LLM a
//! deterministic heuristic director produces a sensible plan from the same
//! report, so the editor always works offline.

use crate::ai::ollama::Ollama;
use crate::ai::transcript::{normalize, FILLERS};
use crate::dsp::image::srgb_to_linear;
use crate::plan::*;
use crate::project::*;
use anyhow::{anyhow, Result};
use serde_json::{json, Value};

/// What the user asked for, parsed from free text.
#[derive(Clone, Debug)]
pub struct Brief {
    pub text: String,
    pub preset: Preset,
    pub target_seconds: Option<f64>,
    /// 0 = calm, 1 = normal, 2 = high energy.
    pub energy: u8,
    pub music: bool,
    pub captions: bool,
    pub chronological: bool,
}

impl Brief {
    pub fn parse(text: &str, preset_hint: Option<Preset>) -> Brief {
        let l = text.to_lowercase();
        let has = |ks: &[&str]| ks.iter().any(|k| l.contains(k));
        let vertical = has(&["reel", "short", "tiktok", "vertical", "9:16", "story"]);
        let preset = preset_hint.unwrap_or(if vertical {
            Preset::Vertical1080
        } else if has(&["youtube", "long", "16:9", "landscape", "podcast"]) {
            Preset::Landscape1080
        } else {
            Preset::Vertical1080
        });
        let mut target = None;
        let toks: Vec<&str> = l.split(|c: char| !(c.is_alphanumeric() || c == '.')).filter(|s| !s.is_empty()).collect();
        for (i, t) in toks.iter().enumerate() {
            let num_unit = |n: &str, unit: &str| -> Option<f64> {
                let v: f64 = n.parse().ok()?;
                if unit.starts_with("min") || unit == "m" {
                    Some(v * 60.0)
                } else if unit.starts_with("s") {
                    Some(v)
                } else {
                    None
                }
            };
            // "60s", "1.5min"
            let split = t.find(|c: char| c.is_alphabetic());
            if let Some(k) = split {
                if k > 0 {
                    if let Some(v) = num_unit(&t[..k], &t[k..]) {
                        target = Some(target.map_or(v, |x: f64| x.max(v)));
                    }
                }
            }
            if let Some(next) = toks.get(i + 1) {
                if let Some(v) = num_unit(t, next) {
                    target = Some(target.map_or(v, |x: f64| x.max(v)));
                }
            }
        }
        if target.map(|t| t < 5.0).unwrap_or(false) {
            target = None;
        }
        if target.is_none() && preset.is_vertical() {
            target = Some(45.0);
        }
        let energy = if has(&["punchy", "energy", "energetic", "fast", "hype", "viral", "dynamic", "tiktok"]) {
            2
        } else if has(&["calm", "slow", "chill", "documentary", "cinematic", "relaxed"]) {
            0
        } else {
            1
        };
        Brief {
            text: text.to_string(),
            preset,
            target_seconds: target,
            energy,
            music: !has(&["no music", "without music"]),
            captions: !has(&["no captions", "no subtitles", "without captions"]),
            chronological: has(&["chronological", "in order", "keep order", "full", "podcast", "long-form", "long form"]) || !preset.is_vertical(),
        }
    }
}

/// One spoken moment (a sentence) or, for silent footage, a visual chunk.
#[derive(Clone, Debug)]
pub struct Moment {
    pub id: usize,
    pub asset: AssetId,
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// Energy relative to the asset's median, dB.
    pub energy_db: f32,
    pub words_per_sec: f32,
    pub filler_ratio: f32,
    pub score: f32,
    /// Word timings inside the moment (for word-accurate zooms).
    pub words: Vec<(String, f64, f64)>,
}

const HOOK_WORDS: &[&str] = &[
    "secret", "mistake", "never", "always", "best", "worst", "why", "how", "stop", "nobody", "everyone", "truth", "money", "free", "first", "biggest", "crazy",
    "insane", "actually", "instead", "wrong", "problem", "hack", "easy", "fast", "you",
];
const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "is", "it", "this", "that", "with", "as", "at", "be", "are", "was", "i", "you", "we",
    "they", "so", "my", "your", "our", "just", "like", "really", "very", "can", "do", "have", "has", "if", "then", "there", "what", "when",
];

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Build the footage report: every usable moment across footage assets.
pub fn moments(p: &Project) -> Vec<Moment> {
    let mut out = vec![];
    for a in p.assets.iter().filter(|a| a.role == AssetRole::Footage) {
        let an = a.analysis.clone().unwrap_or_default();
        let med = median(an.energy_db.iter().cloned().filter(|e| *e > -60.0).collect());
        if let Some(tr) = &a.transcript {
            for s in tr.sentences() {
                let ws = &tr.words[s.words.0..s.words.1];
                let fill = ws.iter().filter(|w| FILLERS.contains(&w.norm().as_str())).count();
                let dur = s.duration().secs().max(0.1);
                let r = crate::time::Range::new(s.start, s.end);
                out.push(Moment {
                    id: out.len() + 1,
                    asset: a.id,
                    start: s.start.secs(),
                    end: s.end.secs(),
                    text: s.text.clone(),
                    energy_db: an.energy_in(r) - med,
                    words_per_sec: (ws.len() - fill) as f32 / dur as f32,
                    filler_ratio: fill as f32 / ws.len().max(1) as f32,
                    score: 0.0,
                    words: ws.iter().map(|w| (w.text.clone(), w.start.secs(), w.end.secs())).collect(),
                });
            }
        } else {
            // no speech: chunk between shot changes, max 6 s
            let mut bounds: Vec<f64> = vec![0.0];
            bounds.extend(an.scenes.iter().map(|t| t.secs()));
            bounds.push(a.info.duration.secs());
            for w in bounds.windows(2) {
                let mut s = w[0];
                while w[1] - s > 0.8 {
                    let e = (s + 6.0).min(w[1]);
                    let r = crate::time::Range::secs(s, e);
                    out.push(Moment {
                        id: out.len() + 1,
                        asset: a.id,
                        start: s,
                        end: e,
                        text: "(no speech)".into(),
                        energy_db: an.energy_in(r) - med,
                        words_per_sec: 0.0,
                        filler_ratio: 0.0,
                        score: 0.0,
                        words: vec![],
                    });
                    s = e;
                }
            }
        }
    }
    score_moments(&mut out);
    out
}

fn score_moments(ms: &mut [Moment]) {
    let n = ms.len().max(1) as f32;
    let mean_e = ms.iter().map(|m| m.energy_db).sum::<f32>() / n;
    let sd_e = (ms.iter().map(|m| (m.energy_db - mean_e).powi(2)).sum::<f32>() / n).sqrt().max(1.0);
    let mean_w = ms.iter().map(|m| m.words_per_sec).sum::<f32>() / n;
    let sd_w = (ms.iter().map(|m| (m.words_per_sec - mean_w).powi(2)).sum::<f32>() / n).sqrt().max(0.3);
    for m in ms.iter_mut() {
        let norm: Vec<String> = m.text.split_whitespace().map(normalize).collect();
        let hooks = norm.iter().filter(|w| HOOK_WORDS.contains(&w.as_str())).count() as f32;
        let has_num = m.text.chars().any(|c| c.is_ascii_digit())
            || norm.iter().any(|w| ["one", "two", "three", "five", "ten", "hundred", "thousand", "million"].contains(&w.as_str()));
        let q = m.text.trim_end().ends_with('?');
        let len = norm.len();
        let dur = (m.end - m.start) as f32;
        m.score = 0.45 * (m.energy_db - mean_e) / sd_e
            + 0.3 * (m.words_per_sec - mean_w) / sd_w
            + 0.35 * hooks.min(3.0)
            + if q { 0.5 } else { 0.0 }
            + if has_num { 0.3 } else { 0.0 }
            - 1.5 * m.filler_ratio
            - if len < 4 && m.text != "(no speech)" { 0.8 } else { 0.0 }
            - if dur > 20.0 { 0.5 } else { 0.0 };
    }
}

/// Group selected moment ids (in the desired order) into contiguous segment runs.
fn runs(sel: &[usize], ms: &[Moment]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![];
    for &id in sel {
        if let Some(last) = out.last_mut() {
            let prev = *last.last().unwrap();
            let (a, b) = (&ms[prev - 1], &ms[id - 1]);
            if id == prev + 1 && a.asset == b.asset && b.start - a.end < 1.5 {
                last.push(id);
                continue;
            }
        }
        out.push(vec![id]);
    }
    out
}

fn segment_for(run: &[usize], ms: &[Moment], tighten: bool) -> Action {
    let a = &ms[run[0] - 1];
    let b = &ms[run[run.len() - 1] - 1];
    let text = run.iter().map(|&i| ms[i - 1].text.as_str()).collect::<Vec<_>>().join(" ");
    Action::Segment { asset: a.asset, start: (a.start - 0.08).max(0.0), end: b.end + 0.15, text, tighten }
}

fn content_words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_lowercase())
        .filter(|w| w.len() > 2 && !STOP.contains(&w.as_str()))
        .map(|w| w.trim_end_matches('s').to_string())
        .collect()
}

/// Music level so the bed sits ~12 LU under the dialogue before ducking.
fn music_gain(p: &Project, music: &Asset) -> f32 {
    let speech: Vec<f32> =
        p.assets.iter().filter(|a| a.role == AssetRole::Footage).filter_map(|a| a.analysis.as_ref().map(|x| x.loudness_lufs)).filter(|l| *l > -60.0).collect();
    let speech = if speech.is_empty() { -20.0 } else { speech.iter().sum::<f32>() / speech.len() as f32 };
    let m = music.analysis.as_ref().map(|x| x.loudness_lufs).filter(|l| *l > -60.0).unwrap_or(-12.0);
    ((speech - 12.0) - m).clamp(-36.0, 6.0)
}

/// Exposure (stops) that brings median brightness to a pleasant mid level.
fn auto_exposure(p: &Project) -> f32 {
    let l: Vec<f32> =
        p.assets.iter().filter(|a| a.role == AssetRole::Footage).filter_map(|a| a.analysis.as_ref().map(|x| x.mean_luma)).filter(|l| *l > 0.02).collect();
    if l.is_empty() {
        return 0.0;
    }
    let m = l.iter().sum::<f32>() / l.len() as f32;
    let e = (srgb_to_linear(0.46) / srgb_to_linear(m)).log2();
    // only correct clearly under/over-exposed footage, and gently
    // dark backgrounds are normal for talking heads, so correct at most half a stop
    if e.abs() < 0.4 {
        0.0
    } else {
        (e * 0.5).clamp(-0.5, 0.5)
    }
}

/// Turn selected segments plus styling choices into a full plan.
#[allow(clippy::too_many_arguments)]
fn assemble(
    p: &Project,
    brief: &Brief,
    ms: &[Moment],
    seg_runs: Vec<(Vec<usize>, String)>,
    zooms: Vec<(usize, Option<String>, f32, String)>,
    broll: Vec<(usize, AssetId, String)>,
    music: Option<(AssetId, String)>,
    captions: Option<CaptionPreset>,
    emphasis: Vec<String>,
    transition: Option<TransitionKind>,
    look: &str,
    tighten: bool,
    hook: Option<String>,
    title: String,
    by: Author,
) -> EditPlan {
    let mut plan = EditPlan::new(&brief.text, brief.preset);
    plan.target_seconds = brief.target_seconds;
    plan.title = title;
    let mut seg_of: std::collections::HashMap<usize, String> = Default::default();
    for (k, (run, reason)) in seg_runs.iter().enumerate() {
        let id = format!("cut-{}", k + 1);
        for &m in run {
            seg_of.insert(m, id.clone());
        }
        plan.decisions.push(Decision::new(&id, by, reason, segment_for(run, ms, tighten)));
    }
    if let Some(h) = hook.filter(|h| !h.trim().is_empty()) {
        plan.decisions.push(Decision::new(
            "hook",
            by,
            "On-screen hook so viewers know why to keep watching in the first seconds",
            Action::Hook { text: h, seconds: 2.5 },
        ));
    }
    let starts: std::collections::HashMap<String, f64> =
        plan.decisions.iter().filter_map(|d| plan_seg_start(&plan, &d.id).map(|s| (d.id.clone(), s))).collect();
    let seg_start = |id: &str| starts.get(id).copied();
    let mut zi = 0;
    let mut zd: Vec<Decision> = vec![];
    for (m, word, scale, reason) in zooms {
        let Some(seg) = seg_of.get(&m) else { continue };
        let mo = &ms[m - 1];
        let Some(s0) = seg_start(seg) else { continue };
        let at_word = word.as_ref().and_then(|w| mo.words.iter().find(|(t, _, _)| normalize(t) == normalize(w)).map(|x| x.1));
        let at = at_word.unwrap_or(mo.start);
        zi += 1;
        zd.push(Decision::new(
            format!("zoom-{zi}"),
            by,
            reason,
            Action::Zoom { segment: seg.clone(), at: (at - s0).max(0.0), seconds: (mo.end - at).clamp(0.6, 2.2), scale: scale.clamp(1.05, 1.4) },
        ));
    }
    plan.decisions.extend(zd);
    let mut bi = 0;
    let mut bd = vec![];
    for (m, asset, reason) in broll {
        let Some(seg) = seg_of.get(&m) else { continue };
        let Some(a) = p.asset(asset) else { continue };
        if a.role != AssetRole::Broll {
            continue;
        }
        let mo = &ms[m - 1];
        let Some(s0) = seg_start(seg) else { continue };
        let secs = (mo.end - mo.start).clamp(1.5, 4.0);
        let src_start = if a.info.is_still { 0.0 } else { ((a.info.duration.secs() - secs) / 2.0).max(0.0) };
        bi += 1;
        bd.push(Decision::new(
            format!("broll-{bi}"),
            by,
            reason,
            Action::Broll { asset, src_start, segment: seg.clone(), at: (mo.start - s0 + 0.25).max(0.0), seconds: secs },
        ));
    }
    plan.decisions.extend(bd);
    if let Some(kind) = transition {
        let segs: Vec<String> = plan.decisions.iter().filter(|d| matches!(d.action, Action::Segment { .. })).map(|d| d.id.clone()).collect();
        let every = if brief.energy >= 2 { 2 } else { 3 };
        for (i, s) in segs.iter().enumerate().skip(1) {
            if i % every == 1 || segs.len() <= 3 {
                let secs = match kind {
                    TransitionKind::Dissolve => 0.35,
                    TransitionKind::DipBlack => 0.4,
                    TransitionKind::Flash => 0.18,
                    TransitionKind::Punch => 0.22,
                };
                plan.decisions.push(Decision::new(
                    format!("trans-{i}"),
                    by,
                    "Marks the change of topic and keeps momentum",
                    Action::Transition { segment: s.clone(), kind, seconds: secs },
                ));
            }
        }
    }
    if let Some((m, reason)) = music {
        if let Some(a) = p.asset(m) {
            plan.decisions.push(Decision::new(
                "music",
                by,
                reason,
                Action::Music { asset: m, src_start: 0.0, gain_db: music_gain(p, a), duck_db: if brief.energy >= 2 { 8.0 } else { 10.0 } },
            ));
        }
    }
    if let Some(c) = captions {
        plan.decisions.push(Decision::new(
            "captions",
            by,
            "Most viewers watch muted; word-by-word captions hold attention",
            Action::Captions { preset: c, uppercase: c == CaptionPreset::BoldPop, emphasis },
        ));
    }
    let footage_aspect = p.assets.iter().find(|a| a.role == AssetRole::Footage).map(|a| a.info.aspect()).unwrap_or(16.0 / 9.0);
    let out_aspect = {
        let s = brief.preset.settings();
        s.width as f64 / s.height as f64
    };
    let mode = ReframeMode::Auto;
    if (footage_aspect - out_aspect).abs() > 0.05 {
        plan.decisions.push(Decision::new(
            "reframe",
            by,
            "Source and output shapes differ; follow the speaker so the crop stays on them",
            Action::Reframe { mode },
        ));
    }
    let exp = auto_exposure(p);
    plan.decisions.push(Decision::new(
        "grade",
        by,
        if exp != 0.0 { "Footage is under/over-exposed; balanced exposure and a light look" } else { "Light look to match the tone of the brief" },
        Action::Grade { look: look.to_string(), exposure: exp },
    ));
    let lufs = p.settings.loudness_lufs.min(-9.0);
    plan.decisions.push(Decision::new(
        "loudness",
        by,
        "Platforms normalise to about -14 LUFS; matching it avoids being turned down or sounding quiet",
        Action::Loudness { lufs: if lufs.is_finite() { -14.0 } else { -14.0 } },
    ));
    plan
}

fn plan_seg_start(plan: &EditPlan, id: &str) -> Option<f64> {
    plan.get(id).and_then(|d| if let Action::Segment { start, .. } = d.action { Some(start) } else { None })
}

/// Deterministic director — works with no model at all.
pub fn heuristic_plan(p: &Project, brief: &Brief) -> EditPlan {
    let ms = moments(p);
    let mut notes = vec![];
    if ms.is_empty() {
        let mut plan = EditPlan::new(&brief.text, brief.preset);
        plan.notes.push("No footage to edit: import a clip with the Footage role.".into());
        return plan;
    }
    let total: f64 = ms.iter().map(|m| m.end - m.start).sum();
    let target = brief.target_seconds.unwrap_or(total).min(total);
    // drop junk first: hesitations ("Um, yeah."), filler-heavy and very weak lines
    let junk = |m: &Moment| {
        let real = m.text.split_whitespace().filter(|w| !FILLERS.contains(&normalize(w).as_str())).count();
        m.text != "(no speech)" && (real < 3 || m.filler_ratio >= 0.5 || m.score < -2.0)
    };
    let mut order: Vec<usize> = (1..=ms.len()).filter(|&i| !junk(&ms[i - 1]) || ms.len() < 3).collect();
    let selected: Vec<usize> = if brief.target_seconds.is_none() {
        // long-form: keep everything that isn't junk, in order
        order
    } else {
        order.sort_by(|a, b| ms[*b - 1].score.partial_cmp(&ms[*a - 1].score).unwrap());
        let mut sel = vec![];
        let mut dur = 0.0;
        for i in order {
            let d = ms[i - 1].end - ms[i - 1].start;
            if dur + d > target * 1.08 && dur > target * 0.6 {
                continue;
            }
            sel.push(i);
            dur += d;
            if dur >= target * 0.95 {
                break;
            }
        }
        sel.sort();
        sel
    };
    if selected.is_empty() {
        let mut plan = EditPlan::new(&brief.text, brief.preset);
        plan.notes.push("Nothing usable found in the footage.".into());
        return plan;
    }
    // hook: strongest short line goes first
    let mut seq = selected.clone();
    if !brief.chronological && seq.len() > 2 {
        let best = *seq
            .iter()
            .filter(|&&i| ms[i - 1].end - ms[i - 1].start <= 8.0)
            .max_by(|a, b| ms[**a - 1].score.partial_cmp(&ms[**b - 1].score).unwrap())
            .unwrap_or(&seq[0]);
        if best != seq[0] && ms[best - 1].score > ms[seq[0] - 1].score + 0.3 {
            seq.retain(|&i| i != best);
            seq.insert(0, best);
            notes.push(format!("Opened with moment #{best} as the hook (strongest short line)."));
        }
    }
    let seg_runs: Vec<(Vec<usize>, String)> = runs(&seq, &ms)
        .into_iter()
        .enumerate()
        .map(|(k, r)| {
            let why = if k == 0 && r[0] != selected[0] {
                "Strongest short line, moved up front as the hook".to_string()
            } else {
                format!("High-signal moment (score {:.1})", r.iter().map(|&i| ms[i - 1].score).fold(f32::MIN, f32::max))
            };
            (r, why)
        })
        .collect();
    // zooms on emphasised words
    let mut zooms = vec![];
    let every = match brief.energy {
        2 => 1,
        1 => 2,
        _ => 4,
    };
    for (k, &m) in seq.iter().enumerate() {
        let mo = &ms[m - 1];
        if k % every != 0 || mo.end - mo.start < 1.5 || mo.words.is_empty() {
            continue;
        }
        let w = mo
            .words
            .iter()
            .find(|(t, _, _)| HOOK_WORDS.contains(&normalize(t).as_str()) || t.chars().any(|c| c.is_ascii_digit()))
            .or_else(|| mo.words.get(mo.words.len() / 2))
            .map(|x| x.0.clone());
        let scale = if brief.energy >= 2 {
            if k % 2 == 0 {
                1.18
            } else {
                1.1
            }
        } else {
            1.08
        };
        zooms.push((m, w, scale, "Punch-in on the key word to add emphasis and reset attention".to_string()));
    }
    // b-roll by keyword overlap with descriptions / file names
    let broll_assets: Vec<&Asset> = p.assets.iter().filter(|a| a.role == AssetRole::Broll).collect();
    let mut broll = vec![];
    let mut last_t = -100.0;
    let mut used: Vec<AssetId> = vec![];
    for &m in &seq {
        let mo = &ms[m - 1];
        let words = content_words(&mo.text);
        let best = broll_assets
            .iter()
            .filter(|a| !used.contains(&a.id) || broll_assets.len() <= used.len())
            .map(|a| {
                let desc = format!("{} {}", a.name, a.description.clone().unwrap_or_default());
                let dw = content_words(&desc);
                (a.id, words.iter().filter(|w| dw.contains(w)).count())
            })
            .max_by_key(|x| x.1);
        if let Some((id, overlap)) = best {
            if overlap >= 1 && mo.start - last_t > 6.0 {
                broll.push((m, id, format!("The line mentions what this clip shows ({} matching words)", overlap)));
                used.push(id);
                last_t = mo.start;
            }
        }
    }
    let music = if brief.music {
        p.assets.iter().find(|a| a.role == AssetRole::Music).map(|a| (a.id, "Music bed for pace; ducked automatically under speech".to_string()))
    } else {
        None
    };
    let captions = if brief.captions { Some(if brief.preset.is_vertical() { CaptionPreset::BoldPop } else { CaptionPreset::Clean }) } else { None };
    let emphasis: Vec<String> =
        seq.iter().flat_map(|&m| ms[m - 1].words.iter().map(|w| normalize(&w.0))).filter(|w| HOOK_WORDS.contains(&w.as_str()) && w != "you").take(12).collect();
    let transition = match brief.energy {
        2 => Some(TransitionKind::Punch),
        0 => Some(TransitionKind::Dissolve),
        _ => None,
    };
    let look = match brief.energy {
        2 => "punchy",
        0 => "cinematic",
        _ => "natural",
    };
    let mut plan = assemble(p, brief, &ms, seg_runs, zooms, broll, music, captions, emphasis, transition, look, true, None, String::new(), Author::Heuristic);
    plan.notes.extend(notes);
    plan.notes.push("Planned by the built-in heuristic director (no LLM).".into());
    plan
}

fn llm_schema(n_moments: usize) -> Value {
    let _ = n_moments;
    json!({
      "type": "object",
      "properties": {
        "title": {"type": "string"},
        "hook_text": {"type": "string"},
        "segments": {"type": "array", "items": {"type": "object", "properties": {"moment_ids": {"type": "array", "items": {"type": "integer"}}, "reason": {"type": "string"}}, "required": ["moment_ids", "reason"]}},
        "zooms": {"type": "array", "items": {"type": "object", "properties": {"moment_id": {"type": "integer"}, "word": {"type": "string"}, "scale": {"type": "number"}, "reason": {"type": "string"}}, "required": ["moment_id", "word", "scale", "reason"]}},
        "broll": {"type": "array", "items": {"type": "object", "properties": {"moment_id": {"type": "integer"}, "asset_id": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["moment_id", "asset_id", "reason"]}},
        "music_asset_id": {"type": "integer"},
        "music_reason": {"type": "string"},
        "caption_style": {"type": "string", "enum": ["bold_pop", "clean", "karaoke", "none"]},
        "emphasis_words": {"type": "array", "items": {"type": "string"}},
        "transition": {"type": "string", "enum": ["cut", "punch", "dissolve", "flash", "dip_black"]},
        "look": {"type": "string", "enum": ["natural", "punchy", "warm", "cool", "cinematic", "bw"]},
        "tighten": {"type": "boolean"}
      },
      "required": ["title", "hook_text", "segments", "zooms", "broll", "music_asset_id", "music_reason", "caption_style", "emphasis_words", "transition", "look", "tighten"]
    })
}

const SYSTEM: &str = "You are an elite short-form and YouTube video editor. You edit by choosing which spoken moments to keep and in what order, then add punch-ins, b-roll, music, captions and a look. Rules: \
1) Open with the strongest hook (a bold claim, question, number or payoff) within the first 2 seconds; you may move a later moment to the start. \
2) Keep complete thoughts; never keep a moment that depends on context you cut. \
3) Respect the target duration (sum of kept moment lengths) within about 10%. \
4) Cut rambling, repetition, filler and weak moments. For long-form keep chronological order and most content. \
5) Zoom on emphasised words (scale 1.08-1.25), at most one zoom per moment. \
6) Use b-roll only when the clip's description matches what is being said. Use asset ids from the library. \
7) music_asset_id is -1 for no music. \
8) hook_text is a short on-screen title (max 7 words), or empty. Explain each choice briefly in `reason`. Reply with JSON only.";

/// Build the footage report the LLM sees.
pub fn footage_report(p: &Project, ms: &[Moment], brief: &Brief) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "BRIEF: {}\nOUTPUT: {} | target duration: {}\n\n",
        brief.text,
        brief.preset.label(),
        brief.target_seconds.map(|t| format!("{t:.0} s")).unwrap_or_else(|| "keep what is good (long-form)".into())
    ));
    s.push_str("MOMENTS (id [file start-end s | energy vs median | words/s | filler%] text):\n");
    for m in ms {
        let t: String = m.text.chars().take(220).collect();
        s.push_str(&format!(
            "#{} [{} {:.1}-{:.1} | {:+.0}dB | {:.1}w/s | {:.0}%] {}\n",
            m.id,
            m.asset,
            m.start,
            m.end,
            m.energy_db,
            m.words_per_sec,
            m.filler_ratio * 100.0,
            t
        ));
    }
    let br: Vec<&Asset> = p.assets.iter().filter(|a| a.role == AssetRole::Broll).collect();
    if !br.is_empty() {
        s.push_str("\nB-ROLL LIBRARY (asset_id: name, length, description):\n");
        for a in br {
            s.push_str(&format!("{}: {} ({:.1}s) {}\n", a.id, a.name, a.info.duration.secs(), a.description.clone().unwrap_or_default()));
        }
    }
    let mu: Vec<&Asset> = p.assets.iter().filter(|a| a.role == AssetRole::Music).collect();
    if !mu.is_empty() {
        s.push_str("\nMUSIC LIBRARY (asset_id: name, length, tempo):\n");
        for a in mu {
            s.push_str(&format!(
                "{}: {} ({:.0}s, {} BPM)\n",
                a.id,
                a.name,
                a.info.duration.secs(),
                a.bpm.map(|b| format!("{b:.0}")).unwrap_or_else(|| "?".into())
            ));
        }
    }
    s
}

/// Map the LLM's JSON onto a validated plan.
pub fn plan_from_llm(p: &Project, brief: &Brief, ms: &[Moment], v: &Value, model: &str) -> Result<EditPlan> {
    let valid = |id: i64| id >= 1 && (id as usize) <= ms.len();
    let mut seen = std::collections::HashSet::new();
    let mut seq: Vec<(Vec<usize>, String)> = vec![];
    for seg in v["segments"].as_array().ok_or_else(|| anyhow!("plan has no segments"))? {
        let reason = seg["reason"].as_str().unwrap_or("").to_string();
        let mut ids: Vec<usize> =
            seg["moment_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).filter(|&x| valid(x)).map(|x| x as usize).collect()).unwrap_or_default();
        ids.retain(|i| seen.insert(*i));
        ids.sort();
        for r in runs(&ids, ms) {
            seq.push((r, reason.clone()));
        }
    }
    if seq.is_empty() {
        return Err(anyhow!("the model kept no valid moments"));
    }
    let mut notes = vec![format!("Planned by local LLM {model}.")];
    // enforce the duration target by dropping the weakest later segments
    if let Some(target) = brief.target_seconds {
        let dur = |seq: &Vec<(Vec<usize>, String)>| seq.iter().flat_map(|(r, _)| r.iter()).map(|&i| ms[i - 1].end - ms[i - 1].start).sum::<f64>();
        while dur(&seq) > target * 1.2 && seq.len() > 1 {
            let (k, _) = seq
                .iter()
                .enumerate()
                .skip(1)
                .min_by(|a, b| {
                    let sa = a.1 .0.iter().map(|&i| ms[i - 1].score).sum::<f32>() / a.1 .0.len() as f32;
                    let sb = b.1 .0.iter().map(|&i| ms[i - 1].score).sum::<f32>() / b.1 .0.len() as f32;
                    sa.partial_cmp(&sb).unwrap()
                })
                .unwrap();
            seq.remove(k);
            notes.push("Dropped a weaker segment to stay near the target length.".into());
        }
    }
    let zooms = v["zooms"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|z| z["moment_id"].as_i64().map(valid).unwrap_or(false))
        .map(|z| {
            (
                z["moment_id"].as_i64().unwrap() as usize,
                z["word"].as_str().map(String::from),
                z["scale"].as_f64().unwrap_or(1.15) as f32,
                z["reason"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    let broll = v["broll"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|b| b["moment_id"].as_i64().map(valid).unwrap_or(false))
        .filter_map(|b| Some((b["moment_id"].as_i64()? as usize, b["asset_id"].as_i64()? as AssetId, b["reason"].as_str().unwrap_or("").to_string())))
        .collect();
    let music_id = v["music_asset_id"].as_i64().unwrap_or(-1);
    let music = if music_id > 0 && brief.music && p.asset(music_id as AssetId).map(|a| a.role == AssetRole::Music).unwrap_or(false) {
        Some((music_id as AssetId, v["music_reason"].as_str().unwrap_or("").to_string()))
    } else {
        None
    };
    let captions = match v["caption_style"].as_str() {
        Some("none") => None,
        Some("clean") => Some(CaptionPreset::Clean),
        Some("karaoke") => Some(CaptionPreset::Karaoke),
        _ => Some(CaptionPreset::BoldPop),
    }
    .filter(|_| brief.captions);
    let emphasis = v["emphasis_words"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).take(20).collect()).unwrap_or_default();
    let transition = match v["transition"].as_str() {
        Some("punch") => Some(TransitionKind::Punch),
        Some("dissolve") => Some(TransitionKind::Dissolve),
        Some("flash") => Some(TransitionKind::Flash),
        Some("dip_black") => Some(TransitionKind::DipBlack),
        _ => None,
    };
    let look = v["look"].as_str().unwrap_or("natural").to_string();
    let tighten = v["tighten"].as_bool().unwrap_or(true);
    let hook = v["hook_text"].as_str().map(String::from);
    let title = v["title"].as_str().unwrap_or("").to_string();
    let mut plan = assemble(p, brief, ms, seq, zooms, broll, music, captions, emphasis, transition, &look, tighten, hook, title, Author::Llm);
    plan.notes.extend(notes);
    Ok(plan)
}

/// Ask the local LLM for a plan.
pub fn llm_plan(p: &Project, brief: &Brief, o: &Ollama, extra: Option<&str>) -> Result<EditPlan> {
    let ms = moments(p);
    if ms.is_empty() {
        return Err(anyhow!("no footage moments to edit"));
    }
    let model = o.text_model()?;
    let mut user = footage_report(p, &ms, brief);
    if let Some(x) = extra {
        user.push_str("\n");
        user.push_str(x);
    }
    let v = o.chat_json(&model, SYSTEM, &user, &llm_schema(ms.len()), &[])?;
    plan_from_llm(p, brief, &ms, &v, &model)
}

/// Plan with the LLM when available, otherwise (or on failure) heuristically.
pub fn direct(p: &Project, brief: &Brief, o: Option<&Ollama>) -> EditPlan {
    if let Some(o) = o {
        match llm_plan(p, brief, o, None) {
            Ok(plan) => return plan,
            Err(e) => {
                let mut plan = heuristic_plan(p, brief);
                plan.notes.insert(0, format!("LLM unavailable ({e}); used the heuristic director."));
                return plan;
            }
        }
    }
    heuristic_plan(p, brief)
}

/// Re-plan with a follow-up instruction ("tighten the middle", "more energy",
/// or about one decision). Decisions the user already approved survive when
/// the new plan contains the same decision.
pub fn revise(p: &Project, plan: &EditPlan, instruction: &str, focus: Option<&str>, o: Option<&Ollama>) -> EditPlan {
    let mut brief = Brief::parse(&plan.brief, Some(plan.preset));
    brief.target_seconds = plan.target_seconds;
    let l = instruction.to_lowercase();
    let has = |ks: &[&str]| ks.iter().any(|k| l.contains(k));
    if has(&["shorter", "tighten", "too long", "cut more", "faster"]) {
        brief.target_seconds = Some(brief.target_seconds.unwrap_or(plan.rough_duration()) * 0.8);
    }
    if has(&["longer", "too short", "keep more"]) {
        brief.target_seconds = Some(brief.target_seconds.unwrap_or(plan.rough_duration()) * 1.25);
    }
    if has(&["more energy", "punchier", "hype", "faster pace", "more zoom"]) {
        brief.energy = 2;
    }
    if has(&["calmer", "less zoom", "slower", "chill"]) {
        brief.energy = 0;
    }
    if has(&["no music", "remove music", "without music"]) {
        brief.music = false;
    }
    if has(&["no captions", "remove captions"]) {
        brief.captions = false;
    }
    let current: Vec<String> = plan
        .decisions
        .iter()
        .map(|d| {
            format!(
                "{} [{}] {}{}",
                d.id,
                match d.status {
                    Status::Approved => "approved",
                    Status::Rejected => "rejected",
                    Status::Proposed => "proposed",
                },
                d.summary(Some(p)),
                if d.reason.is_empty() { String::new() } else { format!(" — because: {}", d.reason) }
            )
        })
        .collect();
    let extra = format!(
        "CURRENT EDIT:\n{}\n\nCHANGE REQUEST{}: {}\nKeep everything that was approved unless the request says otherwise; do not bring back rejected decisions.",
        current.join("\n"),
        focus.map(|f| format!(" (about decision {f}: {})", plan.get(f).map(|d| d.summary(Some(p))).unwrap_or_default())).unwrap_or_default(),
        instruction
    );
    let mut new = match o.map(|o| llm_plan(p, &brief, o, Some(&extra))) {
        Some(Ok(pl)) => pl,
        Some(Err(e)) => {
            let mut pl = heuristic_plan(p, &brief);
            pl.notes.insert(0, format!("LLM unavailable ({e}); revised heuristically."));
            pl
        }
        None => heuristic_plan(p, &brief),
    };
    new.brief = plan.brief.clone();
    // carry over review decisions for identical actions
    for d in &mut new.decisions {
        if let Some(old) = plan.decisions.iter().find(|o| o.action == d.action) {
            d.status = old.status;
        }
    }
    // a rejected action stays rejected
    new.decisions.retain(|d| d.status != Status::Rejected || plan.decisions.iter().any(|o| o.id == d.id));
    new.notes.push(format!("Revised: “{instruction}”"));
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::transcript::{Transcript, Word};
    use crate::time::Time;

    fn project() -> Project {
        let mut p = Project::new("t", Preset::Vertical1080);
        let info = MediaInfo { duration: Time::from_secs(120.0), has_video: true, has_audio: true, width: 1920, height: 1080, ..Default::default() };
        let a = p.add_asset("talk.mp4".into(), info.clone(), AssetRole::Footage);
        let lines = [
            "So um today I want to talk about uh some stuff.",
            "Here is the biggest mistake everyone makes with money?",
            "Um yeah.",
            "You should never invest money you need in the next three years.",
            "The secret is to automate it on payday so you never see it.",
            "Anyway that's about it I guess.",
        ];
        let mut words = vec![];
        let mut t = 1.0;
        for l in lines {
            for w in l.split(' ') {
                words.push(Word { text: w.into(), start: Time::from_secs(t), end: Time::from_secs(t + 0.3), prob: 1.0 });
                t += 0.35;
            }
            t += 1.2;
        }
        p.asset_mut(a).unwrap().transcript = Some(Transcript { language: "en".into(), model: "t".into(), words });
        p.asset_mut(a).unwrap().analysis = Some(Analysis { energy_db: vec![-25.0; 1200], loudness_lufs: -20.0, mean_luma: 0.45, ..Default::default() });
        let b = p.add_asset(
            "money_cash_counting.mp4".into(),
            MediaInfo { duration: Time::from_secs(8.0), has_video: true, width: 1920, height: 1080, ..Default::default() },
            AssetRole::Broll,
        );
        p.asset_mut(b).unwrap().description = Some("Hands counting cash. money, cash, bills".into());
        p
    }

    #[test]
    fn parses_briefs() {
        let b = Brief::parse("60s Reel, punchy, hook in first 2s", None);
        assert_eq!(b.target_seconds, Some(60.0));
        assert!(b.preset.is_vertical());
        assert_eq!(b.energy, 2);
        let b = Brief::parse("YouTube video, keep it calm, about 2 min, no music", None);
        assert_eq!(b.target_seconds, Some(120.0));
        assert!(!b.music && !b.preset.is_vertical());
    }

    #[test]
    fn heuristic_makes_a_hooky_short() {
        let p = project();
        let plan = heuristic_plan(&p, &Brief::parse("15 sec punchy reel", None));
        let segs: Vec<&Decision> = plan.decisions.iter().filter(|d| matches!(d.action, Action::Segment { .. })).collect();
        assert!(!segs.is_empty());
        let first = if let Action::Segment { text, .. } = &segs[0].action { text.clone() } else { unreachable!() };
        assert!(first.contains("mistake") || first.contains("secret") || first.contains("never"), "{first}");
        assert!(!plan.decisions.iter().any(|d| matches!(&d.action, Action::Segment { text, .. } if text == "Um yeah.")));
        assert!(plan.decisions.iter().any(|d| matches!(d.action, Action::Broll { .. })), "money b-roll should match");
        assert!(plan.decisions.iter().any(|d| matches!(d.action, Action::Captions { .. })));
        let mut p2 = p.clone();
        crate::plan::compile(&plan, &mut p2);
        assert!(p2.duration().secs() < 20.0 && p2.duration().secs() > 5.0, "{}", p2.duration().secs());
    }

    #[test]
    fn maps_llm_json_with_validation() {
        let p = project();
        let ms = moments(&p);
        let v = json!({"title":"Money","hook_text":"Stop doing this","segments":[{"moment_ids":[2],"reason":"hook"},{"moment_ids":[4,5,99],"reason":"payoff"}],
            "zooms":[{"moment_id":4,"word":"never","scale":1.2,"reason":"emphasis"}],"broll":[{"moment_id":5,"asset_id":2,"reason":"cash"},{"moment_id":5,"asset_id":77,"reason":"bad id"}],
            "music_asset_id":-1,"music_reason":"","caption_style":"bold_pop","emphasis_words":["never"],"transition":"punch","look":"punchy","tighten":true});
        let plan = plan_from_llm(&p, &Brief::parse("30s reel", None), &ms, &v, "test").unwrap();
        let segs: Vec<&Decision> = plan.decisions.iter().filter(|d| matches!(d.action, Action::Segment { .. })).collect();
        assert_eq!(segs.len(), 2, "moments 4 and 5 merge into one run, 99 ignored");
        assert_eq!(plan.decisions.iter().filter(|d| matches!(d.action, Action::Broll { .. })).count(), 1);
        let z = plan.decisions.iter().find_map(|d| if let Action::Zoom { at, .. } = d.action { Some(at) } else { None }).unwrap();
        assert!(z > 0.5, "zoom lands on the word 'never', not the segment start: {z}");
        assert!(plan.decisions.iter().any(|d| matches!(&d.action, Action::Hook { text, .. } if text == "Stop doing this")));
    }

    #[test]
    fn revise_keeps_approvals() {
        let p = project();
        let mut plan = heuristic_plan(&p, &Brief::parse("15 sec punchy reel", None));
        plan.set_status("captions", Status::Approved);
        let r = revise(&p, &plan, "no music and make it shorter", None, None);
        assert_eq!(r.get("captions").unwrap().status, Status::Approved);
        assert!(r.rough_duration() <= plan.rough_duration() + 0.01);
    }
}
