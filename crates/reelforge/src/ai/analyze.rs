//! Footage analysis: everything the director needs to know about each file,
//! computed locally — transcript, pauses, energy, shot changes, where the
//! subject is, brightness, beats, and a vision-model description for b-roll.

use crate::ai::ollama::{rgba_to_png, Ollama};
use crate::ai::whisper::{self, WhisperOpts};
use crate::dsp::{audio, loudness, saliency::SaliencyTracker, scene, smooth};
use crate::media;
use crate::project::{Analysis, Asset, AssetRole, SubjectPath};
use crate::time::Time;
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct AnalyzeOpts {
    pub transcribe: bool,
    pub whisper: WhisperOpts,
    pub describe_broll: bool,
    pub ollama: Ollama,
    /// Frames per second sampled for scenes and subject tracking.
    pub sample_hz: f64,
}

impl Default for AnalyzeOpts {
    fn default() -> Self {
        AnalyzeOpts { transcribe: true, whisper: WhisperOpts::default(), describe_broll: true, ollama: Ollama::default(), sample_hz: 4.0 }
    }
}

pub type Progress<'a> = &'a (dyn Fn(f32, &str) + Sync);

/// Analyse one asset in place. Missing optional tools (Whisper, Ollama) are
/// reported in the returned warnings instead of failing the whole analysis.
pub fn analyze_asset(asset: &mut Asset, opts: &AnalyzeOpts, progress: Progress) -> Result<Vec<String>> {
    let mut warnings = vec![];
    let mut an = Analysis::default();
    let info = asset.info.clone();
    let path = asset.path.clone();

    if info.has_audio {
        progress(0.05, "reading audio");
        let a = media::decode_audio(&path, Time::ZERO, None, 16_000, 1)?;
        an.loudness_lufs = loudness::integrated_loudness(&a.data, 1, 16_000) as f32;
        an.energy_db = audio::rms_db(&a.data, 16_000, 50.0).chunks(2).map(|c| c.iter().sum::<f32>() / c.len() as f32).collect();
        if asset.role == AssetRole::Footage {
            an.silences = audio::detect_silence(&a.data, 16_000, audio::SilenceOpts::default());
        }
        if asset.role == AssetRole::Music {
            progress(0.2, "finding the beat");
            let m = media::decode_audio(&path, Time::ZERO, None, 22_050, 1)?;
            let (env, hop) = audio::onset_envelope(&m.data, 22_050);
            let bpm = audio::estimate_tempo(&env, hop);
            asset.bpm = Some(bpm);
            an.beats = audio::track_beats(&env, hop, bpm);
        }
    }

    if info.has_video && !info.is_still {
        progress(0.3, "watching the footage");
        let (w, h) = if info.width >= info.height {
            (192, (192 * info.height / info.width.max(1)).max(2))
        } else {
            ((192 * info.width / info.height.max(1)).max(2), 192)
        };
        let mut sigs = vec![];
        let mut times = vec![];
        let mut cx = vec![];
        let mut cy = vec![];
        let mut conf = vec![];
        let mut lumas = vec![];
        let mut tracker = SaliencyTracker::default();
        let total = info.duration.secs().max(0.1);
        media::sample_frames(&path, &info, opts.sample_hz, w, h, |t, f| {
            sigs.push(scene::signature(&f));
            let s = tracker.observe(&f);
            times.push(t);
            cx.push(s.cx);
            cy.push(s.cy);
            conf.push(s.confidence);
            let l = f.luma();
            lumas.push(l.iter().sum::<f32>() / l.len().max(1) as f32);
            if times.len() % 20 == 0 {
                progress(0.3 + 0.4 * (t.secs() / total).min(1.0) as f32, "watching the footage");
            }
        })?;
        let d: Vec<f32> = (0..sigs.len()).map(|i| if i == 0 { 0.0 } else { scene::distance(&sigs[i - 1], &sigs[i]) }).collect();
        let cuts = scene::detect_cuts(&d, opts.sample_hz as f32, 0.6);
        an.scenes = cuts.iter().map(|&i| times[i]).collect();
        let mut sl = lumas.clone();
        sl.sort_by(|a, b| a.partial_cmp(b).unwrap());
        an.mean_luma = sl.get(sl.len() / 2).copied().unwrap_or(0.45);
        // smooth the subject path per shot (never glide across a hard cut)
        let dt = (1.0 / opts.sample_hz) as f32;
        let mut sx = vec![0f32; cx.len()];
        let mut sy = vec![0f32; cy.len()];
        let mut bounds: Vec<usize> = vec![0];
        bounds.extend(cuts.iter().cloned());
        bounds.push(cx.len());
        for b in bounds.windows(2) {
            let (a, e) = (b[0], b[1]);
            if e <= a {
                continue;
            }
            let rx = smooth::rts_smooth(&cx[a..e], &conf[a..e], dt, 0.004, 0.004);
            let ry = smooth::rts_smooth(&cy[a..e], &conf[a..e], dt, 0.002, 0.006);
            let rx = smooth::dead_zone(&rx, 0.035);
            let ry = smooth::dead_zone(&ry, 0.05);
            sx[a..e].copy_from_slice(&rx);
            sy[a..e].copy_from_slice(&ry);
        }
        asset.subject_path = Some(SubjectPath { times, cx: sx, cy: sy });
    }

    if asset.role == AssetRole::Footage && opts.transcribe && info.has_audio {
        progress(0.75, "transcribing speech (Whisper)");
        match whisper::transcribe(&path, &opts.whisper) {
            Ok(t) => asset.transcript = Some(t),
            Err(e) => warnings.push(format!("{}: transcription skipped: {e}", asset.name)),
        }
    }

    if asset.role == AssetRole::Broll && opts.describe_broll && info.has_video {
        progress(0.9, "describing b-roll (vision model)");
        match describe_visual(&path, &info, &opts.ollama) {
            Ok(Some(d)) => asset.description = Some(d),
            Ok(None) => warnings.push(format!("{}: no vision model in Ollama (try: ollama pull qwen2.5vl:7b); using the file name", asset.name)),
            Err(e) => warnings.push(format!("{}: description skipped: {e}", asset.name)),
        }
    }
    asset.analysis = Some(an);
    progress(1.0, "done");
    Ok(warnings)
}

/// Ask a local vision model what is in the clip (3 frames).
pub fn describe_visual(path: &std::path::Path, info: &crate::project::MediaInfo, o: &Ollama) -> Result<Option<String>> {
    let Some(model) = o.vision()? else { return Ok(None) };
    let mut imgs = vec![];
    let pts: &[f64] = if info.is_still { &[0.0] } else { &[0.15, 0.5, 0.85] };
    for &f in pts {
        let fr = media::grab_frame(path, info, Time::from_secs(info.duration.secs() * f), 448, 448)?;
        imgs.push(rgba_to_png(&fr));
    }
    let d = o.chat_text(&model, "You describe video clips for a video editor's b-roll library. Reply with one sentence of concrete visual content followed by 5-10 comma-separated keywords. No preamble.", "What does this clip show?", &imgs)?;
    Ok(Some(d))
}
