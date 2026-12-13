//! The compositor (timeline → frames), the audio mixer (timeline → samples),
//! and export.

use crate::captions::{build_cues, ease_out_cubic, to_srt, Cue, TextRenderer};
use crate::dsp::audio::{self, AudioBuf};
use crate::dsp::image::{self, Linear, Rgba8};
use crate::dsp::loudness;
use crate::media::{self, Codec, EncodeOpts, Encoder, VideoReader};
use crate::project::*;
use crate::time::Time;
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

struct ClipReader {
    reader: VideoReader,
    last: Option<(Time, Arc<Rgba8>)>,
}

/// Renders frames of a project at a given canvas size.
pub struct Renderer {
    pub project: Project,
    pub w: u32,
    pub h: u32,
    readers: HashMap<ClipId, ClipReader>,
    stills: HashMap<AssetId, Arc<Rgba8>>,
    cues: Vec<Cue>,
    text: TextRenderer,
    /// Decode resolution relative to what the crop needs (1.0 = 1:1, >1 supersamples).
    pub supersample: f64,
    /// Per-stage timings (decode, layers, grade, text, output) when REELFORGE_PROFILE is set.
    prof: Option<([f64; 5], u32)>,
}

impl Renderer {
    pub fn new(project: Project, w: u32, h: u32) -> Renderer {
        let cues = build_cues(&project);
        Renderer {
            project,
            w,
            h,
            readers: HashMap::new(),
            stills: HashMap::new(),
            cues,
            text: TextRenderer::default(),
            supersample: 1.5,
            prof: std::env::var_os("REELFORGE_PROFILE").map(|_| ([0.0; 5], 0)),
        }
    }

    /// Swap in an edited project (keeps decoders that are still valid).
    pub fn set_project(&mut self, p: Project) {
        let ids: std::collections::HashSet<ClipId> = p.tracks.iter().flat_map(|t| t.clips.iter().map(|c| c.id)).collect();
        self.readers.retain(|id, _| ids.contains(id));
        self.cues = build_cues(&p);
        self.project = p;
    }

    pub fn cues(&self) -> &[Cue] {
        &self.cues
    }

    fn decode_size(&self, clip: &Clip, info: &MediaInfo) -> (u32, u32) {
        let (sw, sh) = (info.width.max(2) as f64, info.height.max(2) as f64);
        let out_aspect = self.w as f64 / self.h as f64;
        let max_zoom = clip.zooms.iter().map(|z| z.scale as f64).fold(1.0, f64::max) * 1.15;
        // source pixels needed so the crop maps ~1:1 onto the canvas
        let k = match clip.fit {
            Fit::Fill => {
                let crop_h = if sw / sh > out_aspect { sh } else { sw / out_aspect };
                self.h as f64 * max_zoom / crop_h
            }
            _ => (self.w as f64 / sw).min(self.h as f64 / sh) * max_zoom,
        } * self.supersample;
        let k = k.min(1.0);
        (((sw * k) as u32).max(16), ((sh * k) as u32).max(16))
    }

    fn frame(&mut self, clip: &Clip, src_t: Time) -> Option<Arc<Rgba8>> {
        let asset = self.project.asset(clip.asset)?.clone();
        if !asset.info.has_video {
            return None;
        }
        if asset.info.is_still {
            if let Some(f) = self.stills.get(&asset.id) {
                return Some(f.clone());
            }
            let f = Arc::new(media::grab_frame(&asset.path, &asset.info, Time::ZERO, 3840, 3840).ok()?);
            self.stills.insert(asset.id, f.clone());
            return Some(f);
        }
        let fps = self.project.settings.fps;
        let half = Time(fps.frame_duration().0 / 2);
        let src_t = src_t.clamp(Time::ZERO, asset.info.duration);
        let reusable = self.readers.get(&clip.id).map(|r| {
            let behind = r.last.as_ref().map(|(lt, _)| *lt <= src_t + half).unwrap_or(r.reader.next_time <= src_t + half);
            behind && src_t < r.reader.next_time + Time::from_secs(2.0)
        });
        if reusable != Some(true) {
            let (mw, mh) = self.decode_size(clip, &asset.info);
            let start = fps.snap(src_t);
            match VideoReader::open(&asset.path, &asset.info, start, fps, mw, mh) {
                Ok(reader) => {
                    self.readers.insert(clip.id, ClipReader { reader, last: None });
                }
                Err(_) => return None,
            }
        }
        let cr = self.readers.get_mut(&clip.id)?;
        while cr.last.is_none() || cr.reader.next_time <= src_t + half {
            let t = cr.reader.next_time;
            match cr.reader.read() {
                Some(f) => cr.last = Some((t, Arc::new(f))),
                None => break,
            }
        }
        cr.last.as_ref().map(|(_, f)| f.clone())
    }

    /// Render one clip as a full-canvas layer.
    fn tick(&mut self, stage: usize, since: std::time::Instant) {
        if let Some((acc, _)) = &mut self.prof {
            acc[stage] += since.elapsed().as_secs_f64();
        }
    }

    fn layer(&mut self, clip: &Clip, t: Time, extra_zoom: f32) -> Option<Linear> {
        let src_t = clip.to_source(t);
        let t0 = std::time::Instant::now();
        let frame = self.frame(clip, src_t);
        self.tick(0, t0);
        let frame = frame?;
        let (sw, sh) = (frame.w as f64, frame.h as f64);
        let (cw, ch) = (self.w, self.h);
        let z = (clip.zoom_at(t - clip.start) * extra_zoom) as f64;
        let out_aspect = cw as f64 / ch as f64;
        match clip.fit {
            Fit::Fill => {
                let (mut rw, mut rh) = if sw / sh > out_aspect { (sh * out_aspect, sh) } else { (sw, sw / out_aspect) };
                rw /= z;
                rh /= z;
                let (cx, cy) = if clip.reframe {
                    self.project.asset(clip.asset).and_then(|a| a.subject_path.as_ref()).map(|p| p.at(src_t)).unwrap_or((0.5, 0.5))
                } else {
                    (0.5, if sw / sh < out_aspect { 0.42 } else { 0.5 })
                };
                // headroom: keep faces in the upper part of tall crops
                let cy = if rh < sh * 0.999 { cy as f64 - 0.06 } else { cy as f64 };
                let x0 = (cx as f64 * sw - rw / 2.0).clamp(0.0, (sw - rw).max(0.0));
                let y0 = (cy * sh - rh / 2.0).clamp(0.0, (sh - rh).max(0.0));
                Some(image::resample_region(&frame, [x0, y0, rw, rh], cw, ch))
            }
            Fit::FitBlur | Fit::FitBlack => {
                let mut canvas = if clip.fit == Fit::FitBlur {
                    let (bw, bh) = ((cw / 10).max(4), (ch / 10).max(4));
                    let (rw, rh) = if sw / sh > out_aspect { (sh * out_aspect, sh) } else { (sw, sw / out_aspect) };
                    let mut bg = image::resample_region(&frame, [(sw - rw) / 2.0, (sh - rh) / 2.0, rw, rh], bw, bh);
                    image::gaussian_blur(&mut bg, 2.5);
                    image::scale_rgb(&mut bg, 0.5);
                    image::resample_linear(&bg, cw, ch)
                } else {
                    Linear::filled(cw, ch, [0.0, 0.0, 0.0, 1.0])
                };
                let s = (cw as f64 / sw).min(ch as f64 / sh);
                let (fw, fh) = ((sw * s).round().max(1.0) as u32, (sh * s).round().max(1.0) as u32);
                let (rw, rh) = (sw / z, sh / z);
                let fg = image::resample_region(&frame, [(sw - rw) / 2.0, (sh - rh) / 2.0, rw, rh], fw, fh);
                image::composite_over(&mut canvas, &fg, (cw as i32 - fw as i32) / 2, (ch as i32 - fh as i32) / 2, 1.0);
                Some(canvas)
            }
        }
    }

    /// Composite the frame at timeline time `t`.
    pub fn render(&mut self, t: Time, seed: u32) -> Rgba8 {
        let tl = std::time::Instant::now();
        let mut canvas = Linear::filled(self.w, self.h, [0.0, 0.0, 0.0, 1.0]);
        let tracks: Vec<(usize, Track)> =
            self.project.tracks.iter().enumerate().filter(|(_, tr)| tr.kind == TrackKind::Video && !tr.hidden).map(|(i, t)| (i, t.clone())).collect();
        for (ti, track) in tracks {
            let Some(ci) = track.clips.iter().position(|c| c.contains(t)) else { continue };
            let clip = &track.clips[ci];
            let mut extra = 1.0f32;
            let mut opacity = 1.0f32;
            let mut post: Option<(TransitionKind, f32)> = None;
            if let Some(tr) = clip.transition_in {
                let p = ((t - clip.start).0 as f64 / tr.duration.0.max(1) as f64) as f32;
                if p < 1.0 {
                    post = Some((tr.kind, p));
                    if tr.kind == TransitionKind::Punch {
                        extra = 1.0 + 0.12 * (1.0 - ease_out_cubic(p));
                    }
                }
            }
            if ti > 0 {
                // overlays fade out at their end
                let left = (clip.end() - t).secs() as f32;
                opacity = (left / 0.15).min(1.0);
            }
            let Some(mut layer) = self.layer(clip, t, extra) else { continue };
            if let Some((kind, p)) = post {
                let e = smootherstep(p as f64) as f32;
                match kind {
                    TransitionKind::Dissolve => {
                        let prev = if ci > 0 && (clip.start - track.clips[ci - 1].end()).abs() <= self.project.settings.fps.frame_duration() {
                            Some(track.clips[ci - 1].clone())
                        } else {
                            None
                        };
                        match prev.and_then(|pc| self.layer(&pc, t, 1.0)) {
                            Some(pl) => layer = image::mix(&pl, &layer, e),
                            None => opacity *= e,
                        }
                    }
                    TransitionKind::DipBlack => image::scale_rgb(&mut layer, e),
                    TransitionKind::Flash => image::blend_color(&mut layer, [1.0, 1.0, 1.0], (1.0 - p).powi(2)),
                    TransitionKind::Punch => {}
                }
            }
            if ti == 0 && opacity >= 1.0 {
                canvas = layer;
            } else {
                image::composite_over(&mut canvas, &layer, 0, 0, opacity);
            }
        }
        self.tick(1, tl);
        let t1 = std::time::Instant::now();
        image::apply_grade(&mut canvas, &self.project.grade);
        self.tick(2, t1);
        let t2 = std::time::Instant::now();
        let style = self.project.captions.clone();
        if let Some((img, x, y)) = self.text.caption(&self.cues, t, &style, self.w, self.h) {
            image::composite_over(&mut canvas, &img, x, y, 1.0);
        }
        let texts = self.project.texts.clone();
        for o in &texts {
            if let Some((img, x, y, a)) = self.text.overlay(o, t, self.w, self.h) {
                image::composite_over(&mut canvas, &img, x, y, a);
            }
        }
        self.tick(3, t2);
        let t3 = std::time::Instant::now();
        let out = image::to_rgba8(&canvas, seed);
        self.tick(4, t3);
        if let Some((acc, n)) = &mut self.prof {
            *n += 1;
            if *n % 60 == 0 {
                eprintln!(
                    "\n[profile ms/frame] decode {:.1} | layers {:.1} | grade {:.1} | text {:.1} | to8 {:.1}",
                    acc[0] * 1000.0 / *n as f64,
                    acc[1] * 1000.0 / *n as f64,
                    acc[2] * 1000.0 / *n as f64,
                    acc[3] * 1000.0 / *n as f64,
                    acc[4] * 1000.0 / *n as f64
                );
            }
        }
        out
    }

    pub fn render_frame(&mut self, n: i64) -> Rgba8 {
        let t = self.project.settings.fps.frame_time(n);
        self.render(t, n as u32)
    }
}

/// Mix every audible clip on the timeline: de-click fades at every cut,
/// music ducked under speech, then loudness normalisation.
pub fn render_audio(p: &Project, progress: &(dyn Fn(f32) + Sync)) -> Result<(AudioBuf, Option<loudness::NormalizeReport>)> {
    let rate = p.settings.sample_rate;
    let total = p.duration().to_sample(rate).max(1) as usize;
    let mut main = AudioBuf::silent(rate, 2, total);
    let mut music = AudioBuf::silent(rate, 2, total);
    let mut any_music = false;
    let mut cache: HashMap<AssetId, Arc<AudioBuf>> = HashMap::new();
    let clips: Vec<(usize, Clip)> =
        p.tracks.iter().enumerate().filter(|(_, t)| !t.muted).flat_map(|(i, t)| t.clips.iter().map(move |c| (i, c.clone()))).collect();
    let n = clips.len().max(1);
    let declick = (rate as f32 * 0.004) as usize;
    for (k, (ti, c)) in clips.iter().enumerate() {
        progress(k as f32 / n as f32);
        let Some(a) = p.asset(c.asset) else { continue };
        if c.mute || !a.info.has_audio {
            continue;
        }
        let len = c.duration().to_sample(rate).max(0) as usize;
        let buf = if a.info.duration < Time::from_secs(20.0 * 60.0) {
            let whole = match cache.get(&a.id) {
                Some(b) => b.clone(),
                None => {
                    let b = Arc::new(media::decode_audio(&a.path, Time::ZERO, None, rate, 2)?);
                    cache.insert(a.id, b.clone());
                    b
                }
            };
            let s = (c.src_in.to_sample(rate).max(0) as usize).min(whole.frames());
            let e = (s + len).min(whole.frames());
            let mut v = whole.data[s * 2..e * 2].to_vec();
            v.resize(len * 2, 0.0);
            AudioBuf { rate, channels: 2, data: v }
        } else {
            let mut b = media::decode_audio(&a.path, c.src_in, Some(c.duration()), rate, 2)?;
            b.data.resize(len * 2, 0.0);
            b
        };
        let fi = declick.max(c.fade_in.to_sample(rate) as usize);
        let fo = declick.max(c.fade_out.to_sample(rate) as usize);
        let gain = 10f32.powf(c.gain_db / 20.0);
        let dst = if p.tracks[*ti].ducking.is_some() {
            any_music = true;
            &mut music
        } else {
            &mut main
        };
        audio::mix_into(dst, &buf, c.start.to_sample(rate), gain, fi, fo);
    }
    if any_music {
        if let Some(d) = p.tracks.iter().find_map(|t| t.ducking) {
            let act = audio::speech_activity(&main.mono(), rate, 10.0);
            let curve = audio::duck_curve(&act, 10.0, d.depth_db, d.attack_ms, d.release_ms);
            audio::apply_curve(&mut music, &curve, 10.0, 0);
        }
        for (m, x) in main.data.iter_mut().zip(music.data.iter()) {
            *m += x;
        }
    }
    let report = if p.settings.normalize_loudness {
        Some(loudness::normalize(&mut main.data, 2, rate, p.settings.loudness_lufs as f64, p.settings.true_peak_db as f64))
    } else {
        None
    };
    progress(1.0);
    Ok((main, report))
}

#[derive(Clone, Debug)]
pub struct ExportOpts {
    pub out: PathBuf,
    pub codec: Codec,
    pub crf: u32,
    pub write_srt: bool,
    /// Render only this range (timeline seconds); None = whole edit.
    pub range: Option<(f64, f64)>,
}

impl ExportOpts {
    pub fn new(out: impl Into<PathBuf>) -> Self {
        ExportOpts { out: out.into(), codec: Codec::H264, crf: 18, write_srt: true, range: None }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ExportReport {
    pub frames: u64,
    pub seconds: f64,
    pub elapsed: f64,
    pub loudness: Option<loudness::NormalizeReport>,
    pub srt: Option<PathBuf>,
}

/// Render the whole edit to a file.
pub fn export(p: &Project, o: &ExportOpts, progress: &(dyn Fn(f32, &str) + Sync), cancel: &AtomicBool) -> Result<ExportReport> {
    let t0 = std::time::Instant::now();
    let dur = p.duration();
    if dur <= Time::ZERO {
        bail!("the timeline is empty");
    }
    if let Some(dir) = o.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    progress(0.0, "mixing audio");
    let (mix, lr) = render_audio(p, &|f| progress(f * 0.1, "mixing audio"))?;
    let wav = std::env::temp_dir().join(format!("reelforge-mix-{}.wav", std::process::id()));
    let fps = p.settings.fps;
    let (f0, f1) = match o.range {
        Some((a, b)) => (fps.frame_floor(Time::from_secs(a)), fps.frame_floor(Time::from_secs(b))),
        None => (0, fps.frame_round(dur)),
    };
    // trim the mix to the exported range
    let a0 = fps.frame_time(f0).to_sample(mix.rate) as usize;
    let a1 = (fps.frame_time(f1).to_sample(mix.rate) as usize).min(mix.frames());
    let part = AudioBuf { rate: mix.rate, channels: 2, data: mix.data[a0 * 2..a1.max(a0) * 2].to_vec() };
    part.write_wav(&wav)?;
    let mut enc = Encoder::start(
        &o.out,
        &EncodeOpts { width: p.settings.width, height: p.settings.height, fps, codec: o.codec, crf: o.crf, audio: Some(wav.clone()), audio_kbps: 192 },
    )?;
    let mut r = Renderer::new(p.clone(), p.settings.width, p.settings.height);
    let total = (f1 - f0).max(1);
    for n in f0..f1 {
        if cancel.load(Ordering::Relaxed) {
            drop(enc);
            let _ = std::fs::remove_file(&wav);
            bail!("export cancelled");
        }
        let frame = r.render_frame(n);
        enc.write(&frame)?;
        if (n - f0) % 5 == 0 {
            progress(0.1 + 0.9 * (n - f0) as f32 / total as f32, "rendering video");
        }
    }
    enc.finish()?;
    let _ = std::fs::remove_file(&wav);
    let srt = if o.write_srt && p.captions.enabled && !r.cues().is_empty() {
        let path = o.out.with_extension("srt");
        std::fs::write(&path, to_srt(r.cues()))?;
        Some(path)
    } else {
        None
    };
    progress(1.0, "done");
    Ok(ExportReport { frames: total as u64, seconds: (f1 - f0) as f64 / fps.as_f64(), elapsed: t0.elapsed().as_secs_f64(), loudness: lr, srt })
}
