//! Preview engine: renders frames off the UI thread and plays audio.
//!
//! The audio device is the master clock during playback; video frames are
//! rendered just in time against it and late frames are skipped, so picture
//! and sound stay in sync even when rendering is slower than real time.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use crossbeam_channel::{unbounded, Receiver, Sender};
use reelforge::dsp::image::Rgba8;
use reelforge::project::Project;
use reelforge::render::{render_audio, Renderer};
use reelforge::time::Time;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub enum Cmd {
    SetProject(Project, u64),
    Seek(Time),
    Play(Time),
    Stop,
    Quit,
}

#[derive(Default)]
pub struct Shared {
    pub frame: Option<(Time, Arc<Rgba8>)>,
    pub new_frame: bool,
    pub playhead: Time,
    pub playing: bool,
    pub status: String,
}

pub struct Player {
    tx: Sender<Cmd>,
    pub shared: Arc<Mutex<Shared>>,
}

impl Player {
    pub fn new(ctx: eframe::egui::Context, preview_height: u32) -> Player {
        let (tx, rx) = unbounded();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let sh = shared.clone();
        std::thread::Builder::new().name("preview".into()).spawn(move || worker(rx, sh, ctx, preview_height)).expect("preview thread");
        Player { tx, shared }
    }
    pub fn send(&self, c: Cmd) {
        let _ = self.tx.send(c);
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Quit);
    }
}

struct Audio {
    _stream: cpal::Stream,
    played: Arc<AtomicU64>,
    rate: u32,
    stop: Arc<AtomicBool>,
}

/// Start playing `buf` (48 kHz stereo) from sample `offset`. Returns None if no device.
fn start_audio(buf: Arc<Vec<f32>>, src_rate: u32, offset: usize) -> Option<Audio> {
    let host = cpal::default_host();
    let dev = host.default_output_device()?;
    let cfg = dev.default_output_config().ok()?;
    if cfg.sample_format() != cpal::SampleFormat::F32 {
        return None;
    }
    let cfg: cpal::StreamConfig = cfg.into();
    let ch = cfg.channels as usize;
    let dev_rate = cfg.sample_rate.0;
    let played = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (p2, s2) = (played.clone(), stop.clone());
    let step = src_rate as f64 / dev_rate as f64;
    let frames = buf.len() / 2;
    let mut pos = offset as f64;
    let stream = dev
        .build_output_stream::<f32, _, _>(
            &cfg,
            move |out: &mut [f32], _| {
                for f in out.chunks_mut(ch) {
                    let i = pos as usize;
                    let (l, r) = if s2.load(Ordering::Relaxed) || i + 1 >= frames {
                        (0.0, 0.0)
                    } else {
                        // linear interpolation for device-rate mismatch (preview only)
                        let t = (pos - i as f64) as f32;
                        (buf[i * 2] * (1.0 - t) + buf[i * 2 + 2] * t, buf[i * 2 + 1] * (1.0 - t) + buf[i * 2 + 3] * t)
                    };
                    for (c, s) in f.iter_mut().enumerate() {
                        *s = if c % 2 == 0 { l } else { r };
                    }
                    pos += step;
                }
                p2.fetch_add((out.len() / ch) as u64, Ordering::Relaxed);
            },
            |e| eprintln!("audio: {e}"),
            None,
        )
        .ok()?;
    stream.play().ok()?;
    Some(Audio { _stream: stream, played, rate: dev_rate, stop })
}

fn publish(sh: &Arc<Mutex<Shared>>, ctx: &eframe::egui::Context, t: Time, f: Rgba8) {
    let mut s = sh.lock().unwrap();
    s.frame = Some((t, Arc::new(f)));
    s.new_frame = true;
    s.playhead = t;
    drop(s);
    ctx.request_repaint();
}

fn worker(rx: Receiver<Cmd>, sh: Arc<Mutex<Shared>>, ctx: eframe::egui::Context, ph: u32) {
    let mut renderer: Option<Renderer> = None;
    let mut version = u64::MAX;
    let mut audio_cache: Option<(u64, Arc<Vec<f32>>, u32)> = None;
    let mut playing: Option<(Time, Instant, Option<Audio>)> = None;
    loop {
        // drain commands; keep only the latest seek
        let mut seek: Option<Time> = None;
        let wait = if playing.is_some() { Duration::from_millis(1) } else { Duration::from_millis(50) };
        let first = rx.recv_timeout(wait).ok();
        let mut cmds: Vec<Cmd> = first.into_iter().collect();
        cmds.extend(rx.try_iter());
        for c in cmds {
            match c {
                Cmd::Quit => return,
                Cmd::SetProject(p, v) => {
                    if v != version {
                        version = v;
                        let w = ((ph as f64 * p.settings.width as f64 / p.settings.height as f64 / 2.0).round() * 2.0) as u32;
                        match &mut renderer {
                            Some(r) if r.w == w && r.h == ph => r.set_project(p),
                            _ => {
                                let mut r = Renderer::new(p, w.max(2), ph);
                                r.supersample = 1.0;
                                renderer = Some(r);
                            }
                        }
                        if playing.is_none() {
                            seek = Some(sh.lock().unwrap().playhead);
                        }
                    }
                }
                Cmd::Seek(t) => {
                    if let Some((_, _, Some(a))) = &playing {
                        a.stop.store(true, Ordering::Relaxed);
                    }
                    playing = None;
                    seek = Some(t);
                }
                Cmd::Stop => {
                    if let Some((_, _, Some(a))) = &playing {
                        a.stop.store(true, Ordering::Relaxed);
                    }
                    playing = None;
                    sh.lock().unwrap().playing = false;
                    ctx.request_repaint();
                }
                Cmd::Play(t) => {
                    let Some(r) = &renderer else { continue };
                    if std::env::var_os("REELFORGE_DEBUG").is_some() {
                        eprintln!("[player] play from {t}");
                    }
                    let p = r.project.clone();
                    if audio_cache.as_ref().map(|a| a.0) != Some(version) {
                        sh.lock().unwrap().status = "Mixing audio…".into();
                        ctx.request_repaint();
                        let mix = render_audio(&p, &|_| {}).map(|(b, _)| b);
                        audio_cache = mix.ok().map(|b| (version, Arc::new(b.data), b.rate));
                    }
                    let audio = audio_cache.as_ref().and_then(|(_, buf, rate)| start_audio(buf.clone(), *rate, t.to_sample(*rate).max(0) as usize));
                    {
                        let mut s = sh.lock().unwrap();
                        s.playing = true;
                        s.status = if audio.is_some() { String::new() } else { "No audio device: playing silently".into() };
                    }
                    playing = Some((t, Instant::now(), audio));
                }
            }
        }
        let Some(r) = renderer.as_mut() else { continue };
        if let Some(t) = seek {
            let fps = r.project.settings.fps;
            let n = fps.frame_floor(t.max(Time::ZERO));
            let f = r.render_frame(n);
            publish(&sh, &ctx, t, f);
        }
        if let Some((start, wall, audio)) = &playing {
            // the sound card is the clock once it is actually consuming samples;
            // a silent or virtual device that never calls back falls back to wall time
            let played = audio.as_ref().map(|a| a.played.load(Ordering::Relaxed)).unwrap_or(0);
            let elapsed = match audio {
                Some(a) if played > 0 => Time::from_sample(played as i64, a.rate),
                _ => Time::from_secs(wall.elapsed().as_secs_f64()),
            };
            let now = *start + elapsed;
            let fps = r.project.settings.fps;
            if now >= r.project.duration() {
                if let Some(a) = audio {
                    a.stop.store(true, Ordering::Relaxed);
                }
                playing = None;
                sh.lock().unwrap().playing = false;
                ctx.request_repaint();
                continue;
            }
            let n = fps.frame_floor(now);
            let shown = sh.lock().unwrap().frame.as_ref().map(|(t, _)| fps.frame_floor(*t));
            if shown != Some(n) {
                let f = r.render_frame(n);
                publish(&sh, &ctx, fps.frame_time(n), f);
            } else {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}
