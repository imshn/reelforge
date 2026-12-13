//! Talking to FFmpeg.
//!
//! FFmpeg runs as a child process and streams raw frames/samples over pipes.
//! This keeps every codec FFmpeg supports (H.264/HEVC/ProRes/AV1, VFR phone
//! footage, rotation metadata) while all pixel and audio maths stays in Rust,
//! and it builds on macOS/Windows/Linux without linking against libav*.

use crate::dsp::audio::AudioBuf;
use crate::dsp::image::Rgba8;
use crate::project::MediaInfo;
use crate::time::{Rational, Time};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

fn tool(name: &str, env: &str) -> PathBuf {
    if let Ok(p) = std::env::var(env) {
        return PathBuf::from(p);
    }
    // a copy shipped next to the executable wins over PATH
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.join(name), dir.join(format!("{name}.exe"))] {
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from(name)
}

pub fn ffmpeg() -> PathBuf {
    tool("ffmpeg", "REELFORGE_FFMPEG")
}
pub fn ffprobe() -> PathBuf {
    tool("ffprobe", "REELFORGE_FFPROBE")
}

fn quiet(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

/// Check FFmpeg is reachable; returns its version line.
pub fn check_ffmpeg() -> Result<String> {
    let out = quiet(Command::new(ffmpeg()).arg("-version")).output().context("ffmpeg not found — install it (brew install ffmpeg) or set REELFORGE_FFMPEG")?;
    Ok(String::from_utf8_lossy(&out.stdout).lines().next().unwrap_or_default().to_string())
}

fn parse_rate(s: &str) -> Option<Rational> {
    let r = Rational::parse(s)?;
    if r.num == 0 || r.as_f64() > 1000.0 {
        None
    } else {
        Some(r)
    }
}

/// Probe a media file.
pub fn probe(path: &Path) -> Result<MediaInfo> {
    let out = quiet(Command::new(ffprobe()).args(["-v", "error", "-print_format", "json", "-show_format", "-show_streams"]).arg(path))
        .output()
        .context("ffprobe not found")?;
    if !out.status.success() {
        bail!("ffprobe failed on {}: {}", path.display(), String::from_utf8_lossy(&out.stderr));
    }
    let v: Value = serde_json::from_slice(&out.stdout)?;
    let mut info = MediaInfo::default();
    let fmt_dur = v["format"]["duration"].as_str().and_then(|s| s.parse::<f64>().ok());
    let fmt_name = v["format"]["format_name"].as_str().unwrap_or_default().to_string();
    for s in v["streams"].as_array().cloned().unwrap_or_default() {
        match s["codec_type"].as_str() {
            Some("video") if !info.has_video => {
                let attached = s["disposition"]["attached_pic"].as_i64() == Some(1);
                if attached {
                    continue;
                }
                info.has_video = true;
                info.width = s["width"].as_u64().unwrap_or(0) as u32;
                info.height = s["height"].as_u64().unwrap_or(0) as u32;
                info.video_codec = s["codec_name"].as_str().unwrap_or_default().to_string();
                info.fps = s["avg_frame_rate"].as_str().and_then(parse_rate).or_else(|| s["r_frame_rate"].as_str().and_then(parse_rate));
                info.color_space = s["color_space"].as_str().unwrap_or_default().to_string();
                info.color_transfer = s["color_transfer"].as_str().unwrap_or_default().to_string();
                info.color_range = s["color_range"].as_str().unwrap_or_default().to_string();
                let mut rot = s["tags"]["rotate"].as_str().and_then(|r| r.parse::<i32>().ok()).unwrap_or(0);
                if let Some(sd) = s["side_data_list"].as_array() {
                    for d in sd {
                        if let Some(r) = d["rotation"].as_i64() {
                            rot = r as i32;
                        }
                    }
                }
                info.rotation = rot;
                if rot.rem_euclid(180) == 90 {
                    std::mem::swap(&mut info.width, &mut info.height);
                }
                if let Some(d) = s["duration"].as_str().and_then(|d| d.parse::<f64>().ok()) {
                    info.duration = Time::from_secs(d);
                }
                let still_codec = matches!(info.video_codec.as_str(), "png" | "mjpeg" | "webp" | "bmp" | "tiff" | "gif");
                info.is_still = still_codec && (fmt_name.contains("image2") || fmt_name.contains("_pipe") || fmt_dur.unwrap_or(0.0) < 0.05);
            }
            Some("audio") if !info.has_audio => {
                info.has_audio = true;
                info.sample_rate = s["sample_rate"].as_str().and_then(|r| r.parse().ok()).unwrap_or(48000);
                info.channels = s["channels"].as_u64().unwrap_or(2) as u32;
                info.audio_codec = s["codec_name"].as_str().unwrap_or_default().to_string();
            }
            _ => {}
        }
    }
    if let Some(d) = fmt_dur {
        info.duration = info.duration.max(Time::from_secs(d));
    }
    if info.is_still {
        info.duration = Time::from_secs(5.0);
    }
    if !info.has_video && !info.has_audio {
        bail!("{} has no audio or video stream", path.display());
    }
    Ok(info)
}

/// Correct YUV→RGB conversion: honour the file's own matrix and range, use
/// full-chroma interpolation and accurate rounding, output full-range RGBA.
fn to_rgba_filter(w: u32, h: u32) -> String {
    format!("scale=w={w}:h={h}:in_color_matrix=auto:in_range=auto:out_range=full:flags=lanczos+accurate_rnd+full_chroma_int,format=rgba")
}

/// Streams decoded frames of one source at the timeline frame rate.
pub struct VideoReader {
    child: Child,
    out: ChildStdout,
    pub w: u32,
    pub h: u32,
    /// Source time of the next frame `read()` will return.
    pub next_time: Time,
    fps: Rational,
    frame_bytes: usize,
    pub done: bool,
}

impl VideoReader {
    /// Open `path` at source time `start`, resampled to `fps`, scaled to fit
    /// within `max_w × max_h` (keeping aspect; 0 = native size).
    pub fn open(path: &Path, info: &MediaInfo, start: Time, fps: Rational, max_w: u32, max_h: u32) -> Result<VideoReader> {
        let (mut w, mut h) = (info.width.max(2), info.height.max(2));
        if max_w > 0 && max_h > 0 && (w > max_w || h > max_h) {
            let k = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
            w = ((w as f64 * k / 2.0).round() * 2.0).max(2.0) as u32;
            h = ((h as f64 * k / 2.0).round() * 2.0).max(2.0) as u32;
        }
        let mut cmd = Command::new(ffmpeg());
        cmd.args(["-nostdin", "-hide_banner", "-v", "error"]);
        if info.is_still {
            cmd.args(["-loop", "1", "-framerate", &fps.ffmpeg()]);
        } else if start > Time::ZERO {
            cmd.args(["-ss", &format!("{:.6}", start.secs())]);
        }
        cmd.arg("-i").arg(path);
        cmd.args(["-an", "-sn", "-dn", "-vf", &format!("fps={},{}", fps.ffmpeg(), to_rgba_filter(w, h)), "-f", "rawvideo", "-"]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::null()).stdin(Stdio::null());
        let mut child = quiet(&mut cmd).spawn().context("starting ffmpeg decoder")?;
        let out = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
        Ok(VideoReader { child, out, w, h, next_time: if info.is_still { Time::ZERO } else { start }, fps, frame_bytes: (w * h * 4) as usize, done: false })
    }

    pub fn read(&mut self) -> Option<Rgba8> {
        if self.done {
            return None;
        }
        let mut buf = vec![0u8; self.frame_bytes];
        if self.out.read_exact(&mut buf).is_err() {
            self.done = true;
            return None;
        }
        self.next_time += self.fps.frame_duration();
        Some(Rgba8 { w: self.w, h: self.h, data: buf })
    }
}

impl Drop for VideoReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Grab a single frame at time `t` (used for thumbnails and scrubbing).
pub fn grab_frame(path: &Path, info: &MediaInfo, t: Time, max_w: u32, max_h: u32) -> Result<Rgba8> {
    let fps = info.fps.unwrap_or(Rational::fps(30));
    let mut r = VideoReader::open(path, info, t.max(Time::ZERO), fps, max_w, max_h)?;
    r.read().ok_or_else(|| anyhow!("no frame at {}", t))
}

/// Decode an audio range to interleaved f32 at `rate` with `channels`
/// (SoX-quality resampler when FFmpeg has it).
pub fn decode_audio(path: &Path, start: Time, dur: Option<Time>, rate: u32, channels: usize) -> Result<AudioBuf> {
    let run = |soxr: bool| -> Result<Vec<u8>> {
        let mut cmd = Command::new(ffmpeg());
        cmd.args(["-nostdin", "-hide_banner", "-v", "error"]);
        if start > Time::ZERO {
            cmd.args(["-ss", &format!("{:.6}", start.secs())]);
        }
        if let Some(d) = dur {
            cmd.args(["-t", &format!("{:.6}", d.secs())]);
        }
        cmd.arg("-i").arg(path);
        cmd.args(["-vn", "-sn", "-ac", &channels.to_string(), "-ar", &rate.to_string()]);
        if soxr {
            cmd.args(["-af", "aresample=resampler=soxr:precision=28"]);
        }
        cmd.args(["-f", "f32le", "-"]);
        let out = quiet(&mut cmd).stdin(Stdio::null()).output().context("starting ffmpeg")?;
        if !out.status.success() {
            bail!("{}", String::from_utf8_lossy(&out.stderr));
        }
        Ok(out.stdout)
    };
    let bytes = match run(true) {
        Ok(b) => b,
        Err(_) => run(false).with_context(|| format!("decoding audio from {}", path.display()))?,
    };
    let data = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(AudioBuf { rate, channels, data })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    /// libx264, CRF 18 — best compatibility.
    #[default]
    H264,
    /// libx265 / HEVC — smaller files.
    Hevc,
    /// Hardware H.264: VideoToolbox on macOS, NVENC (NVIDIA GPUs) on Windows/Linux.
    H264Hardware,
    /// ProRes 422 HQ for further grading.
    ProRes,
}

#[derive(Clone, Debug)]
pub struct EncodeOpts {
    pub width: u32,
    pub height: u32,
    pub fps: Rational,
    pub codec: Codec,
    /// Constant quality (lower = better). 18 is visually lossless for x264.
    pub crf: u32,
    pub audio: Option<PathBuf>,
    pub audio_kbps: u32,
}

/// Pipes RGBA frames into FFmpeg and encodes with proper BT.709 tagging.
pub struct Encoder {
    child: Child,
    stdin: Option<ChildStdin>,
    pub frames: u64,
    stderr_path: PathBuf,
}

impl Encoder {
    pub fn start(out: &Path, o: &EncodeOpts) -> Result<Encoder> {
        let mut cmd = Command::new(ffmpeg());
        cmd.args(["-nostdin", "-hide_banner", "-v", "error", "-y"]);
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{}x{}", o.width, o.height), "-r", &o.fps.ffmpeg(), "-i", "-"]);
        if let Some(a) = &o.audio {
            cmd.arg("-i").arg(a);
        }
        cmd.args(["-map", "0:v"]);
        if o.audio.is_some() {
            cmd.args(["-map", "1:a"]);
        }
        let prores = o.codec == Codec::ProRes;
        let pix = if prores { "yuv422p10le" } else { "yuv420p" };
        // RGB→YUV with the BT.709 matrix, limited range, accurate rounding
        cmd.args(["-vf", &format!("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format={pix}")]);
        match o.codec {
            Codec::H264 => {
                cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf", &o.crf.to_string(), "-profile:v", "high", "-tune", "film"]);
            }
            Codec::Hevc => {
                cmd.args(["-c:v", "libx265", "-preset", "medium", "-crf", &(o.crf + 4).to_string(), "-tag:v", "hvc1"]);
            }
            Codec::H264Hardware => {
                let kbps = ((o.width * o.height) as f64 * o.fps.as_f64() * 0.25 / 1000.0) as u32;
                if cfg!(target_os = "macos") {
                    cmd.args(["-c:v", "h264_videotoolbox", "-b:v", &format!("{}k", kbps.max(4000)), "-profile:v", "high"]);
                } else {
                    cmd.args(["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", &format!("{}k", kbps.max(4000)), "-profile:v", "high"]);
                }
            }
            Codec::ProRes => {
                cmd.args(["-c:v", "prores_ks", "-profile:v", "3"]);
            }
        }
        cmd.args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]);
        if o.audio.is_some() {
            if prores {
                cmd.args(["-c:a", "pcm_s16le"]);
            } else {
                cmd.args(["-c:a", "aac", "-b:a", &format!("{}k", o.audio_kbps)]);
            }
        }
        if !prores {
            cmd.args(["-movflags", "+faststart"]);
        }
        cmd.args(["-shortest"]);
        cmd.arg(out);
        let stderr_path = std::env::temp_dir().join(format!("reelforge-enc-{}.log", std::process::id()));
        let errf = std::fs::File::create(&stderr_path)?;
        cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::from(errf));
        let mut child = quiet(&mut cmd).spawn().context("starting ffmpeg encoder")?;
        let stdin = child.stdin.take();
        Ok(Encoder { child, stdin, frames: 0, stderr_path })
    }

    pub fn write(&mut self, frame: &Rgba8) -> Result<()> {
        let s = self.stdin.as_mut().ok_or_else(|| anyhow!("encoder closed"))?;
        if let Err(e) = s.write_all(&frame.data) {
            let log = std::fs::read_to_string(&self.stderr_path).unwrap_or_default();
            bail!("encoder failed: {e}: {log}");
        }
        self.frames += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        let st = self.child.wait()?;
        let log = std::fs::read_to_string(&self.stderr_path).unwrap_or_default();
        let _ = std::fs::remove_file(&self.stderr_path);
        if !st.success() {
            bail!("ffmpeg encoder exited with {st}: {log}");
        }
        Ok(())
    }
}

/// Write 16 kHz mono WAV for speech recognition.
pub fn extract_speech_wav(path: &Path, out: &Path) -> Result<()> {
    let st = quiet(
        Command::new(ffmpeg())
            .args(["-nostdin", "-hide_banner", "-v", "error", "-y", "-i"])
            .arg(path)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
            .arg(out),
    )
    .status()?;
    if !st.success() {
        bail!("could not extract audio from {}", path.display());
    }
    Ok(())
}

/// Sample frames at a low rate and small size for analysis (scenes, saliency).
pub fn sample_frames(path: &Path, info: &MediaInfo, hz: f64, w: u32, h: u32, mut f: impl FnMut(Time, Rgba8)) -> Result<()> {
    let fps = Rational::from_f64(hz);
    let mut r = VideoReader::open(path, info, Time::ZERO, fps, w, h)?;
    while let Some(t_frame) = {
        let t = r.next_time;
        r.read().map(|fr| (t, fr))
    } {
        f(t_frame.0, t_frame.1);
    }
    Ok(())
}
