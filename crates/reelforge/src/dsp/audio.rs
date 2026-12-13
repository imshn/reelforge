//! Audio buffers, mixing, de-click fades, silence/speech detection, ducking,
//! onset detection and beat tracking.

use crate::time::{merge_ranges, Range, Time};
use rustfft::{num_complex::Complex32, FftPlanner};

/// Interleaved f32 audio.
#[derive(Clone, Debug, Default)]
pub struct AudioBuf {
    pub rate: u32,
    pub channels: usize,
    pub data: Vec<f32>,
}

impl AudioBuf {
    pub fn silent(rate: u32, channels: usize, frames: usize) -> AudioBuf {
        AudioBuf { rate, channels, data: vec![0.0; frames * channels] }
    }
    pub fn frames(&self) -> usize {
        self.data.len() / self.channels.max(1)
    }
    pub fn duration(&self) -> Time {
        Time::from_sample(self.frames() as i64, self.rate)
    }
    pub fn mono(&self) -> Vec<f32> {
        let c = self.channels.max(1);
        self.data.chunks_exact(c).map(|f| f.iter().sum::<f32>() / c as f32).collect()
    }
    /// Write a 32-bit float WAV file.
    pub fn write_wav(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        let bytes = (self.data.len() * 4) as u32;
        let ch = self.channels as u16;
        f.write_all(b"RIFF")?;
        f.write_all(&(36 + bytes).to_le_bytes())?;
        f.write_all(b"WAVEfmt ")?;
        f.write_all(&16u32.to_le_bytes())?;
        f.write_all(&3u16.to_le_bytes())?; // IEEE float
        f.write_all(&ch.to_le_bytes())?;
        f.write_all(&self.rate.to_le_bytes())?;
        f.write_all(&(self.rate * ch as u32 * 4).to_le_bytes())?;
        f.write_all(&(ch * 4).to_le_bytes())?;
        f.write_all(&32u16.to_le_bytes())?;
        f.write_all(b"data")?;
        f.write_all(&bytes.to_le_bytes())?;
        for s in &self.data {
            f.write_all(&s.to_le_bytes())?;
        }
        f.flush()
    }
}

/// Raised-cosine (Hann) gain ramp, 0→1 over `len` samples. Equal-power is not
/// needed here because the jump-cut halves are uncorrelated only at the joint.
#[inline]
pub fn ramp(i: usize, len: usize) -> f32 {
    if len == 0 || i >= len {
        1.0
    } else {
        0.5 - 0.5 * (std::f32::consts::PI * (i as f32 + 0.5) / len as f32).cos()
    }
}

/// Add `src` into `dst` at frame offset with gain and fade lengths (in frames).
pub fn mix_into(dst: &mut AudioBuf, src: &AudioBuf, offset: i64, gain: f32, fade_in: usize, fade_out: usize) {
    let c = dst.channels;
    assert_eq!(c, src.channels);
    let n = src.frames();
    let dn = dst.frames() as i64;
    for i in 0..n {
        let j = offset + i as i64;
        if j < 0 || j >= dn {
            continue;
        }
        let g = gain * ramp(i, fade_in) * ramp(n - 1 - i, fade_out);
        for ch in 0..c {
            dst.data[j as usize * c + ch] += src.data[i * c + ch] * g;
        }
    }
}

/// RMS level in dBFS for each hop (window = 2·hop, Hann-free rectangular).
pub fn rms_db(mono: &[f32], rate: u32, hop_ms: f32) -> Vec<f32> {
    let hop = ((rate as f32 * hop_ms / 1000.0) as usize).max(1);
    let win = hop * 2;
    let n = mono.len();
    let mut out = Vec::with_capacity(n / hop + 1);
    let mut i = 0;
    while i < n {
        let end = (i + win).min(n);
        let ms: f32 = mono[i..end].iter().map(|v| v * v).sum::<f32>() / (end - i).max(1) as f32;
        out.push(10.0 * ms.max(1e-12).log10());
        i += hop;
    }
    out
}

fn percentile(v: &[f32], q: f32) -> f32 {
    if v.is_empty() {
        return -120.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[((s.len() - 1) as f32 * q).round() as usize]
}

#[derive(Clone, Copy, Debug)]
pub struct SilenceOpts {
    /// Shortest pause worth cutting.
    pub min_silence: f32,
    /// Breathing room kept on each side of speech.
    pub pad: f32,
    /// 0..1 — where between noise floor and speech level the threshold sits.
    pub sensitivity: f32,
}

impl Default for SilenceOpts {
    fn default() -> Self {
        SilenceOpts { min_silence: 0.35, pad: 0.08, sensitivity: 0.35 }
    }
}

/// Find silent stretches. The threshold adapts to the recording: it sits
/// between the noise floor (10th percentile of 10 ms RMS) and the speech level
/// (90th percentile), with 3 dB hysteresis so breaths don't chatter.
pub fn detect_silence(mono: &[f32], rate: u32, opts: SilenceOpts) -> Vec<Range> {
    let hop_ms = 10.0;
    let db = rms_db(mono, rate, hop_ms);
    if db.is_empty() {
        return vec![];
    }
    let floor = percentile(&db, 0.10);
    let speech = percentile(&db, 0.90);
    let thr = (floor + (speech - floor) * opts.sensitivity).max(floor + 6.0).min(speech - 6.0).max(-70.0);
    let hyst = 3.0;
    let mut silent = vec![false; db.len()];
    let mut state = db[0] < thr;
    for (i, &d) in db.iter().enumerate() {
        state = if state { d < thr + hyst } else { d < thr };
        silent[i] = state;
    }
    let hop = Time::from_secs(hop_ms as f64 / 1000.0);
    let total = Time::from_sample(mono.len() as i64, rate);
    let mut out = vec![];
    let mut i = 0;
    while i < silent.len() {
        if !silent[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < silent.len() && silent[i] {
            i += 1;
        }
        let a = Time(hop.0 * s as i64);
        let b = Time(hop.0 * i as i64).min(total);
        let pad = Time::from_secs(opts.pad as f64);
        // keep padding next to speech, but not at the very start/end of the file
        let a2 = if s == 0 { a } else { a + pad };
        let b2 = if i >= silent.len() { b } else { b - pad };
        if (b2 - a2).secs() >= opts.min_silence as f64 - 2.0 * opts.pad as f64 && b2 > a2 && (b - a).secs() >= opts.min_silence as f64 {
            out.push(Range::new(a2, b2));
        }
    }
    merge_ranges(out, Time::ZERO)
}

/// Per-hop speech activity (true = someone is talking), from the same adaptive threshold.
pub fn speech_activity(mono: &[f32], rate: u32, hop_ms: f32) -> Vec<bool> {
    let db = rms_db(mono, rate, hop_ms);
    let floor = percentile(&db, 0.10);
    let speech = percentile(&db, 0.90);
    let thr = (floor + (speech - floor) * 0.3).max(floor + 6.0);
    db.into_iter().map(|d| d > thr && d > -55.0).collect()
}

/// Gain curve (linear, per hop) for side-chain ducking: attack/release one-pole
/// smoothing of the target gain, computed forwards *and* backwards so the music
/// starts dipping slightly before the first word instead of after it.
pub fn duck_curve(activity: &[bool], hop_ms: f32, depth_db: f32, attack_ms: f32, release_ms: f32) -> Vec<f32> {
    let low = 10f32.powf(-depth_db / 20.0);
    let a_att = (-hop_ms / attack_ms.max(1.0)).exp();
    let a_rel = (-hop_ms / release_ms.max(1.0)).exp();
    let target: Vec<f32> = activity.iter().map(|&s| if s { low } else { 1.0 }).collect();
    // forward: fast attack, slow release (tail after speech)
    let mut fwd = vec![1f32; target.len()];
    let mut g = 1f32;
    for i in 0..target.len() {
        let a = if target[i] < g { a_att } else { a_rel };
        g = target[i] + (g - target[i]) * a;
        fwd[i] = g;
    }
    // backward with the attack constant: the dip starts just *before* speech
    let mut bwd = vec![1f32; target.len()];
    g = 1.0;
    for i in (0..target.len()).rev() {
        g = target[i] + (g - target[i]) * a_att;
        bwd[i] = g;
    }
    fwd.iter().zip(bwd.iter()).map(|(a, b)| a.min(*b)).collect()
}

/// Apply a per-hop gain curve with linear interpolation between hops.
pub fn apply_curve(buf: &mut AudioBuf, curve: &[f32], hop_ms: f32, offset_frames: i64) {
    if curve.is_empty() {
        return;
    }
    let hop = buf.rate as f32 * hop_ms / 1000.0;
    let c = buf.channels;
    for i in 0..buf.frames() {
        let pos = (i as i64 + offset_frames) as f32 / hop;
        let k = pos.floor().max(0.0) as usize;
        let f = pos - pos.floor();
        let a = curve[k.min(curve.len() - 1)];
        let b = curve[(k + 1).min(curve.len() - 1)];
        let g = a + (b - a) * f;
        for ch in 0..c {
            buf.data[i * c + ch] *= g;
        }
    }
}

/// Spectral-flux onset strength envelope (log-magnitude, half-wave rectified),
/// hop 512 at the given rate. Returns (envelope, hop seconds).
pub fn onset_envelope(mono: &[f32], rate: u32) -> (Vec<f32>, f32) {
    let n = 2048;
    let hop = 512;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let win: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
    let mut prev = vec![0f32; n / 2];
    let mut env = vec![];
    let mut i = 0;
    let mut buf = vec![Complex32::new(0.0, 0.0); n];
    while i + n <= mono.len() {
        for k in 0..n {
            buf[k] = Complex32::new(mono[i + k] * win[k], 0.0);
        }
        fft.process(&mut buf);
        let mut flux = 0.0;
        for k in 1..n / 2 {
            let m = (1.0 + 100.0 * buf[k].norm()).ln();
            flux += (m - prev[k]).max(0.0);
            prev[k] = m;
        }
        env.push(flux);
        i += hop;
    }
    // remove local mean (adaptive) and normalise
    let w = 8;
    let smoothed: Vec<f32> = (0..env.len())
        .map(|i| {
            let lo = i.saturating_sub(w);
            let hi = (i + w + 1).min(env.len());
            env[lo..hi].iter().sum::<f32>() / (hi - lo) as f32
        })
        .collect();
    let mut e: Vec<f32> = env.iter().zip(smoothed.iter()).map(|(a, b)| (a - b).max(0.0)).collect();
    let mx = e.iter().cloned().fold(0f32, f32::max).max(1e-9);
    for v in &mut e {
        *v /= mx;
    }
    (e, hop as f32 / rate as f32)
}

/// Tempo (BPM) from the onset envelope's autocorrelation, weighted by a
/// log-Gaussian prior centred on 120 BPM (Ellis 2007).
pub fn estimate_tempo(env: &[f32], hop_s: f32) -> f32 {
    let min_lag = (60.0 / 200.0 / hop_s) as usize;
    let max_lag = ((60.0 / 60.0 / hop_s) as usize).min(env.len().saturating_sub(1));
    if max_lag <= min_lag + 1 {
        return 120.0;
    }
    let mut best = (0.0f32, 120.0f32);
    for lag in min_lag..=max_lag {
        let ac: f32 = env.iter().zip(env[lag..].iter()).map(|(a, b)| a * b).sum::<f32>() / (env.len() - lag) as f32;
        let bpm = 60.0 / (lag as f32 * hop_s);
        let prior = (-0.5 * ((bpm / 120.0).log2() / 0.9).powi(2)).exp();
        let s = ac * prior;
        if s > best.0 {
            best = (s, bpm);
        }
    }
    best.1
}

/// Beat times by dynamic programming (Ellis 2007): maximise onset strength at
/// beats minus a penalty on deviations from the target inter-beat interval.
pub fn track_beats(env: &[f32], hop_s: f32, bpm: f32) -> Vec<f32> {
    if env.is_empty() {
        return vec![];
    }
    let period = 60.0 / bpm / hop_s;
    let alpha = 100.0f32;
    let n = env.len();
    let mut score = env.to_vec();
    let mut back = vec![usize::MAX; n];
    for i in 0..n {
        let lo = (i as f32 - 2.0 * period).max(0.0) as usize;
        let hi = (i as f32 - period / 2.0).max(0.0) as usize;
        let mut best = (f32::MIN, usize::MAX);
        for j in lo..hi.min(i) {
            let d = (i - j) as f32 / period;
            let s = score[j] - alpha * d.ln().powi(2);
            if s > best.0 {
                best = (s, j);
            }
        }
        if best.1 != usize::MAX {
            score[i] = env[i] + best.0;
            back[i] = best.1;
        }
    }
    // start from the best score in the last period
    let tail = (n as f32 - period).max(0.0) as usize;
    let mut i = (tail..n).max_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap()).unwrap_or(n - 1);
    let mut beats = vec![i as f32 * hop_s];
    while back[i] != usize::MAX {
        i = back[i];
        beats.push(i as f32 * hop_s);
    }
    beats.reverse();
    beats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_pause() {
        let rate = 16000;
        let mut x = vec![];
        let tone = |secs: f32, amp: f32| (0..(secs * rate as f32) as usize).map(move |i| amp * (i as f32 * 0.07).sin()).collect::<Vec<f32>>();
        x.extend(tone(1.0, 0.3));
        x.extend(vec![0.0005f32; rate as usize]); // 1 s of near silence
        x.extend(tone(1.0, 0.3));
        let s = detect_silence(&x, rate, SilenceOpts::default());
        assert_eq!(s.len(), 1, "{s:?}");
        assert!((s[0].start.secs() - 1.08).abs() < 0.05 && (s[0].end.secs() - 1.92).abs() < 0.05, "{s:?}");
    }

    #[test]
    fn ducking_dips_and_recovers() {
        let act: Vec<bool> = (0..300).map(|i| (100..200).contains(&i)).collect();
        let g = duck_curve(&act, 10.0, 12.0, 50.0, 300.0);
        assert!(g[50] > 0.99);
        assert!((g[180] - 10f32.powf(-0.6)).abs() < 0.02);
        assert!(g[98] < 0.999, "pre-emptive dip before speech");
        assert!(g[299] > 0.85);
    }

    #[test]
    fn click_track_tempo() {
        let rate = 22050;
        let bpm = 100.0f32;
        let mut x = vec![0f32; rate as usize * 12];
        let period = (60.0 / bpm * rate as f32) as usize;
        let mut i = 0;
        while i + 200 < x.len() {
            for k in 0..200 {
                x[i + k] = (k as f32 * 0.9).sin() * (1.0 - k as f32 / 200.0);
            }
            i += period;
        }
        let (env, hop) = onset_envelope(&x, rate);
        let t = estimate_tempo(&env, hop);
        assert!((t - bpm).abs() < 4.0, "tempo {t}");
        let beats = track_beats(&env, hop, t);
        assert!(beats.len() >= 15, "{}", beats.len());
        let ibi = (beats[beats.len() - 1] - beats[1]) / (beats.len() - 2) as f32;
        assert!((ibi - 0.6).abs() < 0.03, "ibi {ibi}");
    }

    #[test]
    fn mix_fades_are_click_free() {
        let src = AudioBuf { rate: 48000, channels: 1, data: vec![1.0; 480] };
        let mut dst = AudioBuf::silent(48000, 1, 1000);
        mix_into(&mut dst, &src, 100, 1.0, 64, 64);
        assert!(dst.data[100] < 0.01 && dst.data[579] < 0.01 && (dst.data[340] - 1.0).abs() < 1e-6);
    }
}
