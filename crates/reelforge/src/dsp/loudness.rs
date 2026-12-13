//! EBU R128 / ITU-R BS.1770-4 loudness, true peak, and a look-ahead limiter.
//!
//! * K-weighting = high-shelf "head" filter + RLB high-pass, derived for any
//!   sample rate with the bilinear transform (same analog prototypes as libebur128).
//! * Integrated loudness: 400 ms blocks with 75 % overlap, absolute gate at
//!   -70 LUFS, relative gate at -10 LU.
//! * True peak: 4× polyphase windowed-sinc oversampling (BS.1770 Annex 2).
//! * Limiter: min-filter + moving-average gain computer, which *provably* keeps
//!   every sample under the ceiling with no attack overshoot (see `limit`).

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 3],
}

impl Biquad {
    fn run(&self, x: &[f64]) -> Vec<f64> {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        x.iter()
            .map(|&x0| {
                let y0 = self.b[0] * x0 + self.b[1] * x1 + self.b[2] * x2 - self.a[1] * y1 - self.a[2] * y2;
                x2 = x1;
                x1 = x0;
                y2 = y1;
                y1 = y0;
                y0
            })
            .collect()
    }
}

fn k_weighting(rate: f64) -> (Biquad, Biquad) {
    use std::f64::consts::PI;
    // Stage 1: high-shelf (+4 dB above ~1.5 kHz), models the head.
    let f0 = 1681.974450955533;
    let g = 3.999843853973347;
    let q = 0.7071752369554196;
    let k = (PI * f0 / rate).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b: [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        a: [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
    };
    // Stage 2: RLB high-pass (~38 Hz).
    let f0 = 38.13547087602444;
    let q = 0.5003270373238773;
    let k = (PI * f0 / rate).tan();
    let d = 1.0 + k / q + k * k;
    let hp = Biquad { b: [1.0, -2.0, 1.0], a: [1.0, 2.0 * (k * k - 1.0) / d, (1.0 - k / q + k * k) / d] };
    (shelf, hp)
}

#[derive(Clone, Debug, Default)]
pub struct LoudnessReport {
    pub integrated_lufs: f64,
    pub true_peak_dbtp: f64,
    /// Loudness range (EBU Tech 3342), LU.
    pub lra: f64,
}

/// Mean-square energy of K-weighted audio per 400 ms block (100 ms hop).
fn block_powers(interleaved: &[f32], channels: usize, rate: u32) -> Vec<f64> {
    if channels == 0 || interleaved.is_empty() {
        return vec![];
    }
    let (shelf, hp) = k_weighting(rate as f64);
    let n = interleaved.len() / channels;
    let weighted: Vec<Vec<f64>> = (0..channels)
        .map(|c| {
            let x: Vec<f64> = (0..n).map(|i| interleaved[i * channels + c] as f64).collect();
            hp.run(&shelf.run(&x))
        })
        .collect();
    let block = (rate as f64 * 0.4).round() as usize;
    let hop = (rate as f64 * 0.1).round() as usize;
    if n < block {
        // Short clip: single block over everything.
        let z: f64 = weighted.iter().map(|ch| ch.iter().map(|v| v * v).sum::<f64>() / n.max(1) as f64).sum();
        return vec![z];
    }
    // prefix sums of squares for O(1) blocks
    let prefix: Vec<Vec<f64>> = weighted
        .iter()
        .map(|ch| {
            let mut p = Vec::with_capacity(n + 1);
            p.push(0.0);
            let mut s = 0.0;
            for v in ch {
                s += v * v;
                p.push(s);
            }
            p
        })
        .collect();
    let mut out = vec![];
    let mut start = 0;
    while start + block <= n {
        // Channel weights G_i are 1.0 for L/R/C (surround channels would be 1.41).
        let z: f64 = prefix.iter().map(|p| (p[start + block] - p[start]) / block as f64).sum();
        out.push(z);
        start += hop;
    }
    out
}

fn lufs(z: f64) -> f64 {
    -0.691 + 10.0 * z.max(1e-20).log10()
}

/// Gated integrated loudness of the given block powers.
fn gated_integrated(blocks: &[f64]) -> f64 {
    let abs: Vec<f64> = blocks.iter().cloned().filter(|&z| lufs(z) > -70.0).collect();
    if abs.is_empty() {
        return -70.0;
    }
    let rel_gate = lufs(abs.iter().sum::<f64>() / abs.len() as f64) - 10.0;
    let rel: Vec<f64> = abs.into_iter().filter(|&z| lufs(z) > rel_gate).collect();
    if rel.is_empty() {
        return -70.0;
    }
    lufs(rel.iter().sum::<f64>() / rel.len() as f64)
}

/// Integrated loudness (LUFS) of interleaved audio.
pub fn integrated_loudness(interleaved: &[f32], channels: usize, rate: u32) -> f64 {
    gated_integrated(&block_powers(interleaved, channels, rate))
}

/// Loudness range per EBU Tech 3342 (3 s short-term windows, 10–95 percentile).
pub fn loudness_range(interleaved: &[f32], channels: usize, rate: u32) -> f64 {
    let b = block_powers(interleaved, channels, rate);
    // 3 s windows = 30 hops of 100 ms; approximate by averaging 27 consecutive 400 ms blocks
    if b.len() < 30 {
        return 0.0;
    }
    let st: Vec<f64> = b.windows(27).step_by(1).map(|w| lufs(w.iter().sum::<f64>() / w.len() as f64)).filter(|&l| l > -70.0).collect();
    if st.is_empty() {
        return 0.0;
    }
    let mean = 10f64.powf((st.iter().map(|l| 10f64.powf(l / 10.0)).sum::<f64>() / st.len() as f64).log10());
    let gate = 10.0 * mean.log10() - 20.0;
    let mut g: Vec<f64> = st.into_iter().filter(|&l| l > gate).collect();
    if g.len() < 2 {
        return 0.0;
    }
    g.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |q: f64| g[((g.len() - 1) as f64 * q).round() as usize];
    p(0.95) - p(0.10)
}

/// 4× oversampling polyphase FIR (Kaiser-windowed sinc, 12 taps per phase).
fn oversample_filter() -> [[f64; 12]; 4] {
    let mut h = [[0f64; 12]; 4];
    let beta = 6.0;
    let i0 = |x: f64| {
        // modified Bessel function of the first kind, order 0 (series)
        let mut s = 1.0;
        let mut t = 1.0;
        for k in 1..30 {
            t *= (x / 2.0) / k as f64;
            s += t * t;
        }
        s
    };
    for phase in 0..4 {
        let mut sum = 0.0;
        for k in 0..12 {
            // value at i + phase/4 from taps x[i-5+k]: distance = 5 + phase/4 - k
            let x = 5.0 + phase as f64 / 4.0 - k as f64;
            let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
            let r = x / 6.5;
            let w = if r.abs() <= 1.0 { i0(beta * (1.0 - r * r).sqrt()) / i0(beta) } else { 0.0 };
            h[phase][k] = sinc * w;
            sum += h[phase][k];
        }
        for k in 0..12 {
            h[phase][k] /= sum;
        }
    }
    h
}

/// True peak (dBTP) via 4× oversampling.
pub fn true_peak(interleaved: &[f32], channels: usize) -> f64 {
    if channels == 0 {
        return -120.0;
    }
    let h = oversample_filter();
    let n = interleaved.len() / channels;
    let mut peak = 0f64;
    for c in 0..channels {
        let at = |i: i64| if i < 0 || i >= n as i64 { 0.0 } else { interleaved[i as usize * channels + c] as f64 };
        for i in 0..n as i64 {
            peak = peak.max(at(i).abs());
            for taps in h.iter().skip(1) {
                let mut acc = 0.0;
                for (k, &w) in taps.iter().enumerate() {
                    acc += w * at(i - 5 + k as i64);
                }
                peak = peak.max(acc.abs());
            }
        }
    }
    20.0 * peak.max(1e-12).log10()
}

pub fn measure(interleaved: &[f32], channels: usize, rate: u32) -> LoudnessReport {
    LoudnessReport {
        integrated_lufs: integrated_loudness(interleaved, channels, rate),
        true_peak_dbtp: true_peak(interleaved, channels),
        lra: loudness_range(interleaved, channels, rate),
    }
}

/// Look-ahead brick-wall limiter (offline, zero latency because we see the future).
///
/// `req[n]` = gain that puts sample n exactly at the ceiling. Taking the sliding
/// minimum over ±L and then a trailing moving average of length L gives a gain
/// curve g with g[n] ≤ req[n] for every n (each averaged term's min-window
/// contains n), so nothing ever exceeds the ceiling, and the gain changes
/// smoothly over L samples instead of distorting. An upward-only one-pole
/// release then avoids pumping.
pub fn limit(interleaved: &mut [f32], channels: usize, rate: u32, ceiling_lin: f32, lookahead_ms: f32, release_ms: f32) {
    let n = interleaved.len() / channels.max(1);
    if n == 0 {
        return;
    }
    let l = ((lookahead_ms / 1000.0) * rate as f32).max(1.0) as usize;
    let req: Vec<f32> = (0..n)
        .map(|i| {
            let pk = (0..channels).map(|c| interleaved[i * channels + c].abs()).fold(0f32, f32::max);
            if pk > ceiling_lin {
                ceiling_lin / pk
            } else {
                1.0
            }
        })
        .collect();
    // sliding min over [i-l, i+l] with a monotone deque
    let mut gmin = vec![1f32; n];
    let mut dq: std::collections::VecDeque<usize> = Default::default();
    let mut j = 0usize;
    for i in 0..n {
        let hi = (i + l).min(n - 1);
        while j <= hi {
            while let Some(&b) = dq.back() {
                if req[b] >= req[j] {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(j);
            j += 1;
        }
        while let Some(&f) = dq.front() {
            if f + l < i {
                dq.pop_front();
            } else {
                break;
            }
        }
        gmin[i] = req[*dq.front().unwrap()];
    }
    // trailing moving average over [i-l, i] (truncated at the start)
    let mut g = vec![1f32; n];
    let mut acc = 0f64;
    for i in 0..n {
        acc += gmin[i] as f64;
        if i > l {
            acc -= gmin[i - l - 1] as f64;
        }
        g[i] = (acc / (i.min(l) + 1) as f64) as f32;
    }
    let rel = (-1.0 / (release_ms / 1000.0 * rate as f32)).exp();
    let mut cur = 1f32;
    for i in 0..n {
        let target = g[i];
        cur = if target < cur { target } else { target - (target - cur) * rel };
        let gi = cur.min(g[i]);
        for c in 0..channels {
            interleaved[i * channels + c] *= gi;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NormalizeReport {
    pub input_lufs: f64,
    pub gain_db: f64,
    pub output_lufs: f64,
    pub output_true_peak: f64,
}

/// Normalise to `target_lufs` and keep true peak below `tp_ceiling_db`.
pub fn normalize(interleaved: &mut [f32], channels: usize, rate: u32, target_lufs: f64, tp_ceiling_db: f64) -> NormalizeReport {
    let input = integrated_loudness(interleaved, channels, rate);
    if input <= -69.0 {
        return NormalizeReport { input_lufs: input, gain_db: 0.0, output_lufs: input, output_true_peak: true_peak(interleaved, channels) };
    }
    let original = interleaved.to_vec();
    let mut gain_db = (target_lufs - input).clamp(-30.0, 30.0);
    // Limiting removes a little loudness, so iterate: gain → limit → measure → correct.
    for _pass in 0..3 {
        let g = 10f64.powf(gain_db / 20.0) as f32;
        for (o, s) in interleaved.iter_mut().zip(original.iter()) {
            *o = s * g;
        }
        let mut ceiling = tp_ceiling_db - 0.3;
        for _ in 0..4 {
            limit(interleaved, channels, rate, 10f64.powf(ceiling / 20.0) as f32, 1.5, 60.0);
            let tp = true_peak(interleaved, channels);
            if tp <= tp_ceiling_db + 0.05 {
                break;
            }
            ceiling -= tp - tp_ceiling_db + 0.1;
        }
        let measured = integrated_loudness(interleaved, channels, rate);
        let err = target_lufs - measured;
        if err.abs() < 0.2 {
            break;
        }
        gain_db = (gain_db + err).clamp(-30.0, 36.0);
    }
    NormalizeReport {
        input_lufs: input,
        gain_db,
        output_lufs: integrated_loudness(interleaved, channels, rate),
        output_true_peak: true_peak(interleaved, channels),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, amp: f64, secs: f64, rate: u32, channels: usize) -> Vec<f32> {
        let n = (secs * rate as f64) as usize;
        let mut v = Vec::with_capacity(n * channels);
        for i in 0..n {
            let s = (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin()) as f32;
            for _ in 0..channels {
                v.push(s);
            }
        }
        v
    }

    #[test]
    fn ebu_tech3341_case1() {
        // EBU Tech 3341 test 1: stereo 1 kHz sine at -23 dBFS → -23.0 LUFS ±0.1
        let amp = 10f64.powf(-23.0 / 20.0);
        for rate in [44100u32, 48000] {
            let x = sine(1000.0, amp, 20.0, rate, 2);
            let l = integrated_loudness(&x, 2, rate);
            assert!((l - -23.0).abs() < 0.1, "rate {rate}: {l}");
        }
    }

    #[test]
    fn gating_ignores_silence() {
        // 10 s tone + 10 s silence must measure the same as the tone alone.
        let amp = 10f64.powf(-20.0 / 20.0);
        let mut x = sine(1000.0, amp, 10.0, 48000, 2);
        let alone = integrated_loudness(&x, 2, 48000);
        x.extend(std::iter::repeat(0.0).take(48000 * 2 * 10));
        assert!((integrated_loudness(&x, 2, 48000) - alone).abs() < 0.1);
    }

    #[test]
    fn true_peak_sees_intersample_overs() {
        // fs/4 sine with 45° phase: samples sit at ±0.707·A but the waveform peaks at A.
        let rate = 48000;
        let n = 4800;
        let x: Vec<f32> =
            (0..n).map(|i| (2.0 * std::f64::consts::PI * 12000.0 * i as f64 / rate as f64 + std::f64::consts::FRAC_PI_4).sin() as f32 * 0.5).collect();
        let sp = 20.0 * x.iter().fold(0f32, |m, v| m.max(v.abs())).log10();
        let tp = true_peak(&x, 1);
        assert!(tp > sp as f64 + 2.0, "sample peak {sp} true peak {tp}");
        assert!((tp - (-6.02)).abs() < 0.5, "tp {tp}");
    }

    #[test]
    fn normalize_hits_target_without_overs() {
        let rate = 48000;
        // loud, peaky signal: tone + periodic clicks
        let mut x = sine(220.0, 0.2, 8.0, rate, 2);
        for i in (0..x.len()).step_by(9600) {
            x[i] = 0.99;
        }
        let r = normalize(&mut x, 2, rate, -14.0, -1.0);
        assert!((r.output_lufs - -14.0).abs() < 0.6, "{r:?}");
        assert!(r.output_true_peak <= -0.9, "{r:?}");
    }
}
