//! Trajectory smoothing for virtual camera moves (auto-reframe).
//!
//! Offline we can do better than any causal filter: a constant-velocity Kalman
//! filter followed by a Rauch–Tung–Striebel (RTS) backward pass gives the
//! minimum-variance estimate of the subject path using *all* measurements,
//! past and future. Measurement noise is scaled by detection confidence, so
//! frames where the subject detector was unsure barely move the camera.
//! A one-euro filter is provided for live preview.

/// Smooth noisy samples `z` (taken every `dt` seconds) with confidences in 0..1.
/// `q` is the process noise (how quickly the subject may accelerate),
/// `r` the base measurement noise.
pub fn rts_smooth(z: &[f32], conf: &[f32], dt: f32, q: f32, r: f32) -> Vec<f32> {
    let n = z.len();
    if n == 0 {
        return vec![];
    }
    let dt = dt as f64;
    let q = q as f64;
    // state x = [pos, vel], covariance P (2x2 symmetric as [p00, p01, p11])
    let f = |x: [f64; 2]| [x[0] + dt * x[1], x[1]];
    let qm = [q * dt.powi(3) / 3.0, q * dt.powi(2) / 2.0, q * dt];
    let predict_p = |p: [f64; 3]| {
        // F P F^T + Q
        let p00 = p[0] + 2.0 * dt * p[1] + dt * dt * p[2] + qm[0];
        let p01 = p[1] + dt * p[2] + qm[1];
        let p11 = p[2] + qm[2];
        [p00, p01, p11]
    };
    let mut xp = vec![[0f64; 2]; n];
    let mut pp = vec![[0f64; 3]; n];
    let mut xf = vec![[0f64; 2]; n];
    let mut pf = vec![[0f64; 3]; n];
    let mut x = [z[0] as f64, 0.0];
    let mut p = [1.0, 0.0, 1.0];
    for k in 0..n {
        if k > 0 {
            x = f(x);
            p = predict_p(p);
        }
        xp[k] = x;
        pp[k] = p;
        let c = conf.get(k).copied().unwrap_or(1.0).clamp(0.02, 1.0) as f64;
        let rk = r as f64 / c;
        let s = p[0] + rk;
        let k0 = p[0] / s;
        let k1 = p[1] / s;
        let y = z[k] as f64 - x[0];
        x = [x[0] + k0 * y, x[1] + k1 * y];
        p = [(1.0 - k0) * p[0], (1.0 - k0) * p[1], p[2] - k1 * p[1]];
        xf[k] = x;
        pf[k] = p;
    }
    let mut xs = xf.clone();
    for k in (0..n - 1).rev() {
        // C = Pf F^T Pp^{-1}
        let pf_k = pf[k];
        let ppn = pp[k + 1];
        let a00 = pf_k[0] + dt * pf_k[1];
        let a01 = pf_k[1];
        let a10 = pf_k[1] + dt * pf_k[2];
        let a11 = pf_k[2];
        let det = ppn[0] * ppn[2] - ppn[1] * ppn[1];
        if det.abs() < 1e-18 {
            continue;
        }
        let inv = [ppn[2] / det, -ppn[1] / det, ppn[0] / det];
        let c00 = a00 * inv[0] + a01 * inv[1];
        let c01 = a00 * inv[1] + a01 * inv[2];
        let c10 = a10 * inv[0] + a11 * inv[1];
        let c11 = a10 * inv[1] + a11 * inv[2];
        let d0 = xs[k + 1][0] - xp[k + 1][0];
        let d1 = xs[k + 1][1] - xp[k + 1][1];
        xs[k] = [xf[k][0] + c00 * d0 + c01 * d1, xf[k][1] + c10 * d0 + c11 * d1];
    }
    xs.into_iter().map(|s| s[0] as f32).collect()
}

/// "Lazy camera": hold position while the subject stays inside a dead zone,
/// then glide. Applied after RTS so small wobbles don't cause tiny pans.
pub fn dead_zone(path: &[f32], zone: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(path.len());
    let mut cam = match path.first() {
        Some(&v) => v,
        None => return out,
    };
    for &p in path {
        let d = p - cam;
        if d.abs() > zone {
            cam += d - zone * d.signum();
        }
        out.push(cam);
    }
    // the hold/glide is C0 only; one gentle RTS pass restores smoothness
    let ones = vec![1.0; out.len()];
    rts_smooth(&out, &ones, 1.0, 0.002, 0.02)
}

/// One-euro filter (Casiez et al. 2012) for causal, low-lag smoothing.
pub struct OneEuro {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x: Option<f32>,
    dx: f32,
}

impl OneEuro {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        OneEuro { min_cutoff, beta, d_cutoff: 1.0, x: None, dx: 0.0 }
    }
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff);
        1.0 / (1.0 + tau / dt)
    }
    pub fn filter(&mut self, v: f32, dt: f32) -> f32 {
        let Some(prev) = self.x else {
            self.x = Some(v);
            return v;
        };
        let dx = (v - prev) / dt;
        let ad = Self::alpha(self.d_cutoff, dt);
        self.dx += ad * (dx - self.dx);
        let cutoff = self.min_cutoff + self.beta * self.dx.abs();
        let a = Self::alpha(cutoff, dt);
        let x = prev + a * (v - prev);
        self.x = Some(x);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rts_reduces_noise_and_keeps_trend() {
        // ramp + deterministic pseudo-noise
        let n = 200;
        let truth: Vec<f32> = (0..n).map(|i| 0.3 + 0.002 * i as f32).collect();
        let noisy: Vec<f32> = truth.iter().enumerate().map(|(i, t)| t + 0.05 * (((i * 7919) % 97) as f32 / 48.5 - 1.0)).collect();
        let conf = vec![1.0; n];
        let s = rts_smooth(&noisy, &conf, 0.2, 0.01, 0.0025);
        let err = |v: &[f32]| v.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / n as f32;
        assert!(err(&s) < err(&noisy) * 0.25, "{} vs {}", err(&s), err(&noisy));
    }

    #[test]
    fn low_confidence_samples_are_ignored() {
        let mut z = vec![0.5f32; 50];
        let mut c = vec![1.0f32; 50];
        z[25] = 0.95; // spurious detection
        c[25] = 0.02;
        let s = rts_smooth(&z, &c, 0.2, 0.01, 0.0025);
        assert!((s[25] - 0.5).abs() < 0.03, "{}", s[25]);
    }

    #[test]
    fn dead_zone_holds_still() {
        let p: Vec<f32> = (0..100).map(|i| 0.5 + 0.01 * ((i as f32) * 0.3).sin()).collect();
        let out = dead_zone(&p, 0.03);
        let spread = out.iter().cloned().fold(f32::MIN, f32::max) - out.iter().cloned().fold(f32::MAX, f32::min);
        assert!(spread < 0.005);
    }
}
