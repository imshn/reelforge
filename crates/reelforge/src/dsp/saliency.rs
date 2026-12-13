//! Where is the subject? A fast, model-free saliency estimate used by
//! auto-reframe. Three cues are fused:
//!
//! 1. **Spectral residual** saliency (Hou & Zhang, CVPR 2007): the log
//!    amplitude spectrum minus its local average, transformed back, highlights
//!    "unexpected" structure such as a person against a background.
//! 2. **Skin-tone likelihood** in YCbCr (Gaussian around Cb≈110, Cr≈150),
//!    a strong prior for faces in talking-head footage.
//! 3. **Motion energy** |Iₜ − Iₜ₋₁|, for gestures and moving subjects.
//!
//! A mild centre prior breaks ties. The subject position is the centroid of
//! the squared fused map (squaring concentrates mass on the peak), and the
//! confidence is how concentrated that mass is.

use crate::dsp::image::Rgba8;
use rustfft::{num_complex::Complex32, FftPlanner};

pub const SAL_W: usize = 64;
pub const SAL_H: usize = 64;

fn resize_gray_nearest(img: &Rgba8, w: usize, h: usize) -> Vec<f32> {
    // area average (box) — plenty for a 64×64 analysis grid
    let mut out = vec![0f32; w * h];
    let (sw, sh) = (img.w as usize, img.h as usize);
    for y in 0..h {
        let y0 = y * sh / h;
        let y1 = ((y + 1) * sh / h).max(y0 + 1);
        for x in 0..w {
            let x0 = x * sw / w;
            let x1 = ((x + 1) * sw / w).max(x0 + 1);
            let mut acc = 0.0;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let i = (yy * sw + xx) * 4;
                    acc += 0.299 * img.data[i] as f32 + 0.587 * img.data[i + 1] as f32 + 0.114 * img.data[i + 2] as f32;
                }
            }
            out[y * w + x] = acc / ((y1 - y0) * (x1 - x0)) as f32 / 255.0;
        }
    }
    out
}

fn fft2d(data: &mut [Complex32], w: usize, h: usize, inverse: bool) {
    let mut planner = FftPlanner::<f32>::new();
    let fw = if inverse { planner.plan_fft_inverse(w) } else { planner.plan_fft_forward(w) };
    let fh = if inverse { planner.plan_fft_inverse(h) } else { planner.plan_fft_forward(h) };
    for row in data.chunks_exact_mut(w) {
        fw.process(row);
    }
    let mut col = vec![Complex32::new(0.0, 0.0); h];
    for x in 0..w {
        for y in 0..h {
            col[y] = data[y * w + x];
        }
        fh.process(&mut col);
        for y in 0..h {
            data[y * w + x] = col[y];
        }
    }
}

fn box3(v: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; v.len()];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            let mut n = 0.0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                        acc += v[yy as usize * w + xx as usize];
                        n += 1.0;
                    }
                }
            }
            out[y * w + x] = acc / n;
        }
    }
    out
}

fn normalise(v: &mut [f32]) {
    let mx = v.iter().cloned().fold(0f32, f32::max);
    let mn = v.iter().cloned().fold(f32::MAX, f32::min);
    let r = (mx - mn).max(1e-9);
    for x in v.iter_mut() {
        *x = (*x - mn) / r;
    }
}

/// Spectral-residual saliency of a 64×64 grayscale image.
pub fn spectral_residual(gray: &[f32]) -> Vec<f32> {
    let (w, h) = (SAL_W, SAL_H);
    let mut c: Vec<Complex32> = gray.iter().map(|&v| Complex32::new(v, 0.0)).collect();
    fft2d(&mut c, w, h, false);
    let logamp: Vec<f32> = c.iter().map(|z| (z.norm() + 1e-6).ln()).collect();
    let avg = box3(&logamp, w, h);
    for (i, z) in c.iter_mut().enumerate() {
        let ph = z.arg();
        let r = (logamp[i] - avg[i]).exp();
        *z = Complex32::from_polar(r, ph);
    }
    fft2d(&mut c, w, h, true);
    let mut s: Vec<f32> = c.iter().map(|z| z.norm_sqr()).collect();
    for _ in 0..3 {
        s = box3(&s, w, h);
    }
    normalise(&mut s);
    s
}

fn skin_map(img: &Rgba8) -> Vec<f32> {
    let (w, h) = (SAL_W, SAL_H);
    let (sw, sh) = (img.w as usize, img.h as usize);
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * sh / h) * sw + x * sw / w) * 4;
            let (r, g, b) = (img.data[i] as f32, img.data[i + 1] as f32, img.data[i + 2] as f32);
            let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            let yv = 0.299 * r + 0.587 * g + 0.114 * b;
            let d = ((cb - 110.0) / 11.0).powi(2) + ((cr - 150.0) / 9.0).powi(2);
            out[y * w + x] = if yv > 40.0 && yv < 245.0 { (-0.5 * d).exp() } else { 0.0 };
        }
    }
    box3(&out, w, h)
}

/// State carried between frames (previous grayscale for motion).
#[derive(Default)]
pub struct SaliencyTracker {
    prev: Option<Vec<f32>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Subject {
    pub cx: f32,
    pub cy: f32,
    pub confidence: f32,
}

impl SaliencyTracker {
    pub fn observe(&mut self, img: &Rgba8) -> Subject {
        let (w, h) = (SAL_W, SAL_H);
        let gray = resize_gray_nearest(img, w, h);
        let sr = spectral_residual(&gray);
        let skin = skin_map(img);
        let motion: Vec<f32> = match &self.prev {
            Some(p) => {
                let mut m: Vec<f32> = gray.iter().zip(p).map(|(a, b)| (a - b).abs()).collect();
                m = box3(&box3(&m, w, h), w, h);
                let mx = m.iter().cloned().fold(0f32, f32::max);
                if mx > 0.02 {
                    normalise(&mut m);
                } else {
                    m.iter_mut().for_each(|v| *v = 0.0);
                }
                m
            }
            None => vec![0.0; w * h],
        };
        self.prev = Some(gray);
        let skin_mass: f32 = skin.iter().sum::<f32>() / (w * h) as f32;
        let ws = if skin_mass > 0.01 { 0.45 } else { 0.1 };
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut m = 0.0f64;
        let mut fused = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let nx = (x as f32 + 0.5) / w as f32 - 0.5;
                let ny = (y as f32 + 0.5) / h as f32 - 0.45;
                let center = (-(nx * nx + ny * ny) / (2.0 * 0.32 * 0.32)).exp();
                let f = (0.35 * sr[i] + ws * skin[i] + 0.25 * motion[i]) * (0.4 + 0.6 * center);
                let f2 = (f * f) as f64;
                fused[i] = f;
                sx += f2 * (x as f64 + 0.5);
                sy += f2 * (y as f64 + 0.5);
                m += f2;
            }
        }
        if m < 1e-9 {
            return Subject { cx: 0.5, cy: 0.5, confidence: 0.0 };
        }
        let cx = (sx / m) as f32 / w as f32;
        let cy = (sy / m) as f32 / h as f32;
        // confidence: share of mass within a radius around the centroid vs uniform
        let mut near = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 + 0.5) / w as f32 - cx;
                let dy = (y as f32 + 0.5) / h as f32 - cy;
                if dx * dx + dy * dy < 0.2 * 0.2 {
                    near += (fused[y * w + x] as f64).powi(2);
                }
            }
        }
        let share = (near / m) as f32;
        let uniform = std::f32::consts::PI * 0.04;
        let confidence = ((share - uniform) / (1.0 - uniform)).clamp(0.0, 1.0);
        Subject { cx, cy, confidence }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_face_coloured_blob_off_centre() {
        let mut img = Rgba8::new(160, 90);
        for (i, p) in img.data.chunks_exact_mut(4).enumerate() {
            let (x, y) = ((i % 160) as f32, (i / 160) as f32);
            let in_blob = (x - 120.0).powi(2) / 300.0 + (y - 40.0).powi(2) / 500.0 < 1.0;
            let c = if in_blob { [224, 172, 140, 255] } else { [40, 60, 70, 255] };
            p.copy_from_slice(&c);
        }
        let mut t = SaliencyTracker::default();
        let s = t.observe(&img);
        assert!(s.cx > 0.65, "{s:?}");
        assert!(s.confidence > 0.3, "{s:?}");
    }
}
