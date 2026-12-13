//! Images and pixel maths.
//!
//! * Decoded frames arrive as 8-bit sRGB (`Rgba8`).
//! * All resampling, blurring, blending and grading happens in **linear light**
//!   with premultiplied alpha (`Linear`), which is what makes dissolves, scaling
//!   and blur look physically right instead of muddy/dark at edges.
//! * Scaling uses a separable **Lanczos-3** kernel whose support widens with the
//!   downscale factor (proper anti-aliasing), with sub-pixel source offsets so a
//!   slowly panning reframe crop glides instead of stepping one pixel at a time.
//! * Output is converted back to sRGB with TPDF dither to avoid banding in
//!   gradients and blurred backgrounds.

use rayon::prelude::*;
use std::sync::OnceLock;

#[derive(Clone, Debug, Default)]
pub struct Rgba8 {
    pub w: u32,
    pub h: u32,
    pub data: Vec<u8>,
}

impl Rgba8 {
    pub fn new(w: u32, h: u32) -> Self {
        Rgba8 { w, h, data: vec![0; (w * h * 4) as usize] }
    }
    #[inline]
    pub fn px(&self, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * self.w + x) * 4) as usize;
        [self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]]
    }
    /// Rec.709 luma of every pixel (sRGB-encoded values, 0..1), for analysis.
    pub fn luma(&self) -> Vec<f32> {
        self.data.chunks_exact(4).map(|p| (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0).collect()
    }
}

/// Premultiplied linear-light RGBA, f32.
#[derive(Clone, Debug, Default)]
pub struct Linear {
    pub w: u32,
    pub h: u32,
    pub data: Vec<[f32; 4]>,
}

impl Linear {
    pub fn new(w: u32, h: u32) -> Self {
        Linear { w, h, data: vec![[0.0; 4]; (w * h) as usize] }
    }
    pub fn filled(w: u32, h: u32, c: [f32; 4]) -> Self {
        Linear { w, h, data: vec![c; (w * h) as usize] }
    }
    pub fn from_rgba8(src: &Rgba8) -> Linear {
        let lut = srgb_to_linear_lut();
        let data = src
            .data
            .par_chunks_exact(4)
            .map(|p| {
                let a = p[3] as f32 / 255.0;
                [lut[p[0] as usize] * a, lut[p[1] as usize] * a, lut[p[2] as usize] * a, a]
            })
            .collect();
        Linear { w: src.w, h: src.h, data }
    }
}

/// sRGB transfer function (IEC 61966-2-1), decode.
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
/// sRGB transfer function, encode.
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = srgb_to_linear(i as f32 / 255.0);
        }
        t
    })
}

const ENC_LUT_N: usize = 1 << 14;
fn linear_to_srgb_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| (0..=ENC_LUT_N).map(|i| linear_to_srgb(i as f32 / ENC_LUT_N as f32) * 255.0).collect())
}

#[inline]
fn encode(v: f32, lut: &[f32]) -> f32 {
    let x = v.clamp(0.0, 1.0) * ENC_LUT_N as f32;
    let i = x as usize;
    if i >= ENC_LUT_N {
        return lut[ENC_LUT_N];
    }
    let f = x - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * f
}

/// Cheap integer hash → uniform [0,1) (used for dither noise).
#[inline]
fn hash01(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

fn dither_table() -> &'static [[f32; 3]] {
    // 128×128 tile of triangular-PDF noise (sum of two uniforms − 1), per channel
    static T: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    T.get_or_init(|| {
        (0..128u32 * 128)
            .map(|i| {
                let mut v = [0f32; 3];
                for (c, x) in v.iter_mut().enumerate() {
                    let b = i.wrapping_mul(0x9e37_79b9) ^ (c as u32).wrapping_mul(0x85eb_ca6b);
                    *x = (hash01(b) + hash01(b ^ 0x68e3_1da4) - 1.0) * 0.5;
                }
                v
            })
            .collect()
    })
}

/// Convert to 8-bit sRGB with triangular-PDF dither (±1 LSB), alpha unpremultiplied.
/// The noise tile is shifted every frame (`seed`) so it never forms a static pattern.
pub fn to_rgba8(img: &Linear, seed: u32) -> Rgba8 {
    let lut = linear_to_srgb_lut();
    let dt = dither_table();
    let w = img.w as usize;
    let (ox, oy) = ((seed.wrapping_mul(37) % 128) as usize, (seed.wrapping_mul(91) % 128) as usize);
    let mut out = vec![0u8; img.data.len() * 4];
    out.par_chunks_exact_mut(w * 4).zip(img.data.par_chunks_exact(w)).enumerate().for_each(|(y, (orow, irow))| {
        let trow = &dt[((y + oy) & 127) * 128..((y + oy) & 127) * 128 + 128];
        for (x, (o, p)) in orow.chunks_exact_mut(4).zip(irow.iter()).enumerate() {
            let a = p[3].clamp(0.0, 1.0);
            let inv = if a > 0.999 {
                1.0
            } else if a > 1e-6 {
                1.0 / a
            } else {
                0.0
            };
            let d = trow[(x + ox) & 127];
            for c in 0..3 {
                o[c] = (encode(p[c] * inv, lut) + d[c]).round().clamp(0.0, 255.0) as u8;
            }
            o[3] = (a * 255.0).round() as u8;
        }
    });
    Rgba8 { w: img.w, h: img.h, data: out }
}

/// Lanczos-3 kernel: sinc(x)·sinc(x/3) for |x|<3.
#[inline]
pub fn lanczos3(x: f64) -> f64 {
    let x = x.abs();
    if x < 1e-8 {
        1.0
    } else if x >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * x;
        3.0 * px.sin() * (px / 3.0).sin() / (px * px)
    }
}

/// Filter taps for one output sample.
#[derive(Clone, Debug)]
pub struct Taps {
    pub first: usize,
    pub w: Vec<f32>,
}

/// Compute Lanczos taps mapping `dst_len` outputs onto the source interval
/// `[start, start+len)` (in source pixels, fractional allowed).
pub fn lanczos_taps(src_len: usize, start: f64, len: f64, dst_len: usize) -> Vec<Taps> {
    let scale = len / dst_len as f64;
    let fscale = scale.max(1.0); // widen kernel when downscaling = anti-aliasing
    let support = 3.0 * fscale;
    let last = src_len as i64 - 1;
    (0..dst_len)
        .map(|i| {
            let center = start + (i as f64 + 0.5) * scale;
            let lo = (center - support).floor() as i64;
            let hi = (center + support).ceil() as i64;
            let first = lo.clamp(0, last) as usize;
            let end = hi.clamp(0, last) as usize;
            let mut w = vec![0f64; end - first + 1];
            for j in lo..=hi {
                let k = lanczos3((j as f64 + 0.5 - center) / fscale);
                let jc = j.clamp(0, last) as usize; // clamp-to-edge
                w[jc - first] += k;
            }
            let s: f64 = w.iter().sum();
            let s = if s.abs() < 1e-12 { 1.0 } else { s };
            Taps { first, w: w.into_iter().map(|v| (v / s) as f32).collect() }
        })
        .collect()
}

/// Crop the region (x, y, w, h) out of `src` (sub-pixel accurate) and resample it
/// to `dst_w × dst_h` with Lanczos-3, in linear light. Regions may extend past the
/// source edge (edge pixels are repeated).
pub fn resample_region(src: &Rgba8, region: [f64; 4], dst_w: u32, dst_h: u32) -> Linear {
    let [rx, ry, rw, rh] = region;
    let hx = lanczos_taps(src.w as usize, rx, rw, dst_w as usize);
    let vy = lanczos_taps(src.h as usize, ry, rh, dst_h as usize);
    let row_lo = vy.iter().map(|t| t.first).min().unwrap_or(0);
    let row_hi = vy.iter().map(|t| t.first + t.w.len()).max().unwrap_or(0);
    let col_lo = hx.iter().map(|t| t.first).min().unwrap_or(0);
    let col_hi = hx.iter().map(|t| t.first + t.w.len()).max().unwrap_or(0);
    let lut = srgb_to_linear_lut();
    let sw = src.w as usize;
    let dw = dst_w as usize;
    // Horizontal pass: only the source rows/cols we actually need.
    let tmp: Vec<Vec<[f32; 4]>> = (row_lo..row_hi)
        .into_par_iter()
        .map(|y| {
            let row = &src.data[y * sw * 4..(y + 1) * sw * 4];
            let lin: Vec<[f32; 4]> = (col_lo..col_hi)
                .map(|x| {
                    let p = &row[x * 4..x * 4 + 4];
                    let a = p[3] as f32 / 255.0;
                    [lut[p[0] as usize] * a, lut[p[1] as usize] * a, lut[p[2] as usize] * a, a]
                })
                .collect();
            hx.iter()
                .map(|t| {
                    let mut acc = [0f32; 4];
                    for (k, &wk) in t.w.iter().enumerate() {
                        let p = lin[t.first + k - col_lo];
                        acc[0] += p[0] * wk;
                        acc[1] += p[1] * wk;
                        acc[2] += p[2] * wk;
                        acc[3] += p[3] * wk;
                    }
                    acc
                })
                .collect()
        })
        .collect();
    // Vertical pass.
    let mut out = Linear::new(dst_w, dst_h);
    out.data.par_chunks_exact_mut(dw).enumerate().for_each(|(y, orow)| {
        let t = &vy[y];
        for (x, o) in orow.iter_mut().enumerate() {
            let mut acc = [0f32; 4];
            for (k, &wk) in t.w.iter().enumerate() {
                let p = tmp[t.first + k - row_lo][x];
                acc[0] += p[0] * wk;
                acc[1] += p[1] * wk;
                acc[2] += p[2] * wk;
                acc[3] += p[3] * wk;
            }
            // Lanczos lobes can overshoot; clamp to valid premultiplied range.
            let a = acc[3].clamp(0.0, 1.0);
            *o = [acc[0].clamp(0.0, a), acc[1].clamp(0.0, a), acc[2].clamp(0.0, a), a];
        }
    });
    out
}

/// Resample a linear image (used for the blurred-background pass).
pub fn resample_linear(src: &Linear, dst_w: u32, dst_h: u32) -> Linear {
    let hx = lanczos_taps(src.w as usize, 0.0, src.w as f64, dst_w as usize);
    let vy = lanczos_taps(src.h as usize, 0.0, src.h as f64, dst_h as usize);
    let sw = src.w as usize;
    let tmp: Vec<Vec<[f32; 4]>> = (0..src.h as usize)
        .into_par_iter()
        .map(|y| {
            let row = &src.data[y * sw..(y + 1) * sw];
            hx.iter()
                .map(|t| {
                    let mut acc = [0f32; 4];
                    for (k, &wk) in t.w.iter().enumerate() {
                        let p = row[t.first + k];
                        for c in 0..4 {
                            acc[c] += p[c] * wk;
                        }
                    }
                    acc
                })
                .collect()
        })
        .collect();
    let mut out = Linear::new(dst_w, dst_h);
    out.data.par_chunks_exact_mut(dst_w as usize).enumerate().for_each(|(y, orow)| {
        let t = &vy[y];
        for (x, o) in orow.iter_mut().enumerate() {
            let mut acc = [0f32; 4];
            for (k, &wk) in t.w.iter().enumerate() {
                let p = tmp[t.first + k][x];
                for c in 0..4 {
                    acc[c] += p[c] * wk;
                }
            }
            let a = acc[3].clamp(0.0, 1.0);
            *o = [acc[0].clamp(0.0, a), acc[1].clamp(0.0, a), acc[2].clamp(0.0, a), a];
        }
    });
    out
}

/// Gaussian blur approximated by three successive box blurs (central limit
/// theorem). Box radii are chosen per Kovesi (2010) to match σ exactly.
pub fn gaussian_blur(img: &mut Linear, sigma: f32) {
    if sigma < 0.5 {
        return;
    }
    for r in box_radii_for_gauss(sigma, 3) {
        box_blur_h(img, r);
        box_blur_v(img, r);
    }
}

fn box_radii_for_gauss(sigma: f32, n: usize) -> Vec<usize> {
    let nf = n as f32;
    let w_ideal = (12.0 * sigma * sigma / nf + 1.0).sqrt();
    let mut wl = w_ideal.floor() as i32;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wu = wl + 2;
    let m_ideal = (12.0 * sigma * sigma - nf * (wl * wl) as f32 - 4.0 * nf * wl as f32 - 3.0 * nf) / (-4.0 * wl as f32 - 4.0);
    let m = m_ideal.round() as usize;
    (0..n).map(|i| (((if i < m { wl } else { wu }) - 1) / 2).max(0) as usize).collect()
}

fn box_blur_h(img: &mut Linear, r: usize) {
    if r == 0 {
        return;
    }
    let w = img.w as usize;
    img.data.par_chunks_exact_mut(w).for_each(|row| {
        let src = row.to_vec();
        let n = (2 * r + 1) as f32;
        let mut acc = [0f32; 4];
        let at = |i: i64| src[i.clamp(0, w as i64 - 1) as usize];
        for i in -(r as i64)..=(r as i64) {
            let p = at(i);
            for c in 0..4 {
                acc[c] += p[c];
            }
        }
        for x in 0..w {
            for c in 0..4 {
                row[x][c] = acc[c] / n;
            }
            let add = at(x as i64 + r as i64 + 1);
            let sub = at(x as i64 - r as i64);
            for c in 0..4 {
                acc[c] += add[c] - sub[c];
            }
        }
    });
}

fn box_blur_v(img: &mut Linear, r: usize) {
    if r == 0 {
        return;
    }
    let (w, h) = (img.w as usize, img.h as usize);
    let src = img.data.clone();
    let n = (2 * r + 1) as f32;
    // process columns in parallel by building transposed output
    let cols: Vec<Vec<[f32; 4]>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let at = |y: i64| src[y.clamp(0, h as i64 - 1) as usize * w + x];
            let mut acc = [0f32; 4];
            for i in -(r as i64)..=(r as i64) {
                let p = at(i);
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
            let mut col = Vec::with_capacity(h);
            for y in 0..h {
                col.push([acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n]);
                let add = at(y as i64 + r as i64 + 1);
                let sub = at(y as i64 - r as i64);
                for c in 0..4 {
                    acc[c] += add[c] - sub[c];
                }
            }
            col
        })
        .collect();
    img.data.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for (x, p) in row.iter_mut().enumerate() {
            *p = cols[x][y];
        }
    });
}

/// Porter-Duff "over" of `src` onto `dst` at offset (x, y) with extra opacity.
pub fn composite_over(dst: &mut Linear, src: &Linear, x: i32, y: i32, opacity: f32) {
    let (dw, dh) = (dst.w as i32, dst.h as i32);
    let sw = src.w as usize;
    let dwu = dst.w as usize;
    dst.data.par_chunks_exact_mut(dwu).enumerate().for_each(|(dy, row)| {
        let sy = dy as i32 - y;
        if sy < 0 || sy >= src.h as i32 {
            return;
        }
        let x0 = x.max(0);
        let x1 = (x + src.w as i32).min(dw);
        for dx in x0..x1 {
            let s = src.data[sy as usize * sw + (dx - x) as usize];
            let a = s[3] * opacity;
            if a <= 0.0 {
                continue;
            }
            let d = &mut row[dx as usize];
            let k = 1.0 - a;
            for c in 0..3 {
                d[c] = s[c] * opacity + d[c] * k;
            }
            d[3] = a + d[3] * k;
        }
    });
    let _ = dh;
}

/// Linear interpolation between two same-size images (dissolves).
pub fn mix(a: &Linear, b: &Linear, t: f32) -> Linear {
    let data = a
        .data
        .par_iter()
        .zip(b.data.par_iter())
        .map(|(p, q)| [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t, p[3] + (q[3] - p[3]) * t])
        .collect();
    Linear { w: a.w, h: a.h, data }
}

/// Multiply colour (fades to black, background dimming).
pub fn scale_rgb(img: &mut Linear, k: f32) {
    img.data.par_iter_mut().for_each(|p| {
        p[0] *= k;
        p[1] *= k;
        p[2] *= k;
    });
}

/// Blend toward a flat colour (flash transitions).
pub fn blend_color(img: &mut Linear, c: [f32; 3], t: f32) {
    img.data.par_iter_mut().for_each(|p| {
        for i in 0..3 {
            p[i] += (c[i] * p[3] - p[i]) * t;
        }
    });
}

/// Monotone 1-D curve sampled on a square-root grid (dense near black where
/// the eye is most sensitive), linearly interpolated.
struct Curve {
    v: Vec<f32>,
    max: f32,
}

impl Curve {
    const N: usize = 4096;
    fn new(max: f32, f: impl Fn(f32) -> f32) -> Curve {
        Curve { v: (0..=Self::N).map(|i| f((i as f32 / Self::N as f32).powi(2) * max)).collect(), max }
    }
    #[inline]
    fn at(&self, x: f32, f: impl Fn(f32) -> f32) -> f32 {
        if x <= 0.0 {
            return self.v[0];
        }
        if x >= self.max {
            return f(x);
        }
        let u = (x / self.max).sqrt() * Self::N as f32;
        let i = u as usize;
        let t = u - i as f32;
        self.v[i] + (self.v[(i + 1).min(Self::N)] - self.v[i]) * t
    }
}

/// Apply a global grade in linear light (opaque canvas).
pub fn apply_grade(img: &mut Linear, g: &crate::project::Grade) {
    if g.is_identity() {
        return;
    }
    let ex = 2f32.powf(g.exposure);
    let wr = 1.0 + 0.35 * g.temperature;
    let wb = 1.0 - 0.35 * g.temperature;
    // keep luminance constant under white-balance shift
    let norm = 1.0 / (0.2126 * wr + 0.7152 + 0.0722 * wb);
    let (c, s, lift) = (g.contrast, g.saturation, g.lift);
    // contrast pivots on 18% grey in log2 space: y = 0.18·(x/0.18)^c
    let contrast = move |x: f32| if x > 0.0 { 0.18 * (x / 0.18).powf(c) } else { 0.0 };
    let finish = move |x: f32| soft_clip(lift + x.max(0.0) * (1.0 - lift));
    let c_lut = Curve::new(8.0, contrast);
    let f_lut = Curve::new(8.0, finish);
    let do_c = (c - 1.0).abs() > 1e-4;
    let do_s = (s - 1.0).abs() > 1e-4;
    img.data.par_iter_mut().for_each(|p| {
        let a = p[3].max(1e-6);
        let mut v = [p[0] / a * ex * wr * norm, p[1] / a * ex * norm, p[2] / a * ex * wb * norm];
        if do_c {
            for x in &mut v {
                *x = c_lut.at(*x, contrast);
            }
        }
        if do_s {
            let l = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
            for x in &mut v {
                *x = (l + (*x - l) * s).max(0.0);
            }
        }
        for x in &mut v {
            *x = f_lut.at(*x, finish);
        }
        p[0] = v[0] * a;
        p[1] = v[1] * a;
        p[2] = v[2] * a;
    });
}

/// Identity below 0.8, then a smooth rational shoulder that approaches 1.0.
#[inline]
pub fn soft_clip(x: f32) -> f32 {
    const K: f32 = 0.8;
    if x <= K {
        x
    } else {
        let d = x - K;
        K + (1.0 - K) * d / (d + (1.0 - K))
    }
}

/// Small grayscale thumbnail (sRGB values) for analysis tasks.
pub fn downsample_gray(src: &Rgba8, w: u32, h: u32) -> Vec<f32> {
    let lin = resample_region(src, [0.0, 0.0, src.w as f64, src.h as f64], w, h);
    lin.data.iter().map(|p| linear_to_srgb(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_roundtrip() {
        for i in 0..=255u32 {
            let v = i as f32 / 255.0;
            assert!((linear_to_srgb(srgb_to_linear(v)) - v).abs() < 1e-5);
        }
    }

    #[test]
    fn taps_are_normalised_and_identity_at_1x() {
        let t = lanczos_taps(100, 0.0, 100.0, 100);
        for (i, tap) in t.iter().enumerate() {
            let s: f32 = tap.w.iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
            // at 1:1 the kernel samples integer offsets → a delta
            let peak = tap.w.iter().cloned().fold(0f32, f32::max);
            assert!(peak > 0.999, "i={i} peak={peak}");
        }
    }

    #[test]
    fn flat_field_stays_flat() {
        let mut src = Rgba8::new(64, 36);
        for p in src.data.chunks_exact_mut(4) {
            p.copy_from_slice(&[120, 60, 200, 255]);
        }
        let out = resample_region(&src, [3.3, 2.7, 40.0, 22.5], 128, 72);
        let back = to_rgba8(&out, 1);
        for p in back.data.chunks_exact(4) {
            assert!((p[0] as i32 - 120).abs() <= 1 && (p[1] as i32 - 60).abs() <= 1 && (p[2] as i32 - 200).abs() <= 1);
        }
    }

    #[test]
    fn downscale_preserves_mean_light() {
        // a 1px black/white checkerboard must average to 50% *linear* light,
        // i.e. sRGB ~188, not 128 (the classic gamma-incorrect scaling bug).
        let mut src = Rgba8::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                let i = ((y * 64 + x) * 4) as usize;
                src.data[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let out = to_rgba8(&resample_region(&src, [0.0, 0.0, 64.0, 64.0], 8, 8), 3);
        let mean: f32 = out.data.chunks_exact(4).map(|p| p[0] as f32).sum::<f32>() / 64.0;
        assert!((mean - 187.5).abs() < 3.0, "mean {mean}");
    }

    #[test]
    fn gaussian_radii_match_sigma() {
        // variance of n boxes of radius r is n*((2r+1)^2-1)/12
        for sigma in [2.0f32, 5.0, 13.0] {
            let rs = box_radii_for_gauss(sigma, 3);
            let var: f32 = rs.iter().map(|&r| (((2 * r + 1) * (2 * r + 1)) as f32 - 1.0) / 12.0).sum();
            assert!((var.sqrt() - sigma).abs() < 0.6, "sigma {sigma} got {}", var.sqrt());
        }
    }

    #[test]
    fn grade_identity_is_noop_and_soft_clip_monotone() {
        let mut img = Linear::filled(4, 4, [0.2, 0.3, 0.4, 1.0]);
        apply_grade(&mut img, &crate::project::Grade::default());
        assert_eq!(img.data[0], [0.2, 0.3, 0.4, 1.0]);
        // the LUT path matches the exact maths
        let g = crate::project::Grade { contrast: 1.2, lift: 0.02, ..Default::default() };
        for v in [0.001f32, 0.05, 0.18, 0.5, 0.9, 3.0] {
            let mut im = Linear::filled(1, 1, [v, v, v, 1.0]);
            apply_grade(&mut im, &g);
            let exact = soft_clip(0.02 + 0.18 * (v / 0.18).powf(1.2) * 0.98);
            assert!((im.data[0][0] - exact).abs() < 1e-3 * exact.max(0.01), "{v}: {} vs {exact}", im.data[0][0]);
        }
        let mut last = 0.0;
        for i in 0..200 {
            let v = soft_clip(i as f32 / 50.0);
            assert!(v >= last && v <= 1.0);
            last = v;
        }
    }
}
