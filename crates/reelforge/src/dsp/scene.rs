//! Shot-boundary (scene cut) detection.
//!
//! Each sampled frame becomes a 16×4×4 HSV histogram plus a 32×18 luma
//! thumbnail. The frame-to-frame distance mixes Bhattacharyya distance between
//! histograms (robust to motion) with mean absolute luma difference (catches
//! cuts between similarly coloured shots). A cut is declared where the distance
//! is an outlier against its local neighbourhood: d > median + k·MAD (robust
//! statistics, so a shaky or fast-moving shot doesn't trigger false cuts).

use crate::dsp::image::Rgba8;

pub struct FrameSig {
    hist: Vec<f32>,
    luma: Vec<f32>,
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let h = if d < 1e-6 {
        0.0
    } else if mx == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } / 6.0;
    let s = if mx > 0.0 { d / mx } else { 0.0 };
    (h, s, mx)
}

/// Signature of a (small) frame.
pub fn signature(img: &Rgba8) -> FrameSig {
    let mut hist = vec![0f32; 16 * 4 * 4];
    let n = (img.w * img.h) as f32;
    for p in img.data.chunks_exact(4) {
        let (h, s, v) = rgb_to_hsv(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
        let hi = ((h * 16.0) as usize).min(15);
        let si = ((s * 4.0) as usize).min(3);
        let vi = ((v * 4.0) as usize).min(3);
        hist[hi * 16 + si * 4 + vi] += 1.0 / n;
    }
    let thumb = crate::dsp::image::downsample_gray(img, 32, 18);
    FrameSig { hist, luma: thumb }
}

pub fn distance(a: &FrameSig, b: &FrameSig) -> f32 {
    let bc: f32 = a.hist.iter().zip(&b.hist).map(|(x, y)| (x * y).sqrt()).sum();
    let bhatt = (1.0 - bc.min(1.0)).max(0.0).sqrt();
    let mad: f32 = a.luma.iter().zip(&b.luma).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.luma.len().max(1) as f32;
    0.6 * bhatt + 0.4 * (mad * 2.5).min(1.0)
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Indices `i` where a cut happens between sample i-1 and i.
pub fn detect_cuts(dists: &[f32], sample_hz: f32, min_gap_s: f32) -> Vec<usize> {
    let w = (sample_hz * 2.0) as usize + 2;
    let min_gap = (min_gap_s * sample_hz).ceil() as usize;
    let mut cuts: Vec<usize> = vec![];
    for i in 1..dists.len() {
        let lo = i.saturating_sub(w);
        let hi = (i + w + 1).min(dists.len());
        let mut neigh: Vec<f32> = (lo..hi).filter(|&j| j != i).map(|j| dists[j]).collect();
        let med = median(&mut neigh);
        let mut dev: Vec<f32> = neigh.iter().map(|x| (x - med).abs()).collect();
        let mad = median(&mut dev) * 1.4826;
        let d = dists[i];
        if d > 0.28 && d > med + 6.0 * mad.max(0.02) {
            if let Some(&last) = cuts.last() {
                if i - last < min_gap {
                    if d > dists[last] {
                        cuts.pop();
                    } else {
                        continue;
                    }
                }
            }
            cuts.push(i);
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(r: u8, g: u8, b: u8, noise: u32) -> Rgba8 {
        let mut img = Rgba8::new(64, 36);
        for (i, p) in img.data.chunks_exact_mut(4).enumerate() {
            let n = ((i as u32).wrapping_mul(2654435761u32).wrapping_add(noise.wrapping_mul(97)) >> 28) as u8;
            p.copy_from_slice(&[r.saturating_add(n), g.saturating_add(n), b, 255]);
        }
        img
    }

    #[test]
    fn detects_hard_cuts_only() {
        let mut sigs = vec![];
        for i in 0..40u32 {
            let f = if i < 20 { flat(200, 40, 40, i) } else { flat(30, 60, 210, i) };
            sigs.push(signature(&f));
        }
        let d: Vec<f32> = (0..sigs.len()).map(|i| if i == 0 { 0.0 } else { distance(&sigs[i - 1], &sigs[i]) }).collect();
        assert_eq!(detect_cuts(&d, 5.0, 0.5), vec![20]);
    }
}
