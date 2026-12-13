//! Exact Euclidean distance transform (Felzenszwalb & Huttenlocher 2012),
//! O(n) per row/column via lower envelopes of parabolas. Used to draw
//! perfectly round, anti-aliased caption outlines of any thickness.

const INF: f32 = 1e20;

fn dt1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for q in 1..n {
        loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * q as f32 - 2.0 * p as f32);
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                // k == 0 and parabola q dominates from -inf
                v[0] = q;
                z[0] = -INF;
                z[1] = INF;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = INF;
            break;
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let p = v[k];
        d[q] = ((q as f32 - p as f32).powi(2)) + f[p];
    }
}

/// Distance (in pixels) from every pixel to the nearest pixel where `inside` is true.
pub fn distance_to(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut g: Vec<f32> = inside.iter().map(|&b| if b { 0.0 } else { INF }).collect();
    let m = w.max(h);
    let mut f = vec![0f32; m];
    let mut d = vec![0f32; m];
    let mut v = vec![0usize; m];
    let mut z = vec![0f32; m + 1];
    for x in 0..w {
        for y in 0..h {
            f[y] = g[y * w + x];
        }
        dt1d(&f[..h], &mut d[..h], &mut v, &mut z);
        for y in 0..h {
            g[y * w + x] = d[y];
        }
    }
    for y in 0..h {
        f[..w].copy_from_slice(&g[y * w..(y + 1) * w]);
        dt1d(&f[..w], &mut d[..w], &mut v, &mut z);
        g[y * w..(y + 1) * w].copy_from_slice(&d[..w]);
    }
    g.into_iter().map(|v| v.sqrt()).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn single_point_gives_euclidean_distance() {
        let (w, h) = (21, 15);
        let mut m = vec![false; w * h];
        m[7 * w + 10] = true;
        let d = super::distance_to(&m, w, h);
        for y in 0..h {
            for x in 0..w {
                let e = (((x as f32 - 10.0).powi(2)) + ((y as f32 - 7.0).powi(2))).sqrt();
                assert!((d[y * w + x] - e).abs() < 1e-3);
            }
        }
    }
}
