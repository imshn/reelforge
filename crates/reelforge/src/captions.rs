//! Caption cues (from word timestamps) and their rendering.
//!
//! Text is rasterised with fontdue, outlines come from an exact Euclidean
//! distance transform (perfectly round strokes at any width), drop shadows
//! from a Gaussian blur, and everything is composited in linear light.

use crate::ai::transcript::{normalize, srt_time};
use crate::dsp::edt::distance_to;
use crate::dsp::image::{gaussian_blur, srgb_to_linear, Linear};
use crate::project::{CaptionPreset, CaptionStyle, Project, TextOverlay, TrackKind};
use crate::time::Time;
use std::collections::HashMap;
use std::sync::OnceLock;

static HEAVY: &[u8] = include_bytes!("../../../assets/fonts/InterDisplay-ExtraBold.otf");
static REGULAR: &[u8] = include_bytes!("../../../assets/fonts/Inter-SemiBold.otf");

fn fonts() -> &'static [fontdue::Font; 2] {
    static F: OnceLock<[fontdue::Font; 2]> = OnceLock::new();
    F.get_or_init(|| {
        let s = fontdue::FontSettings::default();
        [fontdue::Font::from_bytes(HEAVY, s).expect("heavy font"), fontdue::Font::from_bytes(REGULAR, fontdue::FontSettings::default()).expect("regular font")]
    })
}

#[derive(Clone, Debug)]
pub struct CueWord {
    pub text: String,
    pub start: Time,
    pub end: Time,
}

#[derive(Clone, Debug)]
pub struct Cue {
    pub start: Time,
    pub end: Time,
    pub words: Vec<CueWord>,
}

impl Cue {
    pub fn text(&self) -> String {
        self.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
    }
}

/// Map every spoken word on the main track onto the timeline and group into cues.
pub fn build_cues(p: &Project) -> Vec<Cue> {
    let mut words: Vec<CueWord> = vec![];
    if let Some(track) = p.tracks.iter().find(|t| t.kind == TrackKind::Video && !t.hidden) {
        for c in &track.clips {
            let Some(a) = p.asset(c.asset) else { continue };
            let Some(tr) = &a.transcript else { continue };
            for w in &tr.words {
                // a word is shown if most of it survives the cut
                let s = w.start.max(c.src_in);
                let e = w.end.min(c.src_out);
                if e <= s || (e - s).0 * 2 < (w.end - w.start).0 {
                    continue;
                }
                if crate::ai::transcript::FILLERS.contains(&w.norm().as_str()) {
                    continue;
                }
                words.push(CueWord { text: w.text.trim().to_string(), start: c.to_timeline(s), end: c.to_timeline(e) });
            }
        }
    }
    words.sort_by_key(|w| w.start);
    group(&words, &p.captions)
}

fn group(words: &[CueWord], style: &CaptionStyle) -> Vec<Cue> {
    let max_chars = match style.preset {
        CaptionPreset::BoldPop => 18 + 4 * style.max_words.saturating_sub(3),
        _ => 14 * style.max_words.max(1) / 2 + 12,
    };
    let mut cues: Vec<Cue> = vec![];
    let mut cur: Vec<CueWord> = vec![];
    let flush = |cur: &mut Vec<CueWord>, cues: &mut Vec<Cue>| {
        if cur.is_empty() {
            return;
        }
        cues.push(Cue { start: cur[0].start, end: cur[cur.len() - 1].end, words: std::mem::take(cur) });
    };
    for w in words {
        if let Some(last) = cur.last() {
            let chars: usize = cur.iter().map(|x| x.text.len() + 1).sum::<usize>() + w.text.len();
            let gap = w.start - last.end;
            let punct = last.text.ends_with(['.', '?', '!', ',', ';', ':']);
            let too_long = (w.end - cur[0].start) > Time::from_secs(3.0);
            if cur.len() >= style.max_words || chars > max_chars || gap > Time::from_secs(0.6) || punct || too_long {
                flush(&mut cur, &mut cues);
            }
        }
        cur.push(w.clone());
    }
    flush(&mut cur, &mut cues);
    // hold each cue until the next one (or briefly past its last word)
    for i in 0..cues.len() {
        let next = cues.get(i + 1).map(|c| c.start).unwrap_or(Time::MAX);
        cues[i].end = (cues[i].end + Time::from_secs(0.35)).min(next);
    }
    cues
}

/// SubRip file for the cues (for uploading as a separate caption track).
pub fn to_srt(cues: &[Cue]) -> String {
    let mut s = String::new();
    for (i, c) in cues.iter().enumerate() {
        s.push_str(&format!("{}\n{} --> {}\n{}\n\n", i + 1, srt_time(c.start), srt_time(c.end), c.text()));
    }
    s
}

fn lin(c: [u8; 3]) -> [f32; 3] {
    [srgb_to_linear(c[0] as f32 / 255.0), srgb_to_linear(c[1] as f32 / 255.0), srgb_to_linear(c[2] as f32 / 255.0)]
}

/// Glyph cache + layout.
#[derive(Default)]
pub struct TextRenderer {
    cache: HashMap<(usize, char, u32), (fontdue::Metrics, Vec<u8>)>,
    /// Finished caption images: (cue start, size px, highlight mask, canvas w) → image.
    images: HashMap<(i64, u32, u64, u32), std::sync::Arc<Linear>>,
}

struct Run {
    text: String,
    color: [f32; 3],
}

impl TextRenderer {
    fn glyph(&mut self, font: usize, ch: char, px: u32) -> &(fontdue::Metrics, Vec<u8>) {
        if self.cache.len() > 4000 {
            self.cache.clear();
        }
        self.cache.entry((font, ch, px)).or_insert_with(|| fonts()[font].rasterize(ch, px as f32))
    }

    fn measure(&mut self, font: usize, s: &str, px: u32) -> f32 {
        let f = &fonts()[font];
        let mut w = 0.0;
        let mut prev: Option<char> = None;
        for ch in s.chars() {
            if let Some(p) = prev {
                w += f.horizontal_kern(p, ch, px as f32).unwrap_or(0.0);
            }
            w += self.glyph(font, ch, px).0.advance_width;
            prev = Some(ch);
        }
        w
    }

    /// Lay out runs (words) into centred lines no wider than `max_w` and
    /// rasterise them. Returns (coverage, colour per pixel, width, height, margin).
    fn raster(&mut self, font: usize, runs: &[Run], px: u32, max_w: f32, margin: usize) -> (Vec<f32>, Vec<[f32; 3]>, usize, usize) {
        let space = self.measure(font, " ", px);
        let widths: Vec<f32> = runs.iter().map(|r| self.measure(font, &r.text, px)).collect();
        let mut lines: Vec<Vec<usize>> = vec![vec![]];
        let mut lw = 0.0;
        for (i, &w) in widths.iter().enumerate() {
            let add = if lines.last().unwrap().is_empty() { w } else { space + w };
            if lw + add > max_w && !lines.last().unwrap().is_empty() {
                lines.push(vec![i]);
                lw = w;
            } else {
                lines.last_mut().unwrap().push(i);
                lw += add;
            }
        }
        let line_w: Vec<f32> = lines.iter().map(|l| l.iter().map(|&i| widths[i]).sum::<f32>() + space * (l.len().saturating_sub(1)) as f32).collect();
        let lm = fonts()[font].horizontal_line_metrics(px as f32).unwrap();
        let line_h = (lm.ascent - lm.descent) * 1.02;
        let bw = line_w.iter().cloned().fold(0f32, f32::max).ceil() as usize + 2 * margin;
        let bh = (line_h * lines.len() as f32).ceil() as usize + 2 * margin;
        let mut cov = vec![0f32; bw * bh];
        let mut col = vec![[1f32; 3]; bw * bh];
        for (li, line) in lines.iter().enumerate() {
            let mut pen = margin as f32 + (bw as f32 - 2.0 * margin as f32 - line_w[li]) / 2.0;
            let baseline = margin as f32 + li as f32 * line_h + lm.ascent;
            for (k, &ri) in line.iter().enumerate() {
                if k > 0 {
                    pen += space;
                }
                let color = runs[ri].color;
                let mut prev: Option<char> = None;
                for ch in runs[ri].text.chars() {
                    if let Some(p) = prev {
                        pen += fonts()[font].horizontal_kern(p, ch, px as f32).unwrap_or(0.0);
                    }
                    let (m, bmp) = self.glyph(font, ch, px).clone();
                    let gx = (pen + m.xmin as f32).round() as i64;
                    let gy = (baseline - m.height as f32 - m.ymin as f32).round() as i64;
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let (tx, ty) = (gx + x as i64, gy + y as i64);
                            if tx < 0 || ty < 0 || tx as usize >= bw || ty as usize >= bh {
                                continue;
                            }
                            let v = bmp[y * m.width + x] as f32 / 255.0;
                            let i = ty as usize * bw + tx as usize;
                            if v > cov[i] {
                                cov[i] = v;
                                col[i] = color;
                            }
                        }
                    }
                    pen += m.advance_width;
                    prev = Some(ch);
                }
            }
        }
        (cov, col, bw, bh)
    }

    /// Fill + round outline + soft drop shadow, as a premultiplied linear image.
    fn styled(&mut self, font: usize, runs: &[Run], px: u32, max_w: f32, stroke_px: f32, outline: [f32; 3]) -> Linear {
        let shadow_off = (px as f32 * 0.05).max(1.0);
        let margin = (stroke_px + shadow_off + px as f32 * 0.12).ceil() as usize + 2;
        let (cov, col, w, h) = self.raster(font, runs, px, max_w, margin);
        let mut img = Linear::new(w as u32, h as u32);
        let outline_a: Vec<f32> = if stroke_px > 0.25 {
            let inside: Vec<bool> = cov.iter().map(|&c| c >= 0.5).collect();
            let d = distance_to(&inside, w, h);
            d.iter().zip(&cov).map(|(&d, &c)| if d == 0.0 { 1.0f32.max(c) } else { (stroke_px + 0.5 - d).clamp(0.0, 1.0) }).collect()
        } else {
            cov.clone()
        };
        // shadow layer
        let mut sh = Linear::new(w as u32, h as u32);
        let off = shadow_off.round() as usize;
        for y in 0..h {
            for x in 0..w {
                if y >= off {
                    let a = outline_a[(y - off) * w + x] * 0.5;
                    sh.data[y * w + x] = [0.0, 0.0, 0.0, a];
                }
            }
        }
        gaussian_blur(&mut sh, (px as f32 * 0.06).max(1.0));
        for i in 0..w * h {
            let s = sh.data[i];
            // outline over shadow
            let oa = outline_a[i];
            let mut p = [outline[0] * oa + s[0] * (1.0 - oa), outline[1] * oa + s[1] * (1.0 - oa), outline[2] * oa + s[2] * (1.0 - oa), oa + s[3] * (1.0 - oa)];
            // fill over outline
            let fa = cov[i];
            let c = col[i];
            for k in 0..3 {
                p[k] = c[k] * fa + p[k] * (1.0 - fa);
            }
            p[3] = fa + p[3] * (1.0 - fa);
            img.data[i] = p;
        }
        img
    }

    /// Render the caption visible at time `t`, positioned for a W×H canvas.
    pub fn caption(&mut self, cues: &[Cue], t: Time, style: &CaptionStyle, cw: u32, ch: u32) -> Option<(std::sync::Arc<Linear>, i32, i32)> {
        if !style.enabled {
            return None;
        }
        let i = cues.partition_point(|c| c.start <= t);
        if i == 0 {
            return None;
        }
        let cue = &cues[i - 1];
        if t >= cue.end {
            return None;
        }
        let base_px = (style.size * ch as f32).max(8.0);
        let age = (t - cue.start).secs() as f32;
        let scale = match style.preset {
            CaptionPreset::BoldPop => ease_out_back((age / 0.13).min(1.0), 0.82),
            _ => 1.0,
        };
        let px = (base_px * scale).round().max(6.0) as u32;
        let white = lin(style.color);
        let hl = lin(style.highlight);
        let emph: Vec<String> = style.emphasis.iter().map(|e| normalize(e)).collect();
        let runs: Vec<Run> = cue
            .words
            .iter()
            .enumerate()
            .map(|(k, w)| {
                let next_start = cue.words.get(k + 1).map(|n| n.start).unwrap_or(cue.end);
                let active = t >= w.start && t < next_start;
                let spoken = t >= w.start;
                let is_emph = emph.contains(&normalize(&w.text));
                let color = match style.preset {
                    CaptionPreset::BoldPop => {
                        if active || is_emph {
                            hl
                        } else {
                            white
                        }
                    }
                    CaptionPreset::Karaoke => {
                        if spoken || is_emph {
                            hl
                        } else {
                            white
                        }
                    }
                    CaptionPreset::Clean => {
                        if is_emph {
                            hl
                        } else {
                            white
                        }
                    }
                };
                let text = if style.uppercase { w.text.to_uppercase() } else { w.text.clone() };
                Run { text, color }
            })
            .collect();
        let font = if style.preset == CaptionPreset::Clean { 1 } else { 0 };
        let mask: u64 = runs.iter().enumerate().fold(0, |m, (k, r)| if r.color == hl && hl != white { m | (1 << (k % 64)) } else { m });
        let key = (cue.start.0, px, mask, cw);
        let img = match self.images.get(&key) {
            Some(i) => i.clone(),
            None => {
                if self.images.len() > 256 {
                    self.images.clear();
                }
                let i = std::sync::Arc::new(self.styled(font, &runs, px, cw as f32 * 0.84, style.stroke * px as f32 * 0.5, [0.0; 3]));
                self.images.insert(key, i.clone());
                i
            }
        };
        let x = (cw as i32 - img.w as i32) / 2;
        let y = (style.y * ch as f32) as i32 - img.h as i32 / 2;
        Some((img, x, y))
    }

    /// Render a title / hook overlay at time `t`.
    pub fn overlay(&mut self, o: &TextOverlay, t: Time, cw: u32, ch: u32) -> Option<(Linear, i32, i32, f32)> {
        if t < o.start || t >= o.end {
            return None;
        }
        let px = (o.size * ch as f32).round().max(8.0) as u32;
        let age = (t - o.start).secs() as f32;
        let left = (o.end - t).secs() as f32;
        let opacity = (age / 0.18).min(1.0).min(left / 0.18).clamp(0.0, 1.0);
        let text = o.text.clone();
        let img = if o.boxed {
            let run = [Run { text, color: lin([16, 16, 16]) }];
            let pad = (px as f32 * 0.45) as usize;
            let (cov, col, w, h) = self.raster(0, &run, px, cw as f32 * 0.8, pad);
            let mut img = Linear::new(w as u32, h as u32);
            let r = (px as f32 * 0.38).min(h as f32 / 2.0);
            let box_c = lin(o.color);
            for y in 0..h {
                for x in 0..w {
                    // rounded-rectangle signed distance → anti-aliased edge
                    let qx = ((x as f32 + 0.5) - w as f32 / 2.0).abs() - (w as f32 / 2.0 - r - 1.0);
                    let qy = ((y as f32 + 0.5) - h as f32 / 2.0).abs() - (h as f32 / 2.0 - r - 1.0);
                    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - r;
                    let ba = (0.5 - outside).clamp(0.0, 1.0) * 0.96;
                    let i = y * w + x;
                    let fa = cov[i];
                    let c = col[i];
                    let mut p = [box_c[0] * ba, box_c[1] * ba, box_c[2] * ba, ba];
                    for k in 0..3 {
                        p[k] = c[k] * fa + p[k] * (1.0 - fa);
                    }
                    p[3] = fa + p[3] * (1.0 - fa);
                    img.data[i] = p;
                }
            }
            img
        } else {
            self.styled(0, &[Run { text, color: lin(o.color) }], px, cw as f32 * 0.86, px as f32 * 0.08, [0.0; 3])
        };
        let slide = (1.0 - ease_out_cubic((age / 0.25).min(1.0))) * px as f32 * 0.4;
        let x = (cw as i32 - img.w as i32) / 2;
        let y = (o.y * ch as f32) as i32 - img.h as i32 / 2 + slide as i32;
        Some((img, x, y, opacity))
    }
}

pub fn ease_out_cubic(x: f32) -> f32 {
    1.0 - (1.0 - x).powi(3)
}

/// "Back" easing from `from` to 1.0 with a small overshoot (c1 = 1.70158).
pub fn ease_out_back(x: f32, from: f32) -> f32 {
    let c1 = 1.70158f32;
    let c3 = c1 + 1.0;
    let e = 1.0 + c3 * (x - 1.0).powi(3) + c1 * (x - 1.0).powi(2);
    from + (1.0 - from) * e
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(t: &str, a: f64, b: f64) -> CueWord {
        CueWord { text: t.into(), start: Time::from_secs(a), end: Time::from_secs(b) }
    }

    #[test]
    fn grouping_respects_limits() {
        let words = vec![w("This", 0.0, 0.2), w("is", 0.2, 0.3), w("really", 0.3, 0.6), w("cool.", 0.6, 0.9), w("Next", 2.0, 2.2), w("part", 2.2, 2.5)];
        let cues = group(&words, &CaptionStyle::default());
        assert_eq!(cues.len(), 3);
        assert_eq!(cues[0].text(), "This is really");
        assert!(cues[1].end <= cues[2].start);
        let srt = to_srt(&cues);
        assert!(srt.starts_with("1\n00:00:00,000 --> "));
    }

    #[test]
    fn renders_visible_text() {
        let mut r = TextRenderer::default();
        let cues = vec![Cue { start: Time::ZERO, end: Time::from_secs(1.0), words: vec![w("Hello", 0.0, 0.5), w("world", 0.5, 1.0)] }];
        let (img, x, y) = r.caption(&cues, Time::from_secs(0.6), &CaptionStyle::default(), 1080, 1920).unwrap();
        assert!(img.w > 200 && img.h > 60);
        assert!(x > 0 && y > 900);
        let opaque = img.data.iter().filter(|p| p[3] > 0.99).count();
        assert!(opaque > 1000);
        // the active word ("world") is yellow: some pixels have much more red than blue
        assert!(img.data.iter().any(|p| p[3] > 0.99 && p[0] > 0.8 && p[2] < 0.1));
        assert!((ease_out_back(1.0, 0.8) - 1.0).abs() < 1e-6);
    }
}
