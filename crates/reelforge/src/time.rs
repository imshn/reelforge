//! Exact media time.
//!
//! All timeline maths uses *flicks* (1/705 600 000 s, the unit Facebook/Oculus
//! introduced for exactly this purpose). Every common frame rate (23.976, 24,
//! 25, 29.97, 30, 48, 50, 59.94, 60, 90, 100, 120) and every common audio rate
//! (8k, 16k, 22.05k, 44.1k, 48k, 96k) divides it evenly, so frame and sample
//! boundaries are integers and cuts never drift, no matter how many edits stack up.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

pub const FLICKS_PER_SEC: i64 = 705_600_000;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Time(pub i64);

impl Time {
    pub const ZERO: Time = Time(0);
    pub const MAX: Time = Time(i64::MAX / 4);

    pub fn from_secs(s: f64) -> Time {
        Time((s * FLICKS_PER_SEC as f64).round() as i64)
    }
    pub fn from_millis(ms: i64) -> Time {
        Time(ms * (FLICKS_PER_SEC / 1000))
    }
    pub fn secs(self) -> f64 {
        self.0 as f64 / FLICKS_PER_SEC as f64
    }
    pub fn flicks(self) -> i64 {
        self.0
    }
    pub fn max(self, o: Time) -> Time {
        if self >= o {
            self
        } else {
            o
        }
    }
    pub fn min(self, o: Time) -> Time {
        if self <= o {
            self
        } else {
            o
        }
    }
    pub fn clamp(self, lo: Time, hi: Time) -> Time {
        self.max(lo).min(hi)
    }
    pub fn abs(self) -> Time {
        Time(self.0.abs())
    }
    /// Scale by a float (used for speed ramps and animation maths only).
    pub fn scale(self, k: f64) -> Time {
        Time((self.0 as f64 * k).round() as i64)
    }
    /// Index of the audio sample that starts at or before this time.
    pub fn to_sample(self, rate: u32) -> i64 {
        // rate divides FLICKS_PER_SEC for all supported rates; fall back to rounding otherwise.
        let fps = FLICKS_PER_SEC / rate as i64;
        if FLICKS_PER_SEC % rate as i64 == 0 {
            self.0.div_euclid(fps)
        } else {
            (self.secs() * rate as f64).floor() as i64
        }
    }
    pub fn from_sample(n: i64, rate: u32) -> Time {
        Time(((n as i128 * FLICKS_PER_SEC as i128) / rate as i128) as i64)
    }
    /// `HH:MM:SS:FF` timecode at the given frame rate.
    pub fn timecode(self, fps: Rational) -> String {
        let neg = self.0 < 0;
        let f = fps.frame_floor(self.abs());
        let r = fps.rounded() as i64;
        let (h, m, s, ff) = (f / (r * 3600), (f / (r * 60)) % 60, (f / r) % 60, f % r);
        format!("{}{:02}:{:02}:{:02}:{:02}", if neg { "-" } else { "" }, h, m, s, ff)
    }
    /// `M:SS.mmm` human time.
    pub fn short(self) -> String {
        let ms = (self.secs() * 1000.0).round() as i64;
        let neg = ms < 0;
        let ms = ms.abs();
        format!("{}{}:{:02}.{:03}", if neg { "-" } else { "" }, ms / 60000, (ms / 1000) % 60, ms % 1000)
    }
}

impl Add for Time {
    type Output = Time;
    fn add(self, o: Time) -> Time {
        Time(self.0 + o.0)
    }
}
impl Sub for Time {
    type Output = Time;
    fn sub(self, o: Time) -> Time {
        Time(self.0 - o.0)
    }
}
impl AddAssign for Time {
    fn add_assign(&mut self, o: Time) {
        self.0 += o.0
    }
}
impl SubAssign for Time {
    fn sub_assign(&mut self, o: Time) {
        self.0 -= o.0
    }
}
impl Neg for Time {
    type Output = Time;
    fn neg(self) -> Time {
        Time(-self.0)
    }
}
impl fmt::Display for Time {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.short())
    }
}

/// A rational number, used for frame rates (30000/1001 etc).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

impl Rational {
    pub const fn new(num: i64, den: i64) -> Self {
        Rational { num, den }
    }
    pub fn fps(n: i64) -> Self {
        Rational { num: n, den: 1 }
    }
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
    pub fn rounded(self) -> f64 {
        self.as_f64().round().max(1.0)
    }
    /// Parse "30000/1001", "30", "29.97".
    pub fn parse(s: &str) -> Option<Rational> {
        let s = s.trim();
        if let Some((a, b)) = s.split_once('/') {
            let (a, b) = (a.trim().parse::<i64>().ok()?, b.trim().parse::<i64>().ok()?);
            if a <= 0 || b <= 0 {
                return None;
            }
            return Some(Rational::new(a, b).reduced());
        }
        let v: f64 = s.parse().ok()?;
        if v <= 0.0 {
            return None;
        }
        Some(Self::from_f64(v))
    }
    pub fn from_f64(v: f64) -> Rational {
        // Snap NTSC-style rates to their exact x000/1001 form.
        for base in [24.0, 30.0, 48.0, 60.0, 120.0] {
            let ntsc = base * 1000.0 / 1001.0;
            if (v - ntsc).abs() < 0.01 {
                return Rational::new(base as i64 * 1000, 1001);
            }
        }
        if (v - v.round()).abs() < 1e-3 {
            return Rational::fps(v.round() as i64);
        }
        Rational::new((v * 1000.0).round() as i64, 1000).reduced()
    }
    pub fn reduced(self) -> Rational {
        fn gcd(a: i64, b: i64) -> i64 {
            if b == 0 {
                a.abs()
            } else {
                gcd(b, a % b)
            }
        }
        let g = gcd(self.num, self.den).max(1);
        Rational::new(self.num / g, self.den / g)
    }
    /// Exact duration of one frame.
    pub fn frame_duration(self) -> Time {
        Time(((FLICKS_PER_SEC as i128 * self.den as i128) / self.num as i128) as i64)
    }
    /// Start time of frame `n` (exact, no accumulation error).
    pub fn frame_time(self, n: i64) -> Time {
        let v = n as i128 * FLICKS_PER_SEC as i128 * self.den as i128;
        Time(div_round(v, self.num as i128) as i64)
    }
    /// Frame containing time `t`.
    pub fn frame_floor(self, t: Time) -> i64 {
        let v = t.0 as i128 * self.num as i128;
        (v.div_euclid(FLICKS_PER_SEC as i128 * self.den as i128)) as i64
    }
    /// Nearest frame boundary to `t`.
    pub fn frame_round(self, t: Time) -> i64 {
        let v = t.0 as i128 * self.num as i128;
        div_round(v, FLICKS_PER_SEC as i128 * self.den as i128) as i64
    }
    /// Snap a time to the nearest frame boundary.
    pub fn snap(self, t: Time) -> Time {
        self.frame_time(self.frame_round(t))
    }
    pub fn ffmpeg(self) -> String {
        format!("{}/{}", self.num, self.den)
    }
}

fn div_round(a: i128, b: i128) -> i128 {
    let q = a.div_euclid(b);
    let r = a.rem_euclid(b);
    if r * 2 >= b {
        q + 1
    } else {
        q
    }
}

/// Half-open time range `[start, end)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Range {
    pub start: Time,
    pub end: Time,
}

impl Range {
    pub fn new(start: Time, end: Time) -> Range {
        Range { start, end }
    }
    pub fn secs(a: f64, b: f64) -> Range {
        Range::new(Time::from_secs(a), Time::from_secs(b))
    }
    pub fn duration(&self) -> Time {
        self.end - self.start
    }
    pub fn contains(&self, t: Time) -> bool {
        t >= self.start && t < self.end
    }
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
    pub fn intersect(&self, o: &Range) -> Option<Range> {
        let r = Range::new(self.start.max(o.start), self.end.min(o.end));
        (!r.is_empty()).then_some(r)
    }
}

/// Subtract a set of ranges from `keep`, returning what remains (sorted, merged).
pub fn subtract_ranges(keep: Range, cut: &[Range]) -> Vec<Range> {
    let mut cuts: Vec<Range> = cut.iter().filter_map(|c| c.intersect(&keep)).collect();
    cuts.sort_by_key(|r| r.start);
    let mut out = Vec::new();
    let mut cur = keep.start;
    for c in cuts {
        if c.start > cur {
            out.push(Range::new(cur, c.start));
        }
        cur = cur.max(c.end);
    }
    if cur < keep.end {
        out.push(Range::new(cur, keep.end));
    }
    out
}

/// Merge overlapping or touching ranges (gap <= `tolerance`).
pub fn merge_ranges(mut v: Vec<Range>, tolerance: Time) -> Vec<Range> {
    v.retain(|r| !r.is_empty());
    v.sort_by_key(|r| r.start);
    let mut out: Vec<Range> = Vec::with_capacity(v.len());
    for r in v {
        if let Some(last) = out.last_mut() {
            if r.start <= last.end + tolerance {
                last.end = last.end.max(r.end);
                continue;
            }
        }
        out.push(r);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_rates_are_exact() {
        for (n, d) in [(24, 1), (25, 1), (30, 1), (60, 1), (24000, 1001), (30000, 1001), (60000, 1001), (120, 1)] {
            let r = Rational::new(n, d);
            assert_eq!((FLICKS_PER_SEC as i128 * d as i128) % n as i128, 0, "{n}/{d}");
            // One hour of frames lands exactly on the hour boundary for integer rates.
            let frames = (3600 * n) / d;
            if (3600 * n) % d == 0 {
                assert_eq!(r.frame_time(frames), Time(3600 * FLICKS_PER_SEC));
            }
        }
        for rate in [8000u32, 16000, 22050, 44100, 48000, 96000] {
            assert_eq!(FLICKS_PER_SEC % rate as i64, 0);
            assert_eq!(Time::from_sample(rate as i64, rate), Time(FLICKS_PER_SEC));
        }
    }

    #[test]
    fn frame_roundtrip() {
        let r = Rational::new(30000, 1001);
        for n in [0i64, 1, 29, 30, 1799, 107892] {
            let t = r.frame_time(n);
            assert_eq!(r.frame_floor(t), n);
            assert_eq!(r.frame_round(t + Time(5)), n);
        }
        assert_eq!(Rational::parse("29.97").unwrap(), Rational::new(30000, 1001));
        assert_eq!(Rational::parse("60/1").unwrap(), Rational::fps(60));
    }

    #[test]
    fn range_ops() {
        let keep = Range::secs(0.0, 10.0);
        let out = subtract_ranges(keep, &[Range::secs(2.0, 3.0), Range::secs(2.5, 4.0), Range::secs(9.0, 12.0)]);
        assert_eq!(out, vec![Range::secs(0.0, 2.0), Range::secs(4.0, 9.0)]);
        let m = merge_ranges(vec![Range::secs(0.0, 1.0), Range::secs(1.05, 2.0), Range::secs(3.0, 4.0)], Time::from_secs(0.1));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn timecode() {
        let r = Rational::fps(30);
        assert_eq!(Time::from_secs(61.5).timecode(r), "00:01:01:15");
    }
}
