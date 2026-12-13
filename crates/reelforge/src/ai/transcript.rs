//! Word-level transcripts and what we derive from them (sentences, filler
//! words, subtitles).

use crate::time::{Range, Time};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: Time,
    pub end: Time,
    #[serde(default)]
    pub prob: f32,
}

impl Word {
    /// Lowercase, punctuation stripped.
    pub fn norm(&self) -> String {
        normalize(&self.text)
    }
    pub fn ends_sentence(&self) -> bool {
        let t = self.text.trim_end_matches(['"', '\'', ')', '”', '’']);
        t.ends_with('.') || t.ends_with('?') || t.ends_with('!')
    }
}

pub fn normalize(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric() || *c == '\'').flat_map(|c| c.to_lowercase()).collect()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Transcript {
    pub language: String,
    pub model: String,
    pub words: Vec<Word>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sentence {
    /// Index within this transcript.
    pub index: usize,
    pub start: Time,
    pub end: Time,
    pub text: String,
    /// Word index range [first, last).
    pub words: (usize, usize),
}

impl Sentence {
    pub fn duration(&self) -> Time {
        self.end - self.start
    }
}

/// Single-word hesitations that are always safe to cut.
pub const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "uhm", "erm", "er", "ah", "ahh", "hmm", "mm", "mhm", "eh"];
/// Multi-word fillers, only cut when asked (they can carry meaning).
pub const FILLER_PHRASES: &[&[&str]] = &[&["you", "know"], &["i", "mean"], &["sort", "of"], &["kind", "of"]];

impl Transcript {
    pub fn text(&self) -> String {
        self.words.iter().map(|w| w.text.trim()).collect::<Vec<_>>().join(" ")
    }

    /// Split into sentences on punctuation, long pauses or excessive length.
    pub fn sentences(&self) -> Vec<Sentence> {
        let mut out = vec![];
        let mut first = 0;
        for i in 0..self.words.len() {
            let w = &self.words[i];
            let gap = self.words.get(i + 1).map(|n| n.start - w.end).unwrap_or(Time::ZERO);
            let len = i + 1 - first;
            let end = i + 1 == self.words.len()
                || w.ends_sentence()
                || gap > Time::from_secs(0.9)
                || (len >= 28 && (w.text.ends_with(',') || gap > Time::from_secs(0.25)))
                || len >= 40;
            if end {
                let ws = &self.words[first..=i];
                out.push(Sentence {
                    index: out.len(),
                    start: ws[0].start,
                    end: ws[ws.len() - 1].end,
                    text: ws.iter().map(|w| w.text.trim()).collect::<Vec<_>>().join(" "),
                    words: (first, i + 1),
                });
                first = i + 1;
            }
        }
        out
    }

    pub fn words_in(&self, r: Range) -> impl Iterator<Item = &Word> {
        self.words.iter().filter(move |w| w.end > r.start && w.start < r.end)
    }

    pub fn text_in(&self, r: Range) -> String {
        self.words_in(r).map(|w| w.text.trim()).collect::<Vec<_>>().join(" ")
    }

    /// Time ranges of filler words (single-word always; phrases if `phrases`).
    pub fn filler_ranges(&self, phrases: bool) -> Vec<Range> {
        let norm: Vec<String> = self.words.iter().map(|w| w.norm()).collect();
        let mut out = vec![];
        let mut i = 0;
        while i < norm.len() {
            if FILLERS.contains(&norm[i].as_str()) {
                out.push(Range::new(self.words[i].start, self.words[i].end));
                i += 1;
                continue;
            }
            if phrases {
                if let Some(p) = FILLER_PHRASES.iter().find(|p| i + p.len() <= norm.len() && p.iter().enumerate().all(|(k, w)| norm[i + k] == *w)) {
                    out.push(Range::new(self.words[i].start, self.words[i + p.len() - 1].end));
                    i += p.len();
                    continue;
                }
            }
            i += 1;
        }
        out
    }

    /// Nearest word boundary to `t` (start of a word or end of one).
    pub fn snap_to_boundary(&self, t: Time, max: Time) -> Time {
        let mut best = (max, t);
        for w in &self.words {
            for b in [w.start, w.end] {
                let d = (b - t).abs();
                if d < best.0 {
                    best = (d, b);
                }
            }
        }
        best.1
    }
}

/// SubRip timestamps.
pub fn srt_time(t: Time) -> String {
    let ms = (t.secs().max(0.0) * 1000.0).round() as i64;
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn tr(words: &[(&str, f64, f64)]) -> Transcript {
        Transcript {
            language: "en".into(),
            model: "test".into(),
            words: words.iter().map(|(t, a, b)| Word { text: t.to_string(), start: Time::from_secs(*a), end: Time::from_secs(*b), prob: 1.0 }).collect(),
        }
    }

    #[test]
    fn sentences_and_fillers() {
        let t = tr(&[
            ("So", 0.0, 0.2),
            ("um", 0.3, 0.5),
            ("this", 0.6, 0.8),
            ("works.", 0.8, 1.1),
            ("You", 1.3, 1.4),
            ("know", 1.4, 1.6),
            ("what?", 1.6, 1.9),
            ("Next", 3.5, 3.8),
        ]);
        let s = t.sentences();
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].text, "So um this works.");
        assert_eq!(t.filler_ranges(false).len(), 1);
        assert_eq!(t.filler_ranges(true).len(), 2);
        assert_eq!(srt_time(Time::from_secs(3661.25)), "01:01:01,250");
    }
}
