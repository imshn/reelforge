//! Speech recognition with whisper.cpp, run locally.
//!
//! We drive the `whisper-cli` binary (Homebrew: `brew install whisper-cpp`)
//! with `--max-len 1 --split-on-word`, which makes every output segment a
//! single word with its own timestamps — exactly what word-by-word captions
//! and word-accurate cuts need.

use super::transcript::{Transcript, Word};
use crate::time::Time;
use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("REELFORGE_MODELS") {
        return PathBuf::from(p);
    }
    home().join(".reelforge").join("models")
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// Find the whisper.cpp CLI.
pub fn find_binary() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("REELFORGE_WHISPER") {
        return Some(PathBuf::from(p));
    }
    for name in ["whisper-cli", "whisper-cpp", "whisper.cpp"] {
        if Command::new(name).arg("--help").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok() {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// Pick the best ggml model available: large-v3-turbo > large > medium > small > base > tiny.
pub fn find_model() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("REELFORGE_WHISPER_MODEL") {
        return Some(PathBuf::from(p));
    }
    let mut dirs = vec![models_dir()];
    dirs.push(home().join("Library/Application Support/reelforge/models"));
    dirs.push(PathBuf::from("/opt/homebrew/share/whisper-cpp"));
    dirs.push(PathBuf::from("/usr/local/share/whisper-cpp"));
    let rank = |n: &str| ["large-v3-turbo", "large-v3", "large", "medium", "small", "base", "tiny"].iter().position(|k| n.contains(k)).unwrap_or(99);
    let mut found: Vec<PathBuf> = dirs
        .iter()
        .filter_map(|d| std::fs::read_dir(d).ok())
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "bin").unwrap_or(false) && p.file_name().map(|n| n.to_string_lossy().starts_with("ggml-")).unwrap_or(false))
        .collect();
    found.sort_by_key(|p| rank(&p.file_name().unwrap().to_string_lossy()));
    found.into_iter().next()
}

#[derive(Clone, Debug)]
pub struct WhisperOpts {
    pub binary: Option<PathBuf>,
    pub model: Option<PathBuf>,
    /// "auto" or an ISO code like "en", "hi".
    pub language: String,
    pub threads: usize,
    /// Translate to English instead of transcribing.
    pub translate: bool,
}

impl Default for WhisperOpts {
    fn default() -> Self {
        WhisperOpts {
            binary: None,
            model: None,
            language: "auto".into(),
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8),
            translate: false,
        }
    }
}

/// Transcribe a media file. Returns words in source time.
pub fn transcribe(media: &Path, opts: &WhisperOpts) -> Result<Transcript> {
    let bin = opts
        .binary
        .clone()
        .or_else(find_binary)
        .ok_or_else(|| anyhow!("whisper.cpp not found. Install it (macOS: brew install whisper-cpp) or set REELFORGE_WHISPER to the whisper-cli path."))?;
    let model = opts
        .model
        .clone()
        .or_else(find_model)
        .ok_or_else(|| anyhow!("No Whisper model found. Download one into {} (see README), or set REELFORGE_WHISPER_MODEL.", models_dir().display()))?;
    let tmp = std::env::temp_dir().join(format!(
        "reelforge-asr-{}-{}",
        std::process::id(),
        media.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
    ));
    let wav = tmp.with_extension("wav");
    crate::media::extract_speech_wav(media, &wav)?;
    let mut cmd = Command::new(&bin);
    cmd.arg("-m").arg(&model).arg("-f").arg(&wav);
    cmd.args(["-ml", "1", "-sow", "-oj", "-np", "-t", &opts.threads.to_string(), "-l", &opts.language]);
    if opts.translate {
        cmd.arg("-tr");
    }
    cmd.arg("-of").arg(&tmp);
    let out = cmd.stdout(Stdio::null()).output().with_context(|| format!("running {}", bin.display()))?;
    let _ = std::fs::remove_file(&wav);
    if !out.status.success() {
        bail!("whisper failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let json_path = tmp.with_extension("json");
    let raw = std::fs::read(&json_path).with_context(|| format!("reading {}", json_path.display()))?;
    let _ = std::fs::remove_file(&json_path);
    let mut t = parse_whisper_json(&raw)?;
    t.model = model.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    Ok(t)
}

/// Parse whisper.cpp `-oj` output produced with `-ml 1 -sow`.
pub fn parse_whisper_json(raw: &[u8]) -> Result<Transcript> {
    let v: serde_json::Value = serde_json::from_slice(raw)?;
    let lang = v["result"]["language"].as_str().unwrap_or("en").to_string();
    let mut words: Vec<Word> = vec![];
    for seg in v["transcription"].as_array().cloned().unwrap_or_default() {
        let text = seg["text"].as_str().unwrap_or_default().trim().to_string();
        if text.is_empty() || (text.starts_with('[') && text.ends_with(']')) || (text.starts_with('(') && text.ends_with(')')) {
            continue;
        }
        let a = seg["offsets"]["from"].as_i64().unwrap_or(0);
        let b = seg["offsets"]["to"].as_i64().unwrap_or(a);
        // whisper.cpp sometimes splits punctuation into its own segment: glue it back
        if text.chars().all(|c| c.is_ascii_punctuation()) {
            if let Some(last) = words.last_mut() {
                last.text.push_str(&text);
                last.end = last.end.max(Time::from_millis(b));
            }
            continue;
        }
        words.push(Word { text, start: Time::from_millis(a), end: Time::from_millis(b.max(a + 10)), prob: 1.0 });
    }
    // enforce monotonic, non-overlapping word times
    for i in 1..words.len() {
        if words[i].start < words[i - 1].end {
            let mid = Time((words[i].start.0 + words[i - 1].end.0) / 2).max(words[i - 1].start);
            words[i - 1].end = mid;
            words[i].start = mid;
        }
        if words[i].end <= words[i].start {
            words[i].end = words[i].start + Time::from_millis(10);
        }
    }
    Ok(Transcript { language: lang, model: String::new(), words })
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_word_segments() {
        let raw = br#"{"result":{"language":"en"},"transcription":[
            {"offsets":{"from":0,"to":320},"text":" Hello"},
            {"offsets":{"from":320,"to":330},"text":","},
            {"offsets":{"from":400,"to":800},"text":" world"},
            {"offsets":{"from":800,"to":1000},"text":" [BLANK_AUDIO]"},
            {"offsets":{"from":790,"to":1200},"text":" again."}]}"#;
        let t = super::parse_whisper_json(raw).unwrap();
        assert_eq!(t.words.len(), 3);
        assert_eq!(t.words[0].text, "Hello,");
        assert!(t.words[2].start >= t.words[1].end);
    }
}
