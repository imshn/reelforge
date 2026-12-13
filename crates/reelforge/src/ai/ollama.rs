//! Client for a local Ollama server (http://127.0.0.1:11434).
//!
//! Uses structured outputs: we send a JSON Schema in `format`, so the model is
//! constrained to emit JSON matching the edit-plan contract.

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use serde_json::{json, Value};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Ollama {
    pub base: String,
    /// Text model used for editing decisions (empty = pick automatically).
    pub model: String,
    /// Vision model used to describe b-roll (empty = pick automatically).
    pub vision_model: String,
    pub timeout: Duration,
    pub temperature: f32,
}

impl Default for Ollama {
    fn default() -> Self {
        let base = std::env::var("OLLAMA_HOST")
            .map(|h| if h.starts_with("http") { h } else { format!("http://{h}") })
            .unwrap_or_else(|_| "http://127.0.0.1:11434".into());
        Ollama {
            base: base.trim_end_matches('/').to_string(),
            model: std::env::var("REELFORGE_LLM").unwrap_or_default(),
            vision_model: std::env::var("REELFORGE_VLM").unwrap_or_default(),
            timeout: Duration::from_secs(600),
            temperature: 0.3,
        }
    }
}

/// Preferred local text models, best first.
pub const TEXT_MODELS: &[&str] = &["qwen3", "qwen2.5", "llama3.3", "gemma3", "llama3.1", "mistral-small", "phi4", "llama3.2", "mistral"];
/// Preferred local vision models.
pub const VISION_MODELS: &[&str] = &["qwen2.5vl", "gemma3", "llama3.2-vision", "minicpm-v", "llava", "moondream"];

impl Ollama {
    fn agent(&self) -> ureq::Agent {
        ureq::Agent::config_builder().timeout_global(Some(self.timeout)).http_status_as_error(false).build().into()
    }

    /// Installed model names (empty if Ollama isn't running).
    pub fn list_models(&self) -> Result<Vec<String>> {
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(3))).http_status_as_error(false).build().into();
        let mut r = agent.get(&format!("{}/api/tags", self.base)).call().context("Ollama is not reachable — start it with `ollama serve`")?;
        let v: Value = r.body_mut().read_json()?;
        Ok(v["models"].as_array().cloned().unwrap_or_default().iter().filter_map(|m| m["name"].as_str().map(String::from)).collect())
    }

    pub fn is_up(&self) -> bool {
        self.list_models().is_ok()
    }

    fn pick(installed: &[String], prefs: &[&str]) -> Option<String> {
        for p in prefs {
            if let Some(m) = installed.iter().find(|m| m.starts_with(p)) {
                return Some(m.clone());
            }
        }
        None
    }

    /// Resolve the text model: configured one, else the best installed.
    pub fn text_model(&self) -> Result<String> {
        if !self.model.is_empty() {
            return Ok(self.model.clone());
        }
        let installed = self.list_models()?;
        Self::pick(&installed, TEXT_MODELS)
            .or_else(|| installed.iter().find(|m| !m.contains("embed")).cloned())
            .ok_or_else(|| anyhow!("No Ollama model installed. Run: ollama pull qwen2.5:7b"))
    }

    pub fn vision(&self) -> Result<Option<String>> {
        if !self.vision_model.is_empty() {
            return Ok(Some(self.vision_model.clone()));
        }
        Ok(Self::pick(&self.list_models()?, VISION_MODELS))
    }

    /// One chat turn with JSON-schema constrained output. Images are raw bytes (PNG/JPEG).
    pub fn chat_json(&self, model: &str, system: &str, user: &str, schema: &Value, images: &[Vec<u8>]) -> Result<Value> {
        let mut msg = json!({"role": "user", "content": user});
        if !images.is_empty() {
            let b64: Vec<String> = images.iter().map(|i| base64::engine::general_purpose::STANDARD.encode(i)).collect();
            msg["images"] = json!(b64);
        }
        let body = json!({
            "model": model,
            "stream": false,
            "format": schema,
            "think": false,
            "options": {"temperature": self.temperature, "num_ctx": 16384},
            "messages": [{"role": "system", "content": system}, msg],
        });
        let mut resp = self.agent().post(&format!("{}/api/chat", self.base)).send_json(&body).context("calling Ollama")?;
        let status = resp.status();
        let text = resp.body_mut().with_config().limit(64 * 1024 * 1024).read_to_string()?;
        if !status.is_success() {
            // older servers don't know "think"; retry without it
            if text.contains("think") {
                let mut b = body.clone();
                b.as_object_mut().unwrap().remove("think");
                let mut resp = self.agent().post(&format!("{}/api/chat", self.base)).send_json(&b)?;
                let text = resp.body_mut().with_config().limit(64 * 1024 * 1024).read_to_string()?;
                return parse_chat(&text);
            }
            bail!("Ollama error {status}: {text}");
        }
        parse_chat(&text)
    }

    /// Plain-text completion (used for short descriptions).
    pub fn chat_text(&self, model: &str, system: &str, user: &str, images: &[Vec<u8>]) -> Result<String> {
        let mut msg = json!({"role": "user", "content": user});
        if !images.is_empty() {
            msg["images"] = json!(images.iter().map(|i| base64::engine::general_purpose::STANDARD.encode(i)).collect::<Vec<_>>());
        }
        let body = json!({"model": model, "stream": false, "options": {"temperature": 0.2}, "messages": [{"role": "system", "content": system}, msg]});
        let mut resp = self.agent().post(&format!("{}/api/chat", self.base)).send_json(&body)?;
        let v: Value = serde_json::from_str(&resp.body_mut().with_config().limit(64 * 1024 * 1024).read_to_string()?)?;
        Ok(v["message"]["content"].as_str().unwrap_or_default().trim().to_string())
    }
}

fn parse_chat(text: &str) -> Result<Value> {
    let v: Value = serde_json::from_str(text).context("Ollama returned non-JSON")?;
    let content = v["message"]["content"].as_str().ok_or_else(|| anyhow!("no message content from Ollama"))?;
    extract_json(content)
}

/// Models sometimes wrap JSON in prose or ``` fences; pull out the object.
pub fn extract_json(s: &str) -> Result<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Ok(v);
    }
    let start = s.find('{').ok_or_else(|| anyhow!("no JSON object in model output"))?;
    let end = s.rfind('}').ok_or_else(|| anyhow!("no JSON object in model output"))?;
    serde_json::from_str(&s[start..=end]).context("model output was not valid JSON")
}

/// Encode an RGBA frame as PNG bytes for vision models (stored, uncompressed
/// deflate blocks + CRC — no image crate needed).
pub fn rgba_to_png(img: &crate::dsp::image::Rgba8) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
    fn adler(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &d in data {
            a = (a + d as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    let mut raw = Vec::with_capacity((img.w * img.h * 3 + img.h) as usize);
    for y in 0..img.h as usize {
        raw.push(0);
        for x in 0..img.w as usize {
            let i = (y * img.w as usize + x) * 4;
            raw.extend_from_slice(&img.data[i..i + 3]);
        }
    }
    let mut z = vec![0x78, 0x01];
    for (k, chunk) in raw.chunks(65535).enumerate() {
        let last = (k + 1) * 65535 >= raw.len();
        z.push(if last { 1 } else { 0 });
        z.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
        z.extend_from_slice(chunk);
    }
    z.extend_from_slice(&adler(&raw).to_be_bytes());
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut chunk = |ty: &[u8], data: &[u8]| {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = ty.to_vec();
        c.extend_from_slice(data);
        png.extend_from_slice(&c);
        png.extend_from_slice(&crc32(&c).to_be_bytes());
    };
    let mut ihdr = vec![];
    ihdr.extend_from_slice(&img.w.to_be_bytes());
    ihdr.extend_from_slice(&img.h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    png
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};

    /// Minimal one-shot HTTP server standing in for Ollama.
    fn mock(reply: &'static str) -> (String, std::thread::JoinHandle<String>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", l.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut len = 0;
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if line.to_ascii_lowercase().starts_with("content-length:") {
                    len = line[15..].trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; len];
            r.read_exact(&mut body).unwrap();
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", reply.len(), reply).unwrap();
            String::from_utf8(body).unwrap()
        });
        (addr, h)
    }

    #[test]
    fn structured_chat_roundtrip() {
        let (base, h) = mock(r#"{"message":{"role":"assistant","content":"{\"title\":\"ok\"}"},"done":true}"#);
        let o = Ollama { base, model: "m".into(), ..Default::default() };
        let v = o.chat_json("m", "sys", "hi", &json!({"type":"object"}), &[]).unwrap();
        assert_eq!(v["title"], "ok");
        let sent: Value = serde_json::from_str(&h.join().unwrap()).unwrap();
        assert_eq!(sent["format"]["type"], "object");
        assert_eq!(sent["stream"], false);
    }

    #[test]
    fn extracts_fenced_json() {
        let v = extract_json("Sure!\n```json\n{\"a\": 1}\n```").unwrap();
        assert_eq!(v["a"], 1);
    }

    #[test]
    fn png_has_valid_signature() {
        let img = crate::dsp::image::Rgba8::new(3, 2);
        let png = rgba_to_png(&img);
        assert_eq!(&png[1..4], b"PNG");
        assert_eq!(&png[12..16], b"IHDR");
    }
}
