//! Local AI: speech recognition (whisper.cpp), language/vision models
//! (Ollama), footage analysis, and the director that turns a brief into an
//! edit plan.

pub mod analyze;
pub mod director;
pub mod ollama;
pub mod transcript;
pub mod whisper;
