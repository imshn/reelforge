//! # ReelForge engine
//!
//! A local-AI video editing engine: an AI director writes an [`plan::EditPlan`]
//! from your footage and brief, the engine compiles it into a timeline
//! ([`project::Project`]), and the renderer exports it with broadcast-correct
//! colour and loudness. Everything runs on your machine.

pub mod ai;
pub mod captions;
pub mod dsp;
pub mod edit;
pub mod media;
pub mod plan;
pub mod project;
pub mod render;
pub mod time;

pub use plan::EditPlan;
pub use project::Project;
pub use time::{Rational, Time};
