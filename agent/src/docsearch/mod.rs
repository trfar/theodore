//! Cross-file content search index for local models.
//! 
//! Builds an inverted index over code and documentation, enabling fast symbol
//! lookup and context injection. Designed for local models (200-400k context)
//! where every tool call costs 5-30 seconds of latency.

pub mod index;
pub mod build;
pub mod search;
pub mod store;
pub mod config;
pub mod recall;

#[cfg(test)]
mod tests;

pub use index::{Index, Section, Term, Posting, FileMeta, Hit};
pub use build::build_index;
pub use search::search;
pub use config::{Config, Tier, detect_tier};
pub use recall::{auto_recall, format_recall, RecallResult};