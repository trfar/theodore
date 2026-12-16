//! What project knows about a provider without asking the network.
//!
//! Everything is a `providers.toml` entry speaking the openai protocol, so
//! there is exactly one spec — the base one a declaration borrows its
//! fallbacks and family from — and the slug lookup lives in
//! [`crate::providers::custom::base_spec`].

use crate::model::ModelFamily;

/// Everything project knows about one provider without asking the network.
#[derive(Debug)]
pub struct ProviderSpec {
    pub slug: &'static str,
    pub display_name: &'static str,

    pub family: ModelFamily,
    pub supports_thinking: bool,
    pub accepts_arbitrary_models: bool,
    pub fallback_max_output: Option<u32>,
    pub fallback_context_window: u32,
}