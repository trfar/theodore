mod child_env;
pub(crate) mod error;
pub mod headers;
pub mod http;
pub(crate) mod image;
pub mod model;
pub mod model_registry;
pub mod models_cache;
pub mod provider;
pub(crate) mod providers;
pub mod retry;
pub mod spec;
#[cfg(webpki_store)]
mod tls;
pub mod tokens;
pub(crate) mod types;

pub use child_env::{shell_command, strip_provider_keys};
pub use error::{AgentError, Overflow};
pub use model::{
    Model, ModelEntry, ModelError, ModelFamily, ModelInfo, ModelTier, ThinkingOption,
    ThinkingSupport, TokenUsage, format_tokens,
};
pub use providers::custom;
pub use providers::{KeyPool, ResolvedAuth};
pub use providers::{Timeouts, user_agent};
pub use providers::{client_builder, with_system_trust};
pub use tokens::{ContextGauge, estimate_message_tokens, estimate_prompt_tokens};
pub use types::{
    ContentBlock, EMPTY_RESPONSE_MARKER, Effort,
    IMAGE_EVICTED_NOTE, IMAGE_OMITTED_NOTE,
    IMAGE_PLACEHOLDER, IMAGE_UNUSABLE_NOTE, ImageMediaType, ImageSource, InputTransformation,
    Message, MessageKind, ModelUsageRow, ProviderEvent, ProviderUsage, RequestOptions, Role,
    StopReason, StreamResponse, THINKING_USAGE, TaskAnswer, TaskEnd, TaskSettled, ThinkingConfig,
    UNKNOWN_IMAGE_MEDIA_TYPE, UNTYPED_BLOCK, UsageLimit, accept_sent_images,
    adapt_images_for_model, forgive_refused_images,
    non_empty_tool_result, refuse_sent_images,
};
