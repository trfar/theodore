//! Message and content types for provider communication.
//! `Message.display_text`: `Some("")` marks a message as synthetic (sent to the API but hidden
//! from the UI). `user_text()` returns `None` for these, so system-injected messages
//! (cancel markers, compaction prompts) stay invisible without a separate type.
//! `Message.kind` answers a different question. Synthetic text is ours and
//! trusted, it is just not worth showing. An observation comes from outside,
//! belongs in model context, and must never be mistaken for the user talking.

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use jiff::Timestamp;
use storage::frame::FactsUpdate;
use storage::intern;
pub use storage::sessions::Effort;
use storage::sessions::{MIN_THINKING_BUDGET, StoredThinking, TitleSource};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use strum::{Display, IntoStaticStr, VariantNames};
use tracing::{debug, warn};

use crate::TokenUsage;
use crate::image::{Fix, IMAGE_EVICTION_STEP, MAX_IMAGES, fix_for_wire};
use crate::model::Model;

const BLOCK_TYPE_KEY: &str = "type";
/// Every `type` the derived impl parses. Taken from the enum so a new variant
/// is never missing, minus `Unknown`, which is never parsed and so stays last.
const KNOWN_BLOCK_TYPES: &[&str] = match ContentBlock::VARIANTS.split_last() {
    Some((_unknown, known)) => known,
    None => &[],
};
pub const UNTYPED_BLOCK: &str = "a content block must be an object with a string `type`";
pub const UNKNOWN_IMAGE_MEDIA_TYPE: &str = "unknown image media type";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageMediaType {
    Png,
    Jpeg,
    Gif,
    Webp,
}

impl ImageMediaType {
    pub const ALL: [Self; 4] = [Self::Png, Self::Jpeg, Self::Gif, Self::Webp];

    /// Single source of truth for media-type strings: serde, data URLs,
    /// wire formats, and the Lua bridge all go through here.
    pub const fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Webp => "image/webp",
        }
    }

    pub fn from_mime(mime: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.mime() == mime)
    }
}

impl Serialize for ImageMediaType {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.mime())
    }
}

impl<'de> Deserialize<'de> for ImageMediaType {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_mime(&s)
            .ok_or_else(|| serde::de::Error::custom(format!("{UNKNOWN_IMAGE_MEDIA_TYPE} '{s}'")))
    }
}

#[derive(Clone)]
pub struct ImageSource {
    pub media_type: ImageMediaType,
    pub data: Arc<str>,
    /// What [`adapt_images_for_model`] has to do with `data` before a provider
    /// will take it, decided at most once. It describes the payload, so it
    /// rides with it: every clone shares one verdict, and it dies with the
    /// pixels instead of outliving them in a side table.
    pub(crate) verdict: Arc<OnceLock<Fix>>,
    /// What the server of each model said about a request carrying this
    /// image. Like the verdict it is shared by every clone and never saved.
    /// It is kept per model because an answer tells us as much about the
    /// server as about the pixels, so other models still get an image one of
    /// them refused, and the next run that loads the session asks again.
    answers: Arc<Mutex<Vec<ServerAnswer>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Answer {
    Accepted,
    Refused,
}

/// Holds [`Model::spec`] in parts, so checking every image of every request
/// allocates nothing.
struct ServerAnswer {
    provider: Arc<str>,
    model: String,
    answer: Answer,
}

impl ServerAnswer {
    fn is_from(&self, model: &Model) -> bool {
        self.provider == model.provider && self.model == model.id
    }
}

/// The payload is the largest string a session holds, and a verdict can carry
/// a second one, so neither belongs in a log line.
impl fmt::Debug for ImageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageSource")
            .field("media_type", &self.media_type)
            .field("base64_len", &self.data.len())
            .finish()
    }
}

impl<'de> Deserialize<'de> for ImageSource {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Borrowed so a block read from its buffered `Value` copies the
        // payload once, into the final `Arc`. A reader that cannot lend
        // strings hands over an owned one instead.
        #[derive(Deserialize)]
        struct Wire<'a> {
            media_type: ImageMediaType,
            #[serde(borrow)]
            data: Cow<'a, str>,
        }
        let wire = Wire::deserialize(deserializer)?;
        // Base64 image payloads are the largest strings a session holds, and a
        // load decodes each one once per record that carries it.
        Ok(Self::new(wire.media_type, intern::shared_str(&wire.data)))
    }
}

impl Serialize for ImageSource {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("ImageSource", 3)?;
        state.serialize_field("type", "base64")?;
        state.serialize_field("media_type", &self.media_type)?;
        state.serialize_field("data", &self.data)?;
        state.end()
    }
}

/// The verdict is derived from the payload, so two sources with the same
/// pixels are the same source.
impl PartialEq for ImageSource {
    fn eq(&self, other: &Self) -> bool {
        self.media_type == other.media_type && self.data == other.data
    }
}

impl ImageSource {
    pub fn new(media_type: ImageMediaType, data: Arc<str>) -> Self {
        Self {
            media_type,
            data,
            verdict: Arc::default(),
            answers: Arc::default(),
        }
    }

    pub fn to_data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type.mime(), self.data)
    }

    fn answers(&self) -> MutexGuard<'_, Vec<ServerAnswer>> {
        self.answers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn answer_from(&self, model: &Model) -> Option<Answer> {
        self.answers()
            .iter()
            .find(|answer| answer.is_from(model))
            .map(|answer| answer.answer)
    }

    /// Only the first answer of `model` counts, so an image it once took is
    /// never blamed for a later refusal. False when it had answered already.
    fn record(&self, model: &Model, answer: Answer) -> bool {
        let mut answers = self.answers();
        if answers.iter().any(|known| known.is_from(model)) {
            return false;
        }
        answers.push(ServerAnswer {
            provider: Arc::clone(&model.provider),
            model: model.id.clone(),
            answer,
        });
        true
    }

    /// False when `model` had not refused it.
    fn forgive(&self, model: &Model) -> bool {
        let mut answers = self.answers();
        let before = answers.len();
        answers.retain(|known| !(known.is_from(model) && known.answer == Answer::Refused));
        answers.len() != before
    }
}

pub const IMAGE_OMITTED_NOTE: &str =
    "[image omitted: the current model does not support image input]";
/// A broken payload has to leave the request, or every turn after it fails.
pub const IMAGE_UNUSABLE_NOTE: &str = "[image omitted: the image could not be decoded]";
/// Past [`MAX_IMAGES`] the request itself is refused, so the oldest pixels
/// make way rather than taking the whole session down.
pub const IMAGE_EVICTED_NOTE: &str = "[image omitted: too many images in this conversation]";
/// See [`refuse_sent_images`].
const IMAGE_REFUSED_NOTE: &str = "[image omitted: the server refused a request carrying it]";
/// Stands in for the text of a message that carries only images, both in model
/// context and in the transcript. One const so the two can never drift apart.
pub const IMAGE_PLACEHOLDER: &str = "[image]";
/// See [`Message::empty_marker`].
pub const EMPTY_RESPONSE_MARKER: &str = "(empty)";
/// Some backends reject a tool result that carries
/// no output text, so an empty one goes on the wire as the marker instead.
pub fn non_empty_tool_result(content: &str) -> &str {
    if content.trim().is_empty() {
        EMPTY_RESPONSE_MARKER
    } else {
        content
    }
}
/// One image of a request, at `(message, block)`.
struct PlannedImage {
    message: usize,
    block: usize,
    source: ImageSource,
    /// The note sent in its place when the model must not see it at all.
    withheld: Option<&'static str>,
}

/// Every image in `messages`, newest first, because old screenshots are the
/// ones a long session can spare when the request runs out of room. Both
/// [`adapt_images_for_model`] and [`sent_images`] ask this one place, so we
/// only ever judge images that really went out. The images are owned
/// because a borrow of `messages` held across an await stops callers from
/// proving their futures are `Send`.
fn plan_images(model: &Model, messages: &[Message]) -> Vec<PlannedImage> {
    let images: Vec<(usize, usize, &ImageSource)> = messages
        .iter()
        .enumerate()
        .rev()
        .flat_map(|(m, message)| {
            message
                .content
                .iter()
                .enumerate()
                .rev()
                .filter_map(move |(b, block)| match block {
                    ContentBlock::Image { source } => Some((m, b, source)),
                    _ => None,
                })
        })
        .collect();
    let vision = model.supports_vision();
    let kept = images_kept(images.len());
    images
        .into_iter()
        .enumerate()
        .map(|(newest_first, (message, block, source))| PlannedImage {
            message,
            block,
            source: source.clone(),
            withheld: if !vision {
                Some(IMAGE_OMITTED_NOTE)
            } else if newest_first >= kept {
                Some(IMAGE_EVICTED_NOTE)
            } else if source.answer_from(model) == Some(Answer::Refused) {
                Some(IMAGE_REFUSED_NOTE)
            } else {
                None
            },
        })
        .collect()
}

/// The images a request to `model` really carried: not withheld, and not
/// swapped for a note because they would not decode.
fn sent_images(model: &Model, messages: &[Message]) -> impl Iterator<Item = PlannedImage> {
    plan_images(model, messages).into_iter().filter(|image| {
        image.withheld.is_none() && !matches!(image.source.verdict.get(), Some(Fix::Drop))
    })
}

/// Called after the server of `model` took a request, so a later refusal
/// never blames these images.
pub fn accept_sent_images(model: &Model, messages: &[Message]) {
    for image in sent_images(model, messages) {
        image.source.record(model, Answer::Accepted);
    }
}

/// Called when the server of `model` refused a request. We guess an image it
/// never took was the reason, so [`adapt_images_for_model`] leaves it out of
/// every later request to that model while history keeps the pixels. An
/// image it took before is never blamed.
///
/// The images since the last reply go first, because a fresh paste is the
/// usual reason, and blaming only it keeps the cached prefix. When none of
/// those is left, the older ones this model never took are next. They come
/// from a resumed session (answers are never saved) or from a switch away
/// from a model that could not see them. Returns how many were blamed.
pub fn refuse_sent_images(model: &Model, messages: &[Message]) -> usize {
    let last_reply = messages
        .iter()
        .rposition(|message| message.role == Role::Assistant);
    let blame = |older_too: bool| {
        sent_images(model, messages)
            .filter(|image| older_too || last_reply.is_none_or(|reply| image.message > reply))
            .filter(|image| image.source.record(model, Answer::Refused))
            .count()
    };
    match blame(false) {
        0 => blame(true),
        blamed => blamed,
    }
}

/// Takes back the blame `model` put on these images. A request without them
/// was refused too, so they were innocent, and the user should not lose them
/// over a wrong guess. Returns how many came back.
pub fn forgive_refused_images(model: &Model, messages: &[Message]) -> usize {
    messages
        .iter()
        .flat_map(|message| &message.content)
        .filter(|block| matches!(block, ContentBlock::Image { source } if source.forgive(model)))
        .count()
}

/// The last stop before the wire for every image in a request, whatever put
/// it there. For models without vision, image blocks become a text note
/// instead of a block the API would reject, and history keeps the pixels, so
/// switching back to a vision-capable model restores them. The same goes for
/// images the model's server refused (see [`refuse_sent_images`]). For the
/// rest, oversized payloads are rewritten to fit provider limits, because one
/// image a provider refuses would otherwise fail every later request in the
/// session too.
pub async fn adapt_images_for_model<'a>(
    model: &Model,
    messages: &'a [Message],
) -> Cow<'a, [Message]> {
    let note = |text: &str| ContentBlock::Text { text: text.into() };
    let mut edits: Vec<(usize, usize, ContentBlock)> = Vec::new();
    for image in plan_images(model, messages) {
        // Decoding is the slow part, so a withheld image skips it, and a long
        // session pays nothing for the old screenshots past the cap.
        let edit = match image.withheld {
            Some(withheld) => note(withheld),
            None => match fix_for_wire(&image.source).await {
                Fix::Keep => continue,
                Fix::Replace(source) => ContentBlock::Image { source },
                Fix::Drop => note(IMAGE_UNUSABLE_NOTE),
            },
        };
        edits.push((image.message, image.block, edit));
    }
    if edits.is_empty() {
        return Cow::Borrowed(messages);
    }
    // A settled image hands its cached verdict back, so once anything here
    // needed repairing `edits` is non-empty on every later turn too. The owned
    // slice a provider takes has to carry every message, so the untouched ones
    // are still cloned, but only a message an edit lands on is rebuilt, and it
    // is rebuilt out of the blocks it keeps rather than cloned whole and then
    // written over. History keeps the originals on purpose: see above.
    // The walk above ran newest-first, so reversing the edits lines them up
    // with a single forward pass.
    let mut edits = edits.into_iter().rev().peekable();
    let mut adapted = Vec::with_capacity(messages.len());
    for (m, message) in messages.iter().enumerate() {
        if edits.peek().is_none_or(|&(edited, ..)| edited != m) {
            adapted.push(message.clone());
            continue;
        }
        let mut content = Vec::with_capacity(message.content.len());
        for (b, block) in message.content.iter().enumerate() {
            match edits.next_if(|&(edited, at, _)| (edited, at) == (m, b)) {
                Some((.., replacement)) => content.push(replacement),
                None => content.push(block.clone()),
            }
        }
        adapted.push(message.with_content(content));
    }
    Cow::Owned(adapted)
}

/// How many of the newest `total` images a request keeps. Past the cap a
/// whole [`IMAGE_EVICTION_STEP`] of the oldest goes at once, and new images
/// fill the gap one by one. It depends on the count alone, never on which
/// images decode, so which ones are evicted only moves once per step. An
/// unreadable image therefore holds its slot until it ages out.
fn images_kept(total: usize) -> usize {
    let over = total.saturating_sub(MAX_IMAGES);
    total - over.div_ceil(IMAGE_EVICTION_STEP) * IMAGE_EVICTION_STEP
}

/// A new variant is not skew-safe: an older build drops the whole record, so
/// it needs a `LOG_FORMAT_VERSION` bump.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, IntoStaticStr)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum Role {
    #[default]
    User,
    Assistant,
}

impl Role {
    fn is_user(&self) -> bool {
        matches!(self, Self::User)
    }
}

/// Part of the frozen session surface (disk, exports, Lua), so it only grows:
///
/// - Fields and variants are only added, fields always with a default.
///   Neither needs a log format bump.
/// - An older build keeps a variant it does not know as [`Self::Unknown`],
///   but drops a field it does not know on its next rewrite. So data an older
///   build must not lose goes in a new variant, never in a new field. A field
///   is for something whose loss falls back to a default (a flag).
/// - A known block holding a value an older build cannot read (a new media
///   type, a new image source) is kept whole as [`Self::Unknown`] too, so
///   loading never fails on a block. Strict readers ask [`Self::strict_error`].
/// - A new variant may sit beside `ToolUse`/`ToolResult` but never replace
///   them. An older build treats it as inert, so a call answered only by a
///   new variant would be left unanswered there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, VariantNames, IntoStaticStr)]
#[serde(remote = "Self", tag = "type", rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        /// The provider's id for the reasoning item, replayed by the responses
        /// codec. Kept apart from `signature`, which every codec reads as its
        /// own.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_id: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
        /// Set when the provider could not decode the call's JSON arguments.
        /// Dispatch reads it before the call reaches history, and providers
        /// reject it as an unknown wire field, so it never leaves memory.
        #[serde(skip)]
        input_error: Option<String>,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        is_error: bool,
    },
    Image {
        source: ImageSource,
    },
    /// A block this build cannot read, most likely written by a newer one.
    /// Kept as raw JSON and written back unchanged, never sent to a provider.
    /// Must stay the last variant (see [`KNOWN_BLOCK_TYPES`]).
    #[serde(skip)]
    Unknown(Value),
}

fn block_type(raw: &Value) -> Option<&str> {
    raw.get(BLOCK_TYPE_KEY)?.as_str()
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Value::deserialize(deserializer)?;
        match block_type(&raw) {
            None => warn!("keeping a content block without a string type as unknown"),
            Some(known) if KNOWN_BLOCK_TYPES.contains(&known) => match Self::deserialize(&raw) {
                Ok(block) => return Ok(block),
                // Expected under version skew and nothing the user can fix,
                // and loads are frequent. A strict import reports it loudly.
                Err(error) => debug!(
                    block_type = known,
                    %error,
                    "keeping a content block this build cannot read as unknown"
                ),
            },
            Some(newer) => debug!(
                block_type = newer,
                "keeping a content block of a type this build does not know"
            ),
        }
        Ok(Self::Unknown(raw))
    }
}

impl Serialize for ContentBlock {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Unknown(raw) => raw.serialize(serializer),
            known => Self::serialize(known, serializer),
        }
    }
}

impl ContentBlock {
    pub fn is_thinking(&self) -> bool {
        matches!(self, Self::Thinking { .. } | Self::RedactedThinking { .. })
    }

    /// Why a strict reader (transcript import) must refuse this block, or
    /// `None` if it may keep it. An [`Self::Unknown`] of a type this build
    /// does not know is a newer build's block and passes. One without a
    /// string `type` gets [`UNTYPED_BLOCK`], and one of a known type gets the
    /// serde error that kept it from parsing.
    pub fn strict_error(&self) -> Option<String> {
        let Self::Unknown(raw) = self else {
            return None;
        };
        match block_type(raw) {
            None => Some(UNTYPED_BLOCK.to_owned()),
            Some(known) if KNOWN_BLOCK_TYPES.contains(&known) => {
                Self::deserialize(raw).err().map(|error| error.to_string())
            }
            Some(_) => None,
        }
    }
}

/// Who a message came from, which `role` cannot say. Providers only
/// accept user and assistant, so anything the host wants to report has to
/// travel as a user message, and without this there is no way to tell it
/// apart from the user actually typing. A prefix in the text would not do:
/// a log line can print one.
///
/// `Deserialize` reads a bare tag, or the nested `{"context_update": facts}`
/// that logs held before [`Message`] went flat. Nothing writes that anymore.
///
/// A new variant is not skew-safe: an older build drops the whole record, so
/// it needs a `LOG_FORMAT_VERSION` bump.
#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize, IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum MessageKind {
    /// Someone said this, the user or the model.
    #[default]
    Turn,
    /// The host noticed it and passed it to the model. It stays in session
    /// history for conversation order but is hidden from user-facing views.
    Observation,
    /// Something the system prompt said has changed (date, model, plan
    /// mode...). Editing the prompt would void the cache and every thinking
    /// block bound to it, so we append this instead. Views hide it, since it
    /// mostly repeats what the user just did (`/cd`, a model switch).
    ///
    /// It carries the facts it told, so what the model holds true can be read
    /// off the transcript, even after a resume or a rewind.
    ContextUpdate(Arc<FactsUpdate>),
}

impl MessageKind {
    fn is_turn(&self) -> bool {
        matches!(self, Self::Turn)
    }
}

impl ContentBlock {
    pub fn tool_use(id: impl Into<String>, name: impl Into<String>, input: Value) -> Self {
        Self::ToolUse {
            id: id.into(),
            name: name.into(),
            input,
            thought_signature: None,
            input_error: None,
        }
    }

    /// A call whose JSON arguments the provider could not decode. `error` is
    /// what the dispatcher reports in the tool result.
    pub fn invalid_tool_use(id: impl Into<String>, name: impl Into<String>, error: String) -> Self {
        Self::ToolUse {
            id: id.into(),
            name: name.into(),
            input: Value::Object(Default::default()),
            thought_signature: None,
            input_error: Some(error),
        }
    }

    pub fn tool_result(
        tool_use_id: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            content: content.into(),
            is_error,
        }
    }
}

/// How a background task ended, as the notice that settled its receipt tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskEnd {
    Finished,
    Failed,
    /// Stopped by the user or `task_stop`. Only the transcript line says so:
    /// the model reads `finished` or `failed`, and the output names the stop.
    Cancelled,
    Lost,
}

/// The receipt a background notice answers and how its task ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSettled {
    pub task: String,
    pub end: TaskEnd,
}

/// What a background notice answers. One enum rather than a field per kind,
/// so a notice can never close a receipt and leave it open at once.
///
/// Stored under its own key per variant (`settles` or `partial`), so a build
/// that predates [`Self::Part`] loads one as a plain notice instead of
/// closing the receipt early.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskAnswer {
    /// The work behind the receipt is done, and the receipt closes.
    Settles(TaskSettled),
    /// One piece of the work ended early, like one call of a moved batch.
    /// The receipt stays open for the rest.
    Part(TaskSettled),
}

/// Part of the frozen session surface (disk, exports, Lua), written flat:
/// `{"role", "content", "display_text"?, "kind"?, "facts"?, "receipts"?,
/// "settles"?, "partial"?, "markdown"?, "created_at"?}`, with `kind` as a bare tag and `facts` beside a
/// `context_update`. Older logs nest it as
/// `{"kind": {"context_update": facts}}`. Those still load, and are not
/// rewritten just for that.
///
/// `created_at` is the wall clock when the message was appended, in epoch
/// milliseconds. It is storage-only: providers build their wire body by hand and
/// never read it. Absent on messages written before the field existed, so it is
/// skipped when unset and a reader must treat a gap as unknown, not as idle.
///
/// It only grows, by the same rules as [`ContentBlock`].
#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
#[serde(try_from = "RawMessage")]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
    pub display_text: Option<String>,
    pub kind: MessageKind,
    /// Calls whose results here are background receipts: each moved, and a
    /// later notice [`settles`](Self::settles) it.
    pub receipts: Vec<String>,
    /// Set on a notice that answers a receipt.
    pub answers: Option<TaskAnswer>,
    /// The text is markdown, like a `task` reply. Shell output is not, and
    /// a markdown renderer would eat its `#`, `*` and `-`. Only a background
    /// notice sets it, since a turn already renders by its role.
    pub markdown: bool,
    /// Wall clock (epoch ms) when this message was appended to the transcript.
    /// `None` for messages from before this field existed, and for ones built in
    /// a test or replay that never reached the live append path.
    #[serde(default)]
    pub created_at: Option<u64>,
}

/// [`Message`] as stored, before `kind` and `facts` are paired up.
#[derive(Deserialize)]
struct RawMessage {
    role: Role,
    content: Vec<ContentBlock>,
    #[serde(default)]
    display_text: Option<String>,
    #[serde(default)]
    kind: Option<RawKind>,
    #[serde(default)]
    facts: Option<Arc<FactsUpdate>>,
    #[serde(default)]
    receipts: Vec<String>,
    #[serde(default, deserialize_with = "settles_or_none")]
    settles: Option<TaskSettled>,
    #[serde(default, deserialize_with = "settles_or_none")]
    partial: Option<TaskSettled>,
    #[serde(default)]
    markdown: bool,
    #[serde(default)]
    created_at: Option<u64>,
}

/// A newer build may write a [`TaskEnd`] this one does not know. Only the
/// mark is dropped then, never the message, and the task reads as cancelled.
fn settles_or_none<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<TaskSettled>, D::Error> {
    let Some(raw) = Option::<Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    Ok(TaskSettled::deserialize(raw)
        .inspect_err(|error| debug!(%error, "dropping a task mark this build cannot read"))
        .ok())
}

/// [`MessageKind`] reads every kind but the flat `context_update` tag, whose
/// facts sit beside it.
#[derive(Deserialize)]
#[serde(
    untagged,
    expecting = "a message kind: a tag, or a nested context_update"
)]
enum RawKind {
    Kind(MessageKind),
    ContextUpdateTag(ContextUpdateTag),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ContextUpdateTag {
    ContextUpdate,
}

impl TryFrom<RawMessage> for Message {
    type Error = &'static str;

    fn try_from(raw: RawMessage) -> Result<Self, Self::Error> {
        let kind = match (raw.kind, raw.facts) {
            (Some(RawKind::ContextUpdateTag(_)), Some(facts)) => MessageKind::ContextUpdate(facts),
            (Some(RawKind::ContextUpdateTag(_)), None) => {
                return Err("a context_update message must carry its facts");
            }
            (_, Some(_)) => return Err("only a context_update message carries facts"),
            (Some(RawKind::Kind(kind)), None) => kind,
            (None, None) => MessageKind::Turn,
        };
        Ok(Self {
            role: raw.role,
            content: raw.content,
            display_text: raw.display_text,
            kind,
            receipts: raw.receipts,
            answers: raw
                .settles
                .map(TaskAnswer::Settles)
                .or(raw.partial.map(TaskAnswer::Part)),
            markdown: raw.markdown,
            created_at: raw.created_at,
        })
    }
}

/// By hand rather than `into = "RawMessage"`, which clones the message first,
/// and every rewrite serializes the whole history.
impl Serialize for Message {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let facts = self.facts_update();
        let len = 2
            + usize::from(self.display_text.is_some())
            + usize::from(!self.kind.is_turn())
            + usize::from(facts.is_some())
            + usize::from(!self.receipts.is_empty())
            + usize::from(self.answers.is_some())
            + usize::from(self.markdown)
            + usize::from(self.created_at.is_some());
        let mut state = serializer.serialize_struct("Message", len)?;
        state.serialize_field("role", &self.role)?;
        state.serialize_field("content", &self.content)?;
        if let Some(display_text) = &self.display_text {
            state.serialize_field("display_text", display_text)?;
        }
        if !self.kind.is_turn() {
            state.serialize_field("kind", <&'static str>::from(&self.kind))?;
        }
        if let Some(facts) = facts {
            state.serialize_field("facts", facts)?;
        }
        if !self.receipts.is_empty() {
            state.serialize_field("receipts", &self.receipts)?;
        }
        match &self.answers {
            Some(TaskAnswer::Settles(settled)) => state.serialize_field("settles", settled)?,
            Some(TaskAnswer::Part(settled)) => state.serialize_field("partial", settled)?,
            None => {}
        }
        if self.markdown {
            state.serialize_field("markdown", &true)?;
        }
        if let Some(created_at) = self.created_at {
            state.serialize_field("created_at", &created_at)?;
        }
        state.end()
    }
}

impl Message {
    /// Stands in for an assistant turn with no text, thinking alone or empty,
    /// which providers reject as the trailing message. Never a real response:
    /// readers mining history for model text must skip it.
    pub fn empty_marker() -> Self {
        Self {
            role: Role::Assistant,
            content: vec![ContentBlock::Text {
                text: EMPTY_RESPONSE_MARKER.into(),
            }],
            ..Default::default()
        }
    }

    /// Something the host saw, reported to the model without pretending
    /// the user said it.
    pub fn observation(text: String) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text }],
            kind: MessageKind::Observation,
            ..Default::default()
        }
    }

    /// This message with {content} in place of its own, which is never
    /// cloned. Takes every field apart, so a new one cannot be left behind.
    pub fn with_content(&self, content: Vec<ContentBlock>) -> Self {
        let Self {
            role,
            content: _,
            display_text,
            kind,
            receipts,
            answers,
            markdown,
            created_at,
        } = self;
        Self {
            role: role.clone(),
            content,
            display_text: display_text.clone(),
            kind: kind.clone(),
            receipts: receipts.clone(),
            answers: answers.clone(),
            markdown: *markdown,
            created_at: *created_at,
        }
    }

    /// The receipt this notice closes.
    pub fn settles(&self) -> Option<&TaskSettled> {
        match &self.answers {
            Some(TaskAnswer::Settles(settled)) => Some(settled),
            _ => None,
        }
    }

    /// The receipt this notice answers, in full or in part.
    pub fn answered(&self) -> Option<&TaskSettled> {
        match self.answers.as_ref()? {
            TaskAnswer::Settles(settled) | TaskAnswer::Part(settled) => Some(settled),
        }
    }

    pub fn is_observation(&self) -> bool {
        self.kind == MessageKind::Observation
    }

    pub fn context_update(text: String, update: FactsUpdate) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text }],
            kind: MessageKind::ContextUpdate(Arc::new(update)),
            ..Default::default()
        }
    }

    pub fn is_context_update(&self) -> bool {
        self.facts_update().is_some()
    }

    /// Exactly what [`Self::context_update`] builds. Anything else tagged as
    /// one is not the host's, and a compaction would drop real content with it.
    pub fn is_host_context_update(&self) -> bool {
        self.is_context_update()
            && self.role == Role::User
            && self.display_text.is_none()
            && matches!(&self.content[..], [ContentBlock::Text { .. }])
    }

    pub fn facts_update(&self) -> Option<&FactsUpdate> {
        match &self.kind {
            MessageKind::ContextUpdate(update) => Some(update),
            _ => None,
        }
    }

    pub fn is_from_host(&self) -> bool {
        !self.kind.is_turn()
    }

    pub fn user(text: String) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text }],
            ..Default::default()
        }
    }

    pub fn user_display(ai_text: String, display: String) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text: ai_text }],
            display_text: Some(display),
            ..Default::default()
        }
    }

    pub fn user_with_images(text: String, images: Vec<ImageSource>) -> Self {
        let mut content: Vec<ContentBlock> = images
            .into_iter()
            .map(|source| ContentBlock::Image { source })
            .collect();
        if !text.is_empty() {
            content.push(ContentBlock::Text { text });
        }
        Self {
            role: Role::User,
            content,
            ..Default::default()
        }
    }

    pub fn synthetic(text: String) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text }],
            display_text: Some(String::new()),
            ..Default::default()
        }
    }

    pub fn user_text(&self) -> Option<&str> {
        match &self.display_text {
            Some(t) if t.is_empty() => None,
            Some(t) => Some(t),
            None => self.first_text_content(),
        }
    }

    pub fn first_text_content(&self) -> Option<&str> {
        self.content.iter().find_map(|b| match b {
            ContentBlock::Text { text } if !text.trim().is_empty() => Some(text.as_str()),
            _ => None,
        })
    }

    pub fn tool_uses(&self) -> impl Iterator<Item = (&str, &str, &Value)> {
        self.tool_uses_with_input_errors()
            .map(|(id, name, input, _)| (id, name, input))
    }

    /// Like [`Self::tool_uses`], plus the provider's error when it could not
    /// decode the call's JSON arguments.
    pub fn tool_uses_with_input_errors(
        &self,
    ) -> impl Iterator<Item = (&str, &str, &Value, Option<&str>)> {
        self.content.iter().filter_map(|b| match b {
            ContentBlock::ToolUse {
                id,
                name,
                input,
                input_error,
                ..
            } => Some((id.as_str(), name.as_str(), input, input_error.as_deref())),
            _ => None,
        })
    }

    pub fn has_tool_calls(&self) -> bool {
        self.content
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolUse { .. }))
    }
}

impl TitleSource for Message {
    fn first_user_text(&self) -> Option<&str> {
        if !self.role.is_user() || self.is_from_host() {
            return None;
        }
        self.user_text()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum ProviderEvent {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        text: String,
    },
    ToolUseStart {
        id: String,
        name: String,
    },
    PromptProgress {
        processed: u32,
        total: u32,
        cache: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Display, IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
}

impl StopReason {
    pub fn from_openai(s: &str) -> Self {
        match s {
            "stop" => Self::EndTurn,
            "tool_calls" => Self::ToolUse,
            "length" => Self::MaxTokens,
            _ => Self::EndTurn,
        }
    }
}

pub const THINKING_USAGE: &str =
    "Usage: /thinking [off|adaptive|minimal|low|medium|high|xhigh|max|<budget>]";

/// Effort levels are percentages, so they need a ceiling even when the model
/// never told us its output window. 32k matches common frontier thinking
/// caps. Explicit user budgets never go through this.
pub(crate) const FALLBACK_MAX_THINKING_BUDGET: u32 = 32_768;

/// First Claude version that speaks adaptive thinking. Opus got there a
/// generation early, at 4.7; the other families joined at 5.
const ADAPTIVE_SINCE: (u32, u32) = (5, 0);
const ADAPTIVE_SINCE_OPUS: (u32, u32) = (4, 7);
/// From 5 on every Claude model thinks when `thinking` is left out. Opus 5.5,
/// Fable and Mythos can't turn it off at all, and for the rest a low effort
/// is advised over `disabled`, which can make Opus 5 write its tool calls as
/// plain text.
const THINKS_BY_DEFAULT_SINCE: (u32, u32) = (5, 0);
const OPUS: &str = "opus";
const CLAUDE: &str = "claude";
const SNAPSHOT_DATE_LEN: usize = "20250514".len();

/// `claude-opus-4.7` -> `("opus", (4, 7))`, `claude-opus-5-1m` -> `("opus", (5, 0))`.
/// Every gateway dresses the id up its own way, so any char that is not
/// a letter or digit splits the id, and we read what follows the `claude` word.
/// Old ids put the version first (`claude-3-5-sonnet`), and a numeric family
/// tells us there is no modern version to read.
fn claude_version(model_id: &str) -> Option<(&str, (u32, u32))> {
    let mut tokens = model_id
        .split(|c: char| !c.is_ascii_alphanumeric())
        .skip_while(|token| *token != CLAUDE)
        .skip(1);
    let family = tokens.next().filter(|f| f.parse::<u32>().is_err())?;
    let major = tokens.next().and_then(version_number)?;
    let minor = tokens.next().and_then(version_number).unwrap_or(0);
    Some((family, (major, minor)))
}

/// Snapshot dates can sit right where the minor goes (`claude-opus-4-20250514`).
/// We once read that date as the minor, and Opus 4 looked newer than 4.7.
fn version_number(token: &str) -> Option<u32> {
    token
        .parse()
        .ok()
        .filter(|_| token.len() < SNAPSHOT_DATE_LEN)
}

/// Models from [`ADAPTIVE_SINCE`] on reject `type: "enabled"` with a 400. A
/// version check, not an allowlist, so future releases and new families work
/// automatically. Reads the id, not the provider, so a gateway serving Claude
/// is covered too.
fn requires_adaptive(model_id: &str) -> bool {
    claude_version(model_id).is_some_and(|(family, version)| {
        let since = if family == OPUS {
            ADAPTIVE_SINCE_OPUS
        } else {
            ADAPTIVE_SINCE
        };
        version >= since
    })
}

/// Read off the id like [`requires_adaptive`], so `off` is gone for these
/// models on every provider that serves them.
pub(crate) fn thinks_by_default(model_id: &str) -> bool {
    claude_version(model_id).is_some_and(|(_, version)| version >= THINKS_BY_DEFAULT_SINCE)
}

/// The releases that made thinking adaptive-only also reject any sampling
/// parameter (`top_p`, `temperature`) with a 400, even with thinking off.
pub(crate) fn rejects_sampling(model_id: &str) -> bool {
    requires_adaptive(model_id)
}

/// The model's own spelling of each thinking mode, parsed and validated by
/// project-config. Turning one into wire bytes is this crate's job, see
/// [`declared_fragment`].
pub use config::providers::ThinkingFields;

fn declared_effort(fields: &ThinkingFields, level: Effort) -> Option<Effort> {
    fields
        .levels
        .range(..=level)
        .next_back()
        .or_else(|| fields.levels.first_key_value())
        .map(|(&level, _)| level)
}

/// The setting the native fragment sends.
fn declared_thinking(
    fields: &ThinkingFields,
    thinking: ThinkingConfig,
    model: &Model,
) -> Option<ThinkingConfig> {
    let level = match thinking {
        ThinkingConfig::Off => return fields.off.as_ref().map(|_| thinking),
        ThinkingConfig::Adaptive => return fields.adaptive.as_ref().map(|_| thinking),
        ThinkingConfig::Effort(level) => level,
        ThinkingConfig::Budget(n) => {
            if fields.levels.is_empty() {
                return fields.adaptive.as_ref().map(|_| ThinkingConfig::Adaptive);
            }
            Effort::from_budget(
                n,
                model
                    .max_thinking_budget()
                    .unwrap_or(FALLBACK_MAX_THINKING_BUDGET),
            )
        }
    };
    declared_effort(fields, level)
        .map(ThinkingConfig::Effort)
        .or_else(|| fields.adaptive.as_ref().map(|_| ThinkingConfig::Adaptive))
}

fn declared_fragment<'a>(
    fields: &'a ThinkingFields,
    thinking: ThinkingConfig,
    model: &Model,
) -> Option<&'a Map<String, Value>> {
    let resolved = declared_thinking(fields, thinking, model)?;
    match resolved {
        ThinkingConfig::Off => fields.off.as_ref(),
        ThinkingConfig::Adaptive | ThinkingConfig::Budget(_) => fields.adaptive.as_ref(),
        ThinkingConfig::Effort(level) => fields.levels.get(&level),
    }
}

pub(crate) fn merge_body(body: &mut Map<String, Value>, fragment: &Map<String, Value>) {
    for (key, value) in fragment {
        match (body.get_mut(key), value.as_object()) {
            (Some(Value::Object(target)), Some(source)) => merge_body(target, source),
            _ => {
                body.insert(key.clone(), value.clone());
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ThinkingConfig {
    #[default]
    Off,
    Adaptive,
    Effort(Effort),
    Budget(u32),
}

/// Resolved thinking value for token-budget APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Budgeted {
    Off,
    Adaptive,
    Tokens(u32),
}

impl ThinkingConfig {
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Thinking tokens this config asks for on `model` before any request-level
    /// trim, or `None` when the provider decides (`Off`, `Adaptive`, or an
    /// unknown output window). This is the number a caller sizing `max_tokens`
    /// has to leave room for.
    pub fn reserved_thinking(self, model: &Model) -> Option<u32> {
        match self.budget(model.max_thinking_budget()) {
            Budgeted::Tokens(n) => Some(n),
            Budgeted::Off | Budgeted::Adaptive => None,
        }
    }

    /// What [`Self::reserved_thinking`] comes out as once the `max_tokens` on
    /// the wire has had its say.
    pub fn request_thinking(self, model: &Model) -> Option<u32> {
        let asked = self.reserved_thinking(model)?;
        Some(model.thinking_ceiling().map_or(asked, |c| asked.min(c)))
    }

    /// The token budget to send, clamped to `[MIN_THINKING_BUDGET, max]` here
    /// and nowhere else. An unknown `max` never caps: the user's number goes
    /// through as asked, and effort levels scale the fallback ceiling.
    fn budget(self, max: Option<u32>) -> Budgeted {
        match self {
            Self::Off => Budgeted::Off,
            Self::Adaptive => Budgeted::Adaptive,
            Self::Effort(e) => {
                Budgeted::Tokens(e.budget(max.unwrap_or(FALLBACK_MAX_THINKING_BUDGET)))
            }
            Self::Budget(n) => Budgeted::Tokens(match max {
                Some(max) => n.clamp(MIN_THINKING_BUDGET, max.max(MIN_THINKING_BUDGET)),
                None => n.max(MIN_THINKING_BUDGET),
            }),
        }
    }

    /// What the model says about itself wins.
    pub fn apply_thinking(self, body: &mut Value, model: &Model) {
        if let Some(fields) = model.thinking_fields.as_deref() {
            self.apply_fields(body, model, fields);
        }
    }

    /// Merges the fragment `fields` spell for this mode, and says whether they
    /// spell it at all.
    pub(crate) fn apply_fields(
        self,
        body: &mut Value,
        model: &Model,
        fields: &ThinkingFields,
    ) -> bool {
        let Some(fragment) = declared_fragment(fields, self, model) else {
            return false;
        };
        let Some(object) = body.as_object_mut() else {
            return false;
        };
        merge_body(object, fragment);
        true
    }

    pub fn parse(input: &str, current: Self) -> Result<Self, &'static str> {
        if input.is_empty() {
            return Ok(if current.is_enabled() {
                Self::Off
            } else {
                Self::Adaptive
            });
        }
        StoredThinking::parse_setting(input)
            .map(Into::into)
            .map_err(|_| THINKING_USAGE)
    }

    /// Caps this config at `parent`. A subagent's thinking request is written
    /// by the model, not the user, so it may go down but never above what the
    /// parent session runs with. A parent of `Adaptive` set no ceiling at all,
    /// so the child gets whatever it asked for; but against a parent that did
    /// name a level or a count, a child's `Adaptive` is "let the model decide"
    /// with no upper bound, which sits above any concrete ceiling, so the
    /// parent's config wins. Concrete sides compare as token budgets, the only
    /// unit an effort level and an explicit count share; the winner keeps its
    /// original form either way.
    pub fn clamp_to(self, parent: Self) -> Self {
        match (parent.budget(None), self.budget(None)) {
            (Budgeted::Off, _) | (_, Budgeted::Off) => Self::Off,
            (Budgeted::Adaptive, _) => self,
            (_, Budgeted::Adaptive) => parent,
            (Budgeted::Tokens(ceiling), Budgeted::Tokens(asked)) => {
                if asked <= ceiling {
                    self
                } else {
                    parent
                }
            }
        }
    }

    /// Enforces thinking support without rewriting enabled intent. Effort
    /// stays a delegation ceiling even when the wire snaps it to a native
    /// level or sends a toggle. [`Self::shown`] resolves the displayed choice.
    pub fn clamped(self, model: &Model) -> Self {
        if !model.supports_thinking() {
            return Self::Off;
        }
        if model.requires_thinking() && !self.is_enabled() {
            return Self::Effort(Effort::Minimal);
        }
        self
    }

    /// The picker and badge follow the wire while stored intent keeps its
    /// delegation ceiling, so a level the model does not take shows as the
    /// one it goes out as. Declared fields keep `Adaptive` separate because
    /// their level fragments can differ from the provider fallback.
    pub fn shown(self, model: &Model) -> Self {
        let config = if self.is_enabled() {
            self
        } else {
            self.clamped(model)
        };
        let fields = model.thinking_fields.as_deref();
        if let Some(fields) = fields
            && let Some(shown) = declared_thinking(fields, config, model)
        {
            return shown;
        }
        if config == Self::Adaptive && fields.is_some_and(|fields| !fields.levels.is_empty()) {
            return config;
        }
        model.thinking_sent(config)
    }

    pub fn level(self) -> Option<Effort> {
        match self {
            Self::Effort(level) => Some(level),
            Self::Off | Self::Adaptive | Self::Budget(_) => None,
        }
    }

    /// The status bar tag, spelled the way the /thinking picker spells it:
    /// a capital first letter, and `xhigh` the one level that keeps its
    /// mid-word capital instead.
    pub fn status_label(self) -> Option<Cow<'static, str>> {
        match self {
            Self::Off => None,
            Self::Adaptive => Some(Cow::Borrowed("Adaptive")),
            Self::Effort(e) => Some(Cow::Borrowed(e.display_str())),
            Self::Budget(n) => Some(Cow::Owned(format!("{n} tokens"))),
        }
    }
}

impl std::fmt::Display for ThinkingConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", StoredThinking::from(*self))
    }
}

impl From<StoredThinking> for ThinkingConfig {
    fn from(s: StoredThinking) -> Self {
        match s {
            StoredThinking::Off => Self::Off,
            StoredThinking::Adaptive => Self::Adaptive,
            StoredThinking::Effort { level } => Self::Effort(level),
            StoredThinking::Budget { tokens } => Self::Budget(tokens),
        }
    }
}

/// One place decides what silence means, so a session that never set a level, a
/// config without `always_thinking` and a frontend with no toggle all read it
/// the same way: adaptive, the model picking the depth. A model that cannot
/// think reads the same silence as off through [`ThinkingConfig::clamped`].
impl From<Option<StoredThinking>> for ThinkingConfig {
    fn from(s: Option<StoredThinking>) -> Self {
        s.map_or(Self::Adaptive, Self::from)
    }
}

impl From<ThinkingConfig> for StoredThinking {
    fn from(c: ThinkingConfig) -> Self {
        match c {
            ThinkingConfig::Off => Self::Off,
            ThinkingConfig::Adaptive => Self::Adaptive,
            ThinkingConfig::Effort(e) => Self::Effort { level: e },
            ThinkingConfig::Budget(n) => Self::Budget { tokens: n },
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestOptions {
    pub thinking: ThinkingConfig,
    /// Raw user preference, reconciled by [`RequestOptions::clamped`] before use.
    pub fast: bool,
}

impl RequestOptions {
    /// Reconciles options with the model's capabilities. Called once before
    /// every request so UI state, restored sessions, and subagent flags all go
    /// through the same gate.
    pub fn clamped(self, model: &Model) -> Self {
        Self {
            thinking: self.thinking.clamped(model),
            fast: self.fast,
        }
    }
}

/// A change the API made to the request before the model read it, such as a
/// thinking block dropped because the prefix it was bound to changed. Kinds
/// and reasons stay strings, because the API keeps adding new ones.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct InputTransformation {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Default)]
pub struct StreamResponse {
    pub message: Message,
    pub usage: TokenUsage,
    pub stop_reason: Option<StopReason>,
    pub input_transformations: Vec<InputTransformation>,
}

/// Provider-reported usage quota, independent of local token accounting.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderUsage {
    /// Subscription/plan level when the provider reports one (e.g. "lite").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    pub limits: Vec<UsageLimit>,
    /// Per-model breakdown of the current UTC day, when the provider exposes
    /// one. The window is part of the contract: the modal labels these rows as
    /// today's, so a provider reporting a month or a lifetime needs its own
    /// field rather than this one. Sorted by the provider (typically spend
    /// desc).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_model_today: Vec<ModelUsageRow>,
}

/// One row of a provider-reported per-model usage table. Money is kept as
/// integer micro-dollars to keep `ProviderUsage` in `Eq` territory for tests;
/// callers format at the UI layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelUsageRow {
    pub model: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    /// Spend in micro-dollars (1_000_000 = $1.00).
    pub spend_microdollars: u64,
}

/// A single quota window (e.g. a 5-hour or weekly token quota).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageLimit {
    /// Human-readable label for the window, provided by the provider.
    pub label: String,
    /// Usage percentage within the window, 0-100.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub percentage: Option<u32>,
    /// When the window resets, as epoch milliseconds. Also read from an RFC
    /// 3339 timestamp, see [`deserialize_reset_at`].
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_reset_at"
    )]
    pub reset_at: Option<u64>,
    /// Extra provider-supplied context, e.g. "$2.33 spent" for usage credits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Epoch milliseconds of an RFC 3339 timestamp, clamped at the epoch. `None`
/// for a string that is no timestamp.
pub(crate) fn rfc3339_millis(at: &str) -> Option<u64> {
    at.parse::<Timestamp>()
        .ok()
        .map(|at| at.as_millisecond().max(0) as u64)
}

/// A usage hook may hand back the timestamp it read off the wire as is, so a
/// plugin needs no date parser that could drift from this one. A string that
/// is no timestamp reads as no reset, the way project's own providers read one,
/// rather than failing the whole report over one field.
pub(crate) fn deserialize_reset_at<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ResetAt {
        Millis(u64),
        Timestamp(String),
    }
    Ok(match Option::<ResetAt>::deserialize(deserializer)? {
        Some(ResetAt::Millis(millis)) => Some(millis),
        Some(ResetAt::Timestamp(at)) => rfc3339_millis(&at),
        None => None,
    })
}
