//! A session in the order a reader first saw it. That order differs from
//! history in one place: the line of an accepted observation.

use providers::{Message, Role};

use crate::live_session::notice_body;

/// One step of a session, in the order frontends show it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DisplayItem<'a> {
    Message(&'a Message),
    /// The line of the observation at `index` in history, such as a
    /// background result.
    ObservationLine {
        index: usize,
        text: &'a str,
    },
}

/// The line a reader sees for an accepted observation. The model reads only
/// the body, so an observation without a line stays hidden.
pub fn observation_line(message: &Message) -> Option<&str> {
    message
        .display_text
        .as_deref()
        .filter(|text| message.is_observation() && !text.is_empty())
}

/// What an observation's line unfolds to. A background result opens with a
/// head that names the task for the model, but the line already names it
/// for the user, so only the output is left to show.
pub fn observation_detail(message: &Message) -> Option<&str> {
    let text = message.first_text_content()?;
    let detail = if message.answers.is_some() {
        notice_body(text)
    } else {
        text
    };
    (!detail.is_empty()).then_some(detail)
}

/// History keeps an observation ahead of the prompts it landed with, but
/// frontends drew those prompts first, so its line waits for them. A reply
/// or a cancelled run's hidden marker closes those prompts. A run that fails
/// before any reply leaves neither, so its line moves past the next prompt.
pub fn display_order(messages: &[Message]) -> Vec<DisplayItem<'_>> {
    let mut items = Vec::with_capacity(messages.len());
    let mut lines = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if matches!(message.role, Role::Assistant) || message.display_text.as_deref() == Some("") {
            items.append(&mut lines);
        }
        if let Some(text) = observation_line(message) {
            lines.push(DisplayItem::ObservationLine { index, text });
        }
        items.push(DisplayItem::Message(message));
    }
    items.append(&mut lines);
    items
}
