use std::collections::HashMap;
use std::sync::Arc;

use crate::app::tasks::count_phrase;
use crate::components::Overlay;
use crate::components::keybindings::key;
use crate::components::list_picker::{ListPicker, PickerAction, PickerItem};
use crate::repaint::Cadence;

use crossterm::event::{KeyCode, KeyEvent};
use providers::{Message, Role};
use ratatui::Frame;
use ratatui::layout::{Position, Rect};

const TITLE: &str = " Rewind ";
const PREVIEW_MAX_LEN: usize = 80;
pub(crate) const NO_TURNS_MSG: &str = "No user turns to rewind to";
const FOOTER: &[(&str, &str)] = &[("Enter", "rewind"), (key::FORK.label, "fork")];
const CONFIRM_PREFIX: &str = "Press enter again to rewind and stop ";
const ONE_TASK: &str = "1 background task";
const MANY_TASKS_SUFFIX: &str = " background tasks";
const NAMES_OPEN: &str = " (";
const NAMES_CLOSE: &str = ")";
const NAMES_SEP: &str = ", ";

/// Whether a rewind to {turn_index} takes the call {id} out of history. A
/// task no call in history names is not a moved call, and stays.
pub(crate) fn drops_receipt(messages: &[Message], turn_index: usize, id: &str) -> bool {
    messages
        .iter()
        .position(|m| m.tool_uses().any(|(tool_id, _, _)| tool_id == id))
        .is_some_and(|at| at >= turn_index)
}

/// The names come last: the line is cut at the picker's edge, and what to
/// press must survive the cut.
fn stop_notice(stopped: &[&(Arc<str>, String)]) -> String {
    let count = count_phrase(stopped.len(), ONE_TASK, MANY_TASKS_SUFFIX);
    let names: Vec<&str> = stopped.iter().map(|(_, name)| name.as_str()).collect();
    format!(
        "{CONFIRM_PREFIX}{count}{NAMES_OPEN}{}{NAMES_CLOSE}",
        names.join(NAMES_SEP)
    )
}

pub enum RewindPickerAction {
    Consumed,
    Select(RewindEntry),
    Fork(RewindEntry),
    Close,
}

pub struct RewindEntry {
    pub turn_index: usize,
    pub prompt_preview: String,
    pub prompt_text: String,
}

impl PickerItem for RewindEntry {
    fn label(&self) -> &str {
        &self.prompt_preview
    }
}

/// A rewind that would stop background tasks says so on the first Enter and
/// acts on the second, the way quitting does.
pub struct RewindPicker {
    picker: ListPicker<RewindEntry>,
    /// What each turn that stops tasks says, keyed by `turn_index`.
    stops: HashMap<usize, String>,
    armed: Option<usize>,
}

impl RewindPicker {
    pub fn new() -> Self {
        Self {
            picker: ListPicker::new().with_footer(FOOTER),
            stops: HashMap::new(),
            armed: None,
        }
    }

    pub fn open(
        &mut self,
        messages: &[Message],
        running: &[(Arc<str>, String)],
    ) -> Result<(), String> {
        let mut turn_num = 0usize;
        let mut entries: Vec<RewindEntry> = Vec::new();
        // Context updates go out right before the prompt they came with, so
        // rewinding to the prompt takes them too, leaving the transcript as
        // it was before the prompt was sent.
        let mut updates_from = None;
        for (msg_idx, msg) in messages.iter().enumerate() {
            if msg.is_context_update() {
                updates_from.get_or_insert(msg_idx);
                continue;
            }
            let sent_from = updates_from.take().unwrap_or(msg_idx);
            if !matches!(msg.role, Role::User) || msg.is_from_host() {
                continue;
            }
            let Some(full_text) = msg.user_text() else {
                continue;
            };
            turn_num += 1;
            let first_line = full_text.lines().next().unwrap_or("");
            let preview = if first_line.len() > PREVIEW_MAX_LEN {
                format!(
                    "{turn_num}: {}...",
                    &first_line[..first_line.floor_char_boundary(PREVIEW_MAX_LEN)]
                )
            } else {
                format!("{turn_num}: {first_line}")
            };
            entries.push(RewindEntry {
                turn_index: sent_from,
                prompt_preview: preview,
                prompt_text: full_text.to_owned(),
            });
        }
        if entries.is_empty() {
            return Err(NO_TURNS_MSG.into());
        }
        entries.reverse();
        self.stops = entries
            .iter()
            .filter_map(|entry| {
                let stopped: Vec<_> = running
                    .iter()
                    .filter(|(id, _)| drops_receipt(messages, entry.turn_index, id))
                    .collect();
                (!stopped.is_empty()).then(|| (entry.turn_index, stop_notice(&stopped)))
            })
            .collect();
        self.armed = None;
        self.picker.set_error_text(None);
        self.picker.open(entries, TITLE);
        Ok(())
    }

    pub fn is_open(&self) -> bool {
        self.picker.is_open()
    }

    pub fn close(&mut self) {
        self.picker.close();
    }

    pub fn contains(&self, pos: Position) -> bool {
        self.picker.contains(pos)
    }

    pub fn scroll(&mut self, delta: i32) {
        self.picker.scroll(delta);
        self.disarm_if_moved();
    }

    pub fn handle_paste(&mut self, text: &str) {
        self.picker.handle_paste(text);
        self.disarm_if_moved();
    }

    /// The confirmation is for the entry it was shown on. Coming back to
    /// that entry asks again rather than rewinding on the first Enter.
    fn disarm_if_moved(&mut self) {
        let selected = self.picker.selected_item().map(|entry| entry.turn_index);
        if self.armed.is_some() && self.armed != selected {
            self.armed = None;
            self.picker.set_alert_text(None);
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> RewindPickerAction {
        if key::FORK.matches(key) {
            return self
                .picker
                .take_selected()
                .map_or(RewindPickerAction::Consumed, RewindPickerAction::Fork);
        }
        if key.code == KeyCode::Enter
            && let Some(turn) = self.picker.selected_item().map(|entry| entry.turn_index)
            && self.armed != Some(turn)
            && let Some(notice) = self.stops.get(&turn)
        {
            self.armed = Some(turn);
            self.picker.set_alert_text(Some(notice.clone()));
            return RewindPickerAction::Consumed;
        }
        let action = self.picker.handle_key(key);
        self.disarm_if_moved();
        match action {
            PickerAction::Consumed => RewindPickerAction::Consumed,
            PickerAction::Select(entry) => RewindPickerAction::Select(entry),
            PickerAction::Close => RewindPickerAction::Close,
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        self.picker.view(frame, area)
    }
}

impl Overlay for RewindPicker {
    fn is_prompting(&self) -> bool {
        false
    }

    fn is_open(&self) -> bool {
        self.is_open()
    }

    fn close(&mut self) {
        self.close()
    }

    fn cadence(&self) -> Cadence {
        self.picker.cadence()
    }
}
