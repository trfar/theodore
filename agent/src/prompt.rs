use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use strum::{Display, EnumIter, EnumString, IntoEnumIterator};

use crate::template::Vars;
use crate::tools::{ToolFilter, ToolRegistry};

pub trait ValidNames: IntoEnumIterator + std::fmt::Display {
    fn valid_names() -> String {
        Self::iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub const SYSTEM_PROMPT: &str = include_str!("prompts/system.md");
pub const PLAN_PROMPT: &str = include_str!("prompts/plan.md");
pub const RESEARCH_PROMPT: &str = include_str!("prompts/research.md");
pub const GENERAL_PROMPT: &str = include_str!("prompts/general.md");
pub const COMPACTION_SYSTEM: &str = include_str!("prompts/compaction.md");
pub const COMPACTION_USER: &str = include_str!("prompts/compaction_user.md");
pub const DEFAULT_IDENTITY: &str = include_str!("prompts/system_identity.md");
pub const DEFAULT_TONE: &str = include_str!("prompts/system_tone.md");

const DEFAULT_EFFICIENT_TOOLS: &str = include_str!("prompts/efficient_tools.md");
const INSTRUCTIONS_MARKER: &str = "instructions";
const INSTRUCTIONS_SLOT: &str = "{{instructions}}";

/// Singleton slots retain only the last contribution. Aggregate slots append
/// every contribution to the selected section default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumString, Display)]
#[strum(serialize_all = "snake_case")]
pub enum SlotKind {
    Singleton,
    Aggregate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumString, Display, EnumIter)]
#[strum(serialize_all = "snake_case")]
pub enum Slot {
    Identity,
    Tone,
    ToolUsage,
    EfficientTools,
    Conventions,
    AfterInstructions,
    Objectivity,
    Completion,
}

impl Slot {
    fn marker(self) -> &'static str {
        match self {
            Slot::Identity => "{{identity}}",
            Slot::Tone => "{{tone}}",
            Slot::ToolUsage => "{{tool_usage}}",
            Slot::EfficientTools => "{{efficient_tools}}",
            Slot::Conventions => "{{conventions}}",
            Slot::AfterInstructions => "{{after_instructions}}",
            Slot::Objectivity => "{{objectivity}}",
            Slot::Completion => "{{completion}}",
        }
    }

    pub fn kind(self) -> SlotKind {
        match self {
            Slot::Identity | Slot::Tone => SlotKind::Singleton,
            _ => SlotKind::Aggregate,
        }
    }

    pub fn names_for_kind(kind: SlotKind) -> String {
        Self::iter()
            .filter(|s| s.kind() == kind)
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumString, Display, EnumIter)]
#[strum(serialize_all = "snake_case")]
pub enum PromptId {
    System,
    Research,
    General,
    Plan,
}

impl PromptId {
    /// Default targets for additive hints without an explicit prompt list.
    pub const ALL: &[PromptId] = &[PromptId::System, PromptId::Research, PromptId::General];

    fn template(self) -> &'static str {
        match self {
            PromptId::System => SYSTEM_PROMPT,
            PromptId::Research => RESEARCH_PROMPT,
            PromptId::General => GENERAL_PROMPT,
            PromptId::Plan => PLAN_PROMPT,
        }
    }

    /// Whether a section is present in this prompt's built-in template.
    pub fn has_slot(self, slot: Slot) -> bool {
        self.template().contains(slot.marker())
    }

    pub(crate) fn default_section(self, slot: Slot) -> &'static str {
        match (self, slot) {
            (PromptId::System, Slot::Identity) => DEFAULT_IDENTITY,
            (PromptId::System, Slot::Tone) => DEFAULT_TONE,
            (PromptId::System, Slot::Objectivity) => include_str!("prompts/system_objectivity.md"),
            (PromptId::System, Slot::ToolUsage) => include_str!("prompts/system_tool_usage.md"),
            (PromptId::System, Slot::Conventions) => include_str!("prompts/system_conventions.md"),
            (PromptId::System, Slot::Completion) => include_str!("prompts/system_completion.md"),
            (PromptId::Research, Slot::Identity) => include_str!("prompts/research_identity.md"),
            (PromptId::Research, Slot::Tone) => include_str!("prompts/research_tone.md"),
            (PromptId::Research, Slot::ToolUsage) => include_str!("prompts/research_tool_usage.md"),
            (PromptId::Research, Slot::Completion) => {
                include_str!("prompts/research_completion.md")
            }
            (PromptId::General, Slot::Identity) => include_str!("prompts/general_identity.md"),
            (PromptId::General, Slot::Tone) => include_str!("prompts/general_tone.md"),
            (PromptId::General, Slot::ToolUsage) => include_str!("prompts/general_tool_usage.md"),
            (PromptId::General, Slot::Conventions) => {
                include_str!("prompts/general_conventions.md")
            }
            (PromptId::General, Slot::Completion) => include_str!("prompts/general_completion.md"),
            (_, Slot::EfficientTools) => DEFAULT_EFFICIENT_TOOLS,
            _ => "",
        }
    }
}

impl ValidNames for Slot {}
impl ValidNames for PromptId {}

#[derive(Clone)]
pub struct SlotEntry {
    pub plugin: Arc<str>,
    pub content: String,
}

#[derive(Clone, Default)]
pub struct ResolvedPrompts {
    entries: HashMap<(PromptId, Slot), Vec<SlotEntry>>,
    templates: HashMap<PromptId, String>,
    sections: HashMap<(PromptId, Slot), String>,
}

impl ResolvedPrompts {
    pub fn get(&self, prompt: PromptId, slot: Slot) -> &[SlotEntry] {
        self.entries
            .get(&(prompt, slot))
            .map(|v| v.as_slice())
            .unwrap_or_default()
    }

    pub fn insert(&mut self, prompt: PromptId, slot: Slot, entry: SlotEntry) {
        self.entries.entry((prompt, slot)).or_default().push(entry);
    }

    /// Without the hints of plugins whose every tool `filter` keeps out of the
    /// run, so the prompt never tells the model to call a tool it can't see.
    /// A singleton slot stays: a persona is not about a tool.
    pub fn for_tools(&self, registry: &ToolRegistry, filter: &ToolFilter) -> Cow<'_, Self> {
        let hidden = registry.plugins_filtered_out(filter);
        if hidden.is_empty() {
            return Cow::Borrowed(self);
        }
        let mut prompts = self.clone();
        for ((_, slot), entries) in &mut prompts.entries {
            if slot.kind() == SlotKind::Aggregate {
                entries.retain(|entry| !hidden.contains(&entry.plugin));
            }
        }
        Cow::Owned(prompts)
    }

    pub fn set_template(&mut self, prompt: PromptId, content: String) {
        self.templates.insert(prompt, content);
    }

    pub fn set_section(&mut self, prompt: PromptId, slot: Slot, content: String) {
        self.sections.insert((prompt, slot), content);
    }

    pub fn has_template(&self, prompt: PromptId) -> bool {
        self.templates.contains_key(&prompt)
    }

    pub fn has_replacements(&self) -> bool {
        !self.templates.is_empty() || !self.sections.is_empty()
    }

    pub fn has_slot(&self, prompt: PromptId, slot: Slot) -> bool {
        self.template(prompt).contains(slot.marker())
    }

    pub fn renders_instructions(&self, prompt: PromptId) -> bool {
        self.template(prompt).contains(INSTRUCTIONS_SLOT)
    }

    pub fn template(&self, prompt: PromptId) -> &str {
        self.templates
            .get(&prompt)
            .map(String::as_str)
            .unwrap_or_else(|| prompt.template())
    }

    /// Static authored policy, in catalogue order. Lengths prevent text or
    /// delimiters in content from projectng distinct policies share a key.
    pub fn policy_key(&self) -> String {
        let mut key = String::new();
        for prompt in [PromptId::System, PromptId::Plan] {
            if let Some(content) = self.templates.get(&prompt) {
                key.push_str(&format!("template:{prompt}:{}:{content};", content.len()));
            }
            for slot in Slot::iter() {
                if let Some(content) = self.sections.get(&(prompt, slot)) {
                    key.push_str(&format!(
                        "section:{prompt}:{slot}:{}:{content};",
                        content.len()
                    ));
                }
            }
        }
        key
    }

    /// Expand only the template's variables and insertion points. Inserted
    /// plugin text and project instructions are never recursively rendered.
    pub fn render(&self, prompt: PromptId, vars: &Vars, instructions: &str) -> String {
        let mut remaining = self.template(prompt);
        let mut out = String::with_capacity(remaining.len());
        while let Some(open) = remaining.find("{{") {
            out.push_str(&vars.apply(&remaining[..open]));
            let marker = &remaining[open..];
            let Some(close) = marker.find("}}") else {
                out.push_str(&vars.apply(marker));
                return out;
            };
            let name = &marker[2..close];
            remaining = &marker[close + 2..];
            if name == INSTRUCTIONS_MARKER {
                out.push_str(instructions);
            } else if let Ok(slot) = name.parse::<Slot>() {
                let content = self.section(prompt, slot);
                out.push_str(&content);
                if content.is_empty() {
                    remaining = remaining.strip_prefix('\n').unwrap_or(remaining);
                }
            } else {
                out.push_str(&vars.apply(&marker[..close + 2]));
            }
        }
        out.push_str(&vars.apply(remaining));
        out
    }

    /// Effective section content, including its default and contributions.
    pub fn section(&self, prompt: PromptId, slot: Slot) -> String {
        let entries = self.get(prompt, slot);
        if slot.kind() == SlotKind::Singleton {
            return entries
                .last()
                .map(|entry| entry.content.as_str())
                .unwrap_or_else(|| prompt.default_section(slot))
                .to_string();
        }
        let replacement = self.sections.get(&(prompt, slot));
        let default = replacement
            .map(String::as_str)
            .unwrap_or_else(|| prompt.default_section(slot));
        if slot == Slot::EfficientTools && replacement.is_none() && !entries.is_empty() {
            let extras = entries
                .iter()
                .map(|entry| entry.content.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return format!("{}, {extras}.", default.trim_end_matches('.'));
        }
        std::iter::once(default)
            .chain(entries.iter().map(|entry| entry.content.as_str()))
            .filter(|content| !content.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Render without environment variables, for callers that supply none.
pub fn assemble(id: PromptId, prompts: &ResolvedPrompts, instructions: &str) -> String {
    prompts.render(id, &Vars::default(), instructions)
}
