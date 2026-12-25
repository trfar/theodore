use crossterm::event::{KeyCode, KeyEvent};
use ratatui::Frame;
use ratatui::layout::{Position, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};

use config::providers::{self, Protocol, ProviderDef, ProvidersConfig, slugify};
use storage::StateDir;
use storage::model::persist_model;

use crate::components::list_picker::{ListPicker, PickerAction, PickerItem};
use crate::components::modal::Modal;
use crate::components::{Overlay, chevron_span, field_line, painted_caret};
use crate::text_buffer::TextBuffer;
use crate::theme;

const TITLE: &str = " Provider ";
const WRAP: Wrap = Wrap { trim: true };

#[derive(Clone)]
struct ProviderItem {
    slug: String,
    display_name: String,
    has_key: bool,
    has_env: bool,
}

impl PickerItem for ProviderItem {
    fn label(&self) -> &str {
        &self.display_name
    }

    fn detail(&self) -> Option<&str> {
        if self.has_key {
            Some("saved")
        } else if self.has_env {
            Some("env")
        } else {
            None
        }
    }
}

struct CustomInfo {
    base_url: String,
}

enum Step {
    Closed,
    PickProvider(ListPicker<ProviderItem>),
    CustomName {
        input: TextBuffer,
    },
    CustomUrl {
        input: TextBuffer,
        slug: String,
    },
    EditEndpoint {
        input: TextBuffer,
        slug: String,
        name: String,
    },
    EnterKey {
        input: TextBuffer,
        slug: String,
        display_name: String,
        custom: Option<CustomInfo>,
        new_url: Option<String>,
    },
    Done {
        message: String,
    },
}

enum StepAction {
    None,
    GoEnterKey {
        slug: String,
        display_name: String,
        custom: Option<CustomInfo>,
        new_url: Option<String>,
    },
    GoCustomName,
    GoCustomUrl {
        slug: String,
    },
    GoEditEndpoint {
        slug: String,
        name: String,
    },
    GoDone {
        message: String,
        model_spec: Option<String>,
        slug: String,
        /// The endpoint was written to providers.toml, so the running
        /// provider still points at the old URL until it is rebuilt.
        url_changed: bool,
    },
    Back,
    Close,
}

pub struct ProviderEditor {
    step: Step,
    provider_items: Vec<ProviderItem>,
    storage: Option<storage::StateDir>,
}

impl ProviderEditor {
    pub fn new() -> Self {
        Self {
            step: Step::Closed,
            provider_items: Vec::new(),
            storage: None,
        }
    }

    pub fn open(&mut self, storage: storage::StateDir) {
        let config = providers::ProvidersConfig::load();
        let mut items: Vec<ProviderItem> = config
            .providers
            .iter()
            .map(|(slug, def)| {
                let has_key = def.api_key.as_deref().is_some_and(|key| !key.is_empty());
                let has_env =
                    std::env::var(providers::resolve_api_key_env(slug, Some(def))).is_ok();
                ProviderItem {
                    slug: slug.clone(),
                    display_name: def.display_name.clone().unwrap_or_else(|| slug.clone()),
                    has_key,
                    has_env,
                }
            })
            .collect();

        items.push(ProviderItem {
            slug: "custom".to_string(),
            display_name: "Custom provider...".to_string(),
            has_key: false,
            has_env: false,
        });

        self.provider_items = items.clone();
        let mut picker = ListPicker::new();
        picker.open(items, TITLE);
        self.storage = Some(storage);
        self.step = Step::PickProvider(picker);
    }

    /// Opens on `slug`'s own setup, as Enter on its row would.
    pub fn open_for(&mut self, storage: StateDir, slug: &str) -> ProviderEditorAction {
        self.open(storage);
        if let Step::PickProvider(picker) = &mut self.step
            && picker.select_item_by(|item| item.slug == slug)
        {
            self.handle_key(KeyEvent::from(KeyCode::Enter))
        } else {
            ProviderEditorAction::Consumed
        }
    }

    /// A list step filters on what is pasted, as typing does. A step with no
    /// field drops it.
    pub fn handle_paste(&mut self, text: &str) {
        match &mut self.step {
            Step::PickProvider(picker) => picker.handle_paste(text),
            Step::CustomName { input }
            | Step::CustomUrl { input, .. }
            | Step::EditEndpoint { input, .. }
            | Step::EnterKey { input, .. } => input.insert_text(text),
            Step::Closed | Step::Done { .. } => {}
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> ProviderEditorAction {
        let action = match &mut self.step {
            Step::Closed => return ProviderEditorAction::Consumed,
            Step::PickProvider(picker) => match picker.handle_key(key) {
                PickerAction::Select(item) => {
                    if item.slug == "custom" {
                        StepAction::GoCustomName
                    } else {
                        let slug = item.slug.clone();
                        let config = providers::ProvidersConfig::load();
                        let display_name =
                            providers::resolve_display_name(&item.slug, config.get(&item.slug));
                        StepAction::GoEditEndpoint {
                            slug,
                            name: display_name,
                        }
                    }
                }
                PickerAction::Close => StepAction::Close,
                PickerAction::Consumed => {
                    return ProviderEditorAction::Consumed;
                }
            },
            Step::EditEndpoint {
                input,
                slug,
                name,
            } => match key.code {
                KeyCode::Enter => {
                    let base_url = input.value().trim().to_string();
                    // An empty field keeps the endpoint the entry already has,
                    // and an unchanged URL is not handed on: the key step then
                    // leaves providers.toml alone.
                    let saved = providers::ProvidersConfig::load()
                        .get(slug)
                        .and_then(|d| d.base_url.clone());
                    let new_url = if base_url.is_empty() || Some(&base_url) == saved.as_ref() {
                        None
                    } else {
                        Some(base_url)
                    };
                    StepAction::GoEnterKey {
                        slug: slug.clone(),
                        display_name: name.clone(),
                        custom: None,
                        new_url,
                    }
                }
                KeyCode::Esc => StepAction::Back,
                _ => {
                    input.handle_key(key);
                    return ProviderEditorAction::Consumed;
                }
            },
            Step::CustomName { input } => match key.code {
                KeyCode::Enter => {
                    let name = input.value().trim().to_string();
                    let slug = slugify(&name);
                    if slug.is_empty() {
                        return ProviderEditorAction::Consumed;
                    }
                    StepAction::GoCustomUrl { slug }
                }
                KeyCode::Esc => StepAction::Back,
                _ => {
                    input.handle_key(key);
                    return ProviderEditorAction::Consumed;
                }
            },
            Step::CustomUrl { input, slug } => match key.code {
                KeyCode::Enter => {
                    let base_url = input.value().trim().to_string();
                    if base_url.is_empty() {
                        return ProviderEditorAction::Consumed;
                    }
                    StepAction::GoEnterKey {
                        slug: slug.clone(),
                        display_name: format!("Custom ({})", slug),
                        custom: Some(CustomInfo { base_url }),
                        new_url: None,
                    }
                }
                KeyCode::Esc => StepAction::Back,
                _ => {
                    input.handle_key(key);
                    return ProviderEditorAction::Consumed;
                }
            },
            Step::EnterKey {
                input,
                slug,
                display_name,
                custom,
                new_url,
                ..
            } => match key.code {
                KeyCode::Enter => {
                    // A key is always optional: local engines ignore the
                    // Authorization header, and an entered key lands in
                    // providers.toml as `api_key`.
                    let api_key = input.value().trim().to_string();
                    let Some(storage) = self.storage.as_ref() else {
                        self.step = Step::Closed;
                        return ProviderEditorAction::Close;
                    };
                    let slug_c = slug.clone();
                    let dn_c = display_name.clone();
                    let storage = storage.clone();
                    let custom_c = custom.take();
                    let new_url_c = new_url.take();
                    let url_changed = new_url_c.is_some();

                    let mut config = ProvidersConfig::load();
                    let mut def = if let Some(info) = &custom_c {
                        ProviderDef {
                            display_name: Some(dn_c.clone()),
                            protocol: Some(Protocol::Openai),
                            base_url: Some(info.base_url.clone()),
                            api_key_env: Some(
                                format!("{}_API_KEY", slug_c.to_uppercase().replace('-', "_")),
                            ),
                            discover_models: true,
                            ..Default::default()
                        }
                    } else {
                        config.get(&slug_c).cloned().unwrap_or_default()
                    };
                    if let Some(url) = new_url_c {
                        def.base_url = Some(url);
                    }
                    if !api_key.is_empty() {
                        def.api_key = Some(api_key);
                    }
                    config.upsert(slug_c.clone(), def);
                    if let Err(e) = config.save() {
                        return self.transition(StepAction::GoDone {
                            message: format!("Error saving config: {e}"),
                            model_spec: None,
                            slug: slug_c.clone(),
                            url_changed: false,
                        });
                    }

                    let default_model = providers::resolve_default_model(&slug_c, config.get(&slug_c));
                    if let Some(model) = &default_model {
                        persist_model(&storage, model);
                    }

                    StepAction::GoDone {
                        message: format!("Saved: {dn_c}"),
                        model_spec: default_model,
                        slug: slug_c.clone(),
                        url_changed,
                    }
                }
                KeyCode::Esc => StepAction::Back,
                _ => {
                    input.handle_key(key);
                    return ProviderEditorAction::Consumed;
                }
            },
            Step::Done { .. } => {
                if matches!(key.code, KeyCode::Enter | KeyCode::Esc) {
                    StepAction::Close
                } else {
                    StepAction::None
                }
            }
        };

        self.transition(action)
    }

    fn transition(&mut self, action: StepAction) -> ProviderEditorAction {
        match action {
            StepAction::None => ProviderEditorAction::Consumed,
            StepAction::GoEnterKey {
                slug,
                display_name,
                custom,
                new_url,
            } => {
                self.step = Step::EnterKey {
                    input: TextBuffer::new(String::new()),
                    slug,
                    display_name,
                    custom,
                    new_url,
                };
                ProviderEditorAction::Consumed
            }
            StepAction::GoEditEndpoint {
                slug,
                name,
            } => {
                let url = providers::ProvidersConfig::load()
                    .get(&slug)
                    .and_then(|d| d.base_url.clone())
                    .unwrap_or_default();
                let mut input = TextBuffer::new(url);
                input.move_end();
                self.step = Step::EditEndpoint {
                    input,
                    slug,
                    name,
                };
                ProviderEditorAction::Consumed
            }
            StepAction::GoCustomName => {
                self.step = Step::CustomName {
                    input: TextBuffer::new(String::new()),
                };
                ProviderEditorAction::Consumed
            }
            StepAction::GoCustomUrl { slug } => {
                self.step = Step::CustomUrl {
                    input: TextBuffer::new(String::new()),
                    slug,
                };
                ProviderEditorAction::Consumed
            }
            StepAction::GoDone {
                message,
                model_spec,
                slug,
                url_changed,
            } => {
                self.step = Step::Done { message };
                if let Some(spec) = model_spec {
                    ProviderEditorAction::Saved {
                        model_spec: spec,
                        slug,
                        url_changed,
                    }
                } else {
                    ProviderEditorAction::Configured { slug }
                }
            }
            StepAction::Back => {
                let mut picker = ListPicker::new();
                picker.open(self.provider_items.clone(), TITLE);
                self.step = Step::PickProvider(picker);
                ProviderEditorAction::Consumed
            }
            StepAction::Close => {
                self.step = Step::Closed;
                ProviderEditorAction::Close
            }
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        match &mut self.step {
            Step::Closed => (Rect::default(), None),
            Step::PickProvider(picker) => picker.view(frame, area),
            Step::CustomName { input } => input_step_view(
                frame,
                area,
                " Provider name ",
                "Enter provider name, then Enter",
                input,
            ),
            Step::CustomUrl { input, .. } => input_step_view(
                frame,
                area,
                " Base URL ",
                "Enter base URL, then Enter",
                input,
            ),
            Step::EditEndpoint { input, .. } => input_step_view(
                frame,
                area,
                " Base URL ",
                "Edit base URL, then Enter",
                input,
            ),
            Step::EnterKey {
                input,
                display_name,
                ..
            } => {
                let title = format!(" {display_name} ");
                input_step_view(
                    frame,
                    area,
                    &title,
                    "Paste API key, or Enter to skip",
                    input,
                )
            }
            Step::Done { message } => {
                let modal = Modal {
                    title: " Provider ",
                    width_percent: 50,
                    min_width: 0,
                    max_height_percent: 30,
                };
                let (popup, inner) = modal.render(frame, area, 1);
                frame.render_widget(
                    Paragraph::new(Line::from(message.clone()))
                        .style(Style::new().bg(theme::current().background)),
                    inner,
                );
                (popup, None)
            }
        }
    }
}

impl Overlay for ProviderEditor {
    fn is_prompting(&self) -> bool {
        false
    }

    fn is_open(&self) -> bool {
        !matches!(self.step, Step::Closed)
    }

    fn close(&mut self) {
        self.step = Step::Closed;
    }
}

fn step_modal(title: &str) -> Modal<'_> {
    Modal {
        title,
        width_percent: 65,
        min_width: 0,
        max_height_percent: 40,
    }
}

fn input_step_view(
    frame: &mut Frame,
    area: Rect,
    title: &str,
    hint: &'static str,
    input: &TextBuffer,
) -> (Rect, Option<Position>) {
    let (popup, inner) = step_modal(title).render(frame, area, 2);
    let t = theme::current();
    let hint_rows = Paragraph::new(hint).wrap(WRAP).line_count(inner.width);
    let (input_line, caret) = field_line(
        vec![chevron_span()],
        input.value(),
        input.cursor_byte(),
        t.cursor,
        Style::default(),
    );
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(hint, t.input_placeholder)),
            input_line,
        ])
        .style(Style::new().bg(t.background))
        .wrap(WRAP),
        inner,
    );
    (
        popup,
        painted_caret(frame.buffer_mut(), inner, &caret, hint_rows),
    )
}

#[derive(Debug)]
pub enum ProviderEditorAction {
    Consumed,
    Close,
    Saved {
        model_spec: String,
        slug: String,
        /// The endpoint was written to providers.toml, so the provider has to
        /// be rebuilt before a model switch reuses the cached one.
        url_changed: bool,
    },
    Configured {
        slug: String,
    },
}
