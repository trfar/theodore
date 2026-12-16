use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arc_swap::{ArcSwap, ArcSwapOption};
use crossterm::event::{KeyCode, KeyEvent};
use ratatui::Frame;
use ratatui::layout::{Position, Rect};

use config::ModelPolicy;
use providers::Model;
use providers::ModelTier;
use providers::model_registry;
use providers::models_cache::ModelList;
use providers::provider::ProviderStatus;
use storage::model::with_recent;

use crate::components::Overlay;
use crate::components::list_picker::{ListPicker, PickerAction, PickerItem};
use crate::repaint::{Cadence, Dirty, Watch};

const TITLE: &str = " Models ";
const RECENT_SECTION: &str = "Recent";
const LOADING_NOTICE: &str = "loading models...";
const NO_KEY_LABEL: &str = "no key";
const OFFLINE_LABEL: &str = "offline";
const FALLBACK_LABEL: &str = "fallback";
const CURRENT_MARK: &str = "● ";
const FOOTER: &[(&str, &str)] = &[
    ("Enter", "select"),
    ("!", "strong"),
    ("@", "medium"),
    ("#", "weak"),
    ("$", "compaction"),
    ("%", "fold"),
    ("*", "fold all"),
];
const FOLD_KEY: KeyCode = KeyCode::Char('%');
const FOLD_ALL_KEY: KeyCode = KeyCode::Char('*');

fn tier_for_shortcut(key: KeyEvent) -> Option<ModelTier> {
    // Shift+digit arrives as the character it types, with the SHIFT bit
    // already folded into it by key normalization.
    let digit = match key.code {
        KeyCode::Char('!' | '¡') => '1',       // US, ES
        KeyCode::Char('@' | '"' | '™') => '2', // US, UK/DE
        KeyCode::Char('#' | '§' | '£') => '3', // US, DE, UK
        KeyCode::Char('$' | '€' | '¤') => '4', // US, EU, Nordic
        _ => return None,
    };
    match digit {
        '1' => Some(ModelTier::Strong),
        '2' => Some(ModelTier::Medium),
        '3' => Some(ModelTier::Weak),
        '4' => Some(ModelTier::Compaction),
        _ => None,
    }
}

/// A provider's one row, which its models hide behind while it is folded. It
/// says how many it has, and what discovery said when that needs fixing.
fn provider_row(
    slug: String,
    display: String,
    count: usize,
    status: Option<&ProviderStatus>,
) -> ModelEntry {
    let (status, needs_setup) = match status {
        Some(ProviderStatus::MissingKey) => (Some(NO_KEY_LABEL), true),
        Some(ProviderStatus::Failed(_)) if count == 0 => (Some(OFFLINE_LABEL), true),
        Some(ProviderStatus::Failed(_)) => (Some(FALLBACK_LABEL), false),
        Some(ProviderStatus::Live) | None => (None, false),
    };
    let plural = if count == 1 { "model" } else { "models" };
    ModelEntry {
        spec: slug.clone(),
        id: display.clone(),
        provider: slug,
        provider_display: display,
        suffix: status.map(str::to_string),
        detail: format!("{count} {plural}"),
        override_tiers: Vec::new(),
        is_provider: true,
        hidden: false,
        needs_setup,
    }
}

pub enum ModelPickerAction {
    Consumed,
    Select(String),
    AssignTier(String, ModelTier),
    UnassignTier(String, ModelTier),
    /// The unfolded set changed. The picker has no state dir, so the caller
    /// saves [`ModelPicker::expanded_providers`].
    Folded,
    /// Enter on a provider that cannot serve models until it is set up.
    Login(String),
    Close,
}

struct ModelEntry {
    /// The qualified spec, or the bare slug on a provider row.
    spec: String,
    id: String,
    provider: String,
    provider_display: String,
    suffix: Option<String>,
    detail: String,
    override_tiers: Vec<ModelTier>,
    is_provider: bool,
    /// A model of a folded provider, listed only while searching.
    hidden: bool,
    needs_setup: bool,
}

impl ModelEntry {
    fn is_recent(&self) -> bool {
        self.provider_display == RECENT_SECTION
    }
}

impl PickerItem for ModelEntry {
    fn label(&self) -> &str {
        &self.id
    }

    fn suffix(&self) -> Option<&str> {
        self.suffix.as_deref()
    }

    fn detail(&self) -> Option<&str> {
        Some(&self.detail)
    }

    fn section(&self) -> Option<&str> {
        Some(self.provider_display.as_str())
    }

    fn is_highlighted(&self) -> bool {
        !self.override_tiers.is_empty()
    }

    fn is_section_row(&self) -> bool {
        self.is_provider
    }

    fn is_hidden(&self) -> bool {
        self.hidden
    }
}

/// The recent models and the unfolded providers, one copy for every tab's
/// picker. A new tab opens without reading them from disk, and lists what
/// another tab changed.
#[derive(Default)]
pub struct PickerMemory {
    recents: ArcSwap<Vec<String>>,
    /// Providers listed with their models. Every other one is folded.
    expanded: ArcSwap<BTreeSet<String>>,
}

impl PickerMemory {
    pub fn new(recents: Vec<String>, expanded: BTreeSet<String>) -> Self {
        Self {
            recents: ArcSwap::from_pointee(recents),
            expanded: ArcSwap::from_pointee(expanded),
        }
    }

    pub fn record_recent(&self, spec: &str, policy: &ModelPolicy) {
        if policy.allows(spec) {
            self.recents
                .store(Arc::new(with_recent(&self.recents.load(), spec)));
        }
    }
}

pub struct ModelPicker {
    picker: ListPicker<ModelEntry>,
    models: Arc<ArcSwapOption<ModelList>>,
    available: Watch<ModelList>,
    memory: Arc<PickerMemory>,
    current_spec: String,
    needs_rebuild: bool,
    /// Entry to restore on refresh: `(was_recent, spec)`. Seeded from the
    /// preselection at open so it survives the background list arriving, and
    /// moved by user navigation.
    anchor: Option<(bool, String)>,
}

impl ModelPicker {
    pub fn new(models: Arc<ArcSwapOption<ModelList>>) -> Self {
        Self {
            picker: ListPicker::new().with_footer(FOOTER),
            models,
            available: Watch::default(),
            memory: Arc::default(),
            current_spec: String::new(),
            needs_rebuild: false,
            anchor: None,
        }
    }

    pub fn sharing(mut self, memory: Arc<PickerMemory>) -> Self {
        self.memory = memory;
        self
    }

    pub fn expanded_providers(&self) -> Arc<BTreeSet<String>> {
        self.memory.expanded.load_full()
    }

    pub fn open(&mut self, current_spec: &str) {
        self.current_spec = current_spec.to_owned();
        self.anchor = None;
        self.needs_rebuild = false;
        let _ = self.available.poll(self.models.load_full());
        let entries = self.load_entries();
        self.picker.open(entries, TITLE);
        self.show_loading();
        if self.preselect_current_model() {
            self.anchor = self.selected_anchor();
        }
    }

    /// Providers fetch their model lists in the background and drop them into
    /// a shared slot, which wakes nothing. An open picker has to notice on its
    /// own, so `App::tick` polls this instead of [`Self::view`] reading the
    /// slot mid render.
    pub fn refresh(&mut self) -> Dirty {
        if !self.picker.is_open() {
            return Dirty::NO;
        }
        let arrived = self.available.poll(self.models.load_full());
        if arrived == Dirty::NO && !self.needs_rebuild {
            return Dirty::NO;
        }
        self.needs_rebuild = false;
        let entries = self.load_entries();
        self.picker.replace_items(entries);
        self.show_loading();
        if let Some((was_recent, spec)) = &self.anchor {
            self.picker
                .select_item_by(|e| e.spec == *spec && e.is_recent() == *was_recent);
        } else {
            self.preselect_current_model();
        }
        Dirty::YES
    }

    /// A slow provider leaves a short list that looks final without this.
    fn show_loading(&mut self) {
        let loading = self.available.get().is_some_and(|list| list.loading);
        self.picker.set_notice(loading.then_some(LOADING_NOTICE));
    }

    fn load_entries(&self) -> Vec<ModelEntry> {
        let list = self.available.get();
        // A model the provider has retired must not linger in Recent. Only a
        // provider that answered live can say it is gone: a failed probe falls
        // back to a short static list, and snapshots taken while discovery is
        // still running are missing the providers that have yet to answer.
        let retired = |spec: &String| {
            list.is_some_and(|l| {
                !l.loading
                    && !l.specs.contains(spec)
                    && spec.split_once('/').is_some_and(|(provider, _)| {
                        l.providers.get(provider) == Some(&ProviderStatus::Live)
                    })
            })
        };
        let mut entries = Vec::new();
        for spec in self.memory.recents.load().iter() {
            if retired(spec) {
                continue;
            }
            if let Some(mut e) = parse_model_entry(spec) {
                e.suffix = Some(std::mem::take(&mut e.provider_display));
                e.provider_display = RECENT_SECTION.to_string();
                entries.push(e);
            }
        }
        // Keyed by display name, then slug: the order the providers list in.
        let mut groups: BTreeMap<(String, String), Vec<ModelEntry>> = BTreeMap::new();
        for entry in list
            .iter()
            .flat_map(|l| &l.specs)
            .filter_map(|spec| parse_model_entry(spec))
        {
            let key = (entry.provider_display.clone(), entry.provider.clone());
            groups.entry(key).or_default().push(entry);
        }
        // A provider with nothing to pick still lists when it needs fixing.
        for (slug, status) in list.iter().flat_map(|l| &l.providers) {
            if *status != ProviderStatus::Live
                && let Some(display) = provider_display(slug)
            {
                groups.entry((display, slug.clone())).or_default();
            }
        }
        let expanded = self.memory.expanded.load();
        for ((display, slug), mut models) in groups {
            let status = list.and_then(|l| l.providers.get(&slug));
            let hidden = !expanded.contains(&slug);
            entries.push(provider_row(slug, display, models.len(), status));
            models.sort_by(|a, b| a.id.cmp(&b.id));
            entries.extend(
                models
                    .into_iter()
                    .map(|model| ModelEntry { hidden, ..model }),
            );
        }
        for entry in &mut entries {
            if entry.spec == self.current_spec {
                entry.id.insert_str(0, CURRENT_MARK);
            }
        }
        entries
    }

    fn preselect_current_model(&mut self) -> bool {
        if self
            .picker
            .select_item_by(|e| e.spec == self.current_spec && !e.is_recent())
            || self.picker.select_item_by(|e| e.spec == self.current_spec)
        {
            return true;
        }
        // The top row might be a folded provider, and Enter there unfolds it
        // instead of picking a model.
        self.picker.select_item_by(|e| !e.is_provider);
        false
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
    }

    fn selected_anchor(&self) -> Option<(bool, String)> {
        self.picker
            .selected_item()
            .map(|e| (e.is_recent(), e.spec.clone()))
    }

    fn track_anchor<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let before = self.picker.selected_index();
        let result = f(self);
        if let (Some(before), Some(after)) = (before, self.picker.selected_index())
            && before != after
        {
            self.anchor = self.selected_anchor();
        }
        result
    }

    pub fn handle_paste(&mut self, text: &str) {
        self.track_anchor(|p| p.picker.handle_paste(text));
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> ModelPickerAction {
        self.track_anchor(|p| p.handle_key_inner(key))
    }

    fn toggle_fold(&mut self, slug: String) -> ModelPickerAction {
        let mut expanded = BTreeSet::clone(&self.memory.expanded.load());
        if !expanded.remove(&slug) {
            expanded.insert(slug.clone());
        }
        self.memory.expanded.store(Arc::new(expanded));
        // Following the provider row keeps the cursor on it, so the next press
        // undoes this one.
        self.anchor = Some((false, slug));
        self.needs_rebuild = true;
        ModelPickerAction::Folded
    }

    fn toggle_all_folds(&mut self) -> ModelPickerAction {
        let expanded = if self.memory.expanded.load().is_empty() {
            self.available
                .get()
                .iter()
                .flat_map(|l| &l.specs)
                .filter_map(|spec| spec.split_once('/'))
                .map(|(slug, _)| slug.to_owned())
                .collect()
        } else {
            BTreeSet::new()
        };
        self.memory.expanded.store(Arc::new(expanded));
        if let Some(entry) = self.picker.selected_item().filter(|e| !e.is_recent()) {
            self.anchor = Some((false, entry.provider.clone()));
        }
        self.needs_rebuild = true;
        ModelPickerAction::Folded
    }

    fn handle_key_inner(&mut self, key: KeyEvent) -> ModelPickerAction {
        if key.code == FOLD_ALL_KEY {
            return self.toggle_all_folds();
        }
        let selected = self.picker.selected_item();
        // Enter on a provider row would hand back a bare slug as the model.
        if key.code == FOLD_KEY
            || (key.code == KeyCode::Enter && selected.is_some_and(|e| e.is_provider))
        {
            // Swallowed even on an empty list, so `%` never ends up typed
            // into the search.
            let Some(entry) = selected else {
                return ModelPickerAction::Consumed;
            };
            let slug = entry.provider.clone();
            if key.code == KeyCode::Enter && entry.needs_setup {
                return ModelPickerAction::Login(slug);
            }
            return self.toggle_fold(slug);
        }
        if let Some(tier) = tier_for_shortcut(key)
            && let Some(entry) = self.picker.selected_item()
        {
            if entry.is_provider {
                return ModelPickerAction::Consumed;
            }
            let spec = entry.spec.clone();
            self.needs_rebuild = true;
            if entry.override_tiers.contains(&tier) {
                ModelPickerAction::UnassignTier(spec, tier)
            } else {
                ModelPickerAction::AssignTier(spec, tier)
            }
        } else {
            match self.picker.handle_key(key) {
                PickerAction::Consumed => ModelPickerAction::Consumed,
                PickerAction::Select(entry) => ModelPickerAction::Select(entry.spec),
                PickerAction::Close => ModelPickerAction::Close,
            }
        }
    }

    pub fn view(&mut self, frame: &mut Frame, area: Rect) -> (Rect, Option<Position>) {
        self.picker.view(frame, area)
    }
}

impl Overlay for ModelPicker {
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

fn provider_display(slug: &str) -> Option<String> {
    let config = config::providers::ProvidersConfig::load();
    let def = config.get(slug)?;
    Some(config::providers::resolve_display_name(
        slug,
        Some(def),
    ))
}

fn parse_model_entry(spec: &str) -> Option<ModelEntry> {
    let (provider_str, model_id) = spec.split_once('/')?;
    let provider_display = provider_display(provider_str)?;

    let override_tiers = model_registry::override_tiers(spec);
    let tier = match Model::from_spec(spec) {
        Ok(m) => m.tier.to_string(),
        Err(_) => String::new(),
    };
    let tier = if override_tiers.is_empty() {
        tier
    } else {
        override_tiers
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("/")
    };
    let detail = tier;
    let id = model_id.to_string();
    Some(ModelEntry {
        spec: spec.to_string(),
        id,
        provider: provider_str.to_string(),
        provider_display,
        suffix: None,
        detail,
        override_tiers,
        is_provider: false,
        hidden: false,
        needs_setup: false,
    })
}
