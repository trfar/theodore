pub mod agent_autocmd;
mod api;
mod background;
pub mod chunks;
pub mod docs;
pub mod docs_render;
mod error;
mod hook;
mod jobs;
pub mod key;
mod key_lint;
pub mod language;
mod loader;
mod pack;
pub(crate) mod plugin_permissions;
mod runtime;
pub mod session_snapshot;

pub use api::action::ActionInfo;
pub use api::agent::{UNDECLARED_REACH, UNPAID_REACH_ERR};
pub use api::keymap::{
    CursorShape, CursorStyle, InputMode, InputSnapshot, KeybindTicket, KeymapEntry, KeymapReader,
    KeymapSnapshot,
};
pub use api::net::set_allowed_private_hosts;
pub use api::options::{OptionSpec, OptionType, PluginOptionSpecs};
pub use api::pack::{Declared, PackOp};
pub use api::session::SessionSnapshotFn;
pub use api::tool::{INERT_WITH_MUTABLE_PATH_ERR, INERT_WITH_SCOPES_ERR, PERMISSION_SHAPE_ERR};
pub use api::ui::marks::{
    Decoration, InputRule, InputRulesReader, Mark, PatternRule, Reveal, VirtTextPos,
};
pub use api::ui::syntax::{SyntaxDoc, SyntaxEdit, SyntaxIndex, SyntaxInput, SyntaxRule};
pub use api::util::command::{
    Anchor, Axis, Border, BuiltinAction, ChatItem, ChatItemStatus, Dimension, Edge, FloatConfig,
    FloatConfigPatch, HintEntry, HintReader, HintSnapshot, InputDecorate, InputEdit, InputMarks,
    InputRequest, InputSubmit, LuaCommandInfo, LuaCommandReader, ModelRequest, NO_UI_ERR,
    PermissionOrigin, PermissionsRequest, PlanActionOutcome, PlanFormRow, PlanMenu, PlanRequest, PlanRowAction, SegmentEntry,
    SessionRequest, Split, TaskRequest, TextEdit, TitlePos, UiAction, UiReply, WinCommand,
    WinEvent, WinView,
};
pub use docs::{DocKind, FnDoc, ModuleDoc, ParamDoc, api_docs};
pub use error::PluginError;
pub use jobs::set_shell_preference;
pub use key::{Key, PASTE, RESERVED_KEYS, is_reserved};
pub use key_lint::KEY_WARNING;
pub use loader::{
    EventHandle, InitFiles, PERMISSION_NAME_WARNING, PluginHost, SKIPPED_PLUGIN_WARNING,
};
pub use agent::SessionEndReason;
pub use pack::{
    DeleteTarget, DiscoveredPackage, Discovery, InstallReport, Interaction, MANAGED_GROUP, Origin,
    PackCommand, PackContext, PackPlan, PackPreparation, PackReport, PlannedOp, UpdateOptions,
    UpdateTarget, apply_pack_plan, approvals_path, discover, discover_installed, install_declared,
    installed_names, lockfile_path, prepare_pack_command, sanitize_message, site_dir,
};
pub use plugin_permissions::{
    Missing, Permission, PluginPermissions, PluginReach, Requested, SENDS_PROMPT,
};
pub use runtime::{
    KILL_GRACE, MAX_INFLIGHT_TOOLS, MoveOutcome, PLAN_FORM_SLOT_DEADLINE,
    PLAN_ROW_HANDLER_DEADLINE, RestoreItem, RestoreReason, SLICE_WARN, WARM_TOOL_CAP,
};
pub use session_snapshot::{SessionQueueSnapshot, SessionSnapshot};
