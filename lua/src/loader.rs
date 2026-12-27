use agent::UiWaker;
use std::collections::HashMap;
use std::fmt::Display;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use include_dir::{Dir, File, include_dir};
use agent::permissions::{PluginRuleStore, carries_builtin_defaults};
use agent::tools::ToolRegistry;
use agent::{Cutter, SessionEndReason};
use config::{GatedFile, PluginsConfig, TheodoreConfig, RawConfig};
use tokio::runtime::{Builder, EnterGuard, Handle, Runtime, RuntimeFlavor};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;
use tokio::time::timeout_at;

use crate::agent_autocmd::HostEvent;
use crate::api::keymap::{KeybindTicket, KeymapReader};
use crate::api::options::{PluginOptionSpecs, PluginOpts};
use crate::api::slot::{LayeredTools, PLAN_FORM_ACTIONS_SLOT, PLAN_FORM_SLOT};
use crate::api::ui::marks::InputRulesReader;
use crate::api::util::command::{
    HintReader, LuaCommandReader, PlanActionOutcome, PlanFormRow, PlanMenu, UiAction,
};
use crate::background::BackgroundTasks;
use crate::error::PluginError;
use crate::pack::{DiscoveredPackage, Interaction};
use crate::plugin_permissions::{
    MANIFEST_FILE, PluginPermissions, Requested, check_plugin_compatibility, load_plugin_permissions,
};
use crate::runtime::{
    self, ClickFallback, ConfigScope, EndSession, LoadChunk, LoadContext, LuaThread, MoveOutcome,
    MoveRequest, Request, RestoreItem,
};
use agent::prompt::ResolvedPrompts;
use storage::id::ProjectId;

const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);
/// The runtime a host built outside `main`'s gets, which is every test.
/// `main` enters its own multi-thread runtime first, so this one is never
/// built in production.
pub(crate) static HOST_RUNTIME: LazyLock<Runtime> = LazyLock::new(|| {
    Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime for plugin hosts")
});
/// A `#[tokio::test]` runtime is single-threaded and only advances while the
/// test awaits, so a host on it could not wake a sleeping Lua task while the
/// test thread blocks on the host; only a multi-thread runtime is kept.
fn enter_test_runtime() -> Option<EnterGuard<'static>> {
    let on_workers = Handle::try_current()
        .is_ok_and(|handle| handle.runtime_flavor() == RuntimeFlavor::MultiThread);
    (!on_workers).then(|| HOST_RUNTIME.enter())
}

const PACK_STATE_UNAVAILABLE: &str = "could not read package state: plugin host stopped";
const USER_PLUGIN: &str = "user";
pub const SKIPPED_PLUGIN_WARNING: &str = "skipping plugin lua";
/// Tests assert on this exact text, so a wording tweak here updates them too.
pub const PERMISSION_NAME_WARNING: &str = "inherits project's permission rules for the builtin \
     tool of the same name, together with any \"always allow\" you saved";
pub const TRUST_SCOPE_WARNING: &str =
    "trust is only read from the global init.lua; ignoring the trust table in";
pub const INSTRUCTIONS_SCOPE_WARNING: &str =
    "instructions is only read from the global init.lua; ignoring the instructions table in";

/// How far user `init.lua` may reach. `--no-plugins` turns it off, and a
/// project folder nobody vouched for stops at the global file.
///
/// The project variant carries the path instead of a trust verdict, so the only
/// way to build one is a `Some` out of [`TheodoreConfig::gated_path`] and
/// "trusted" cannot disagree with "which file".
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InitFiles {
    Disabled,
    Global,
    GlobalAndProject(PathBuf),
}

impl InitFiles {
    pub fn resolve(config: &TheodoreConfig, no_plugins: bool) -> Self {
        if no_plugins {
            return InitFiles::Disabled;
        }
        match config.gated_path(GatedFile::InitLua) {
            Some(path) => InitFiles::GlobalAndProject(path),
            None => InitFiles::Global,
        }
    }
}

struct BundledPlugin {
    name: &'static str,
    dir: Dir<'static>,
}

/// `lib` is not a default builtin; it exists so plugins can
/// `require()` shared modules across boundaries.
static BUNDLED_PLUGINS: &[BundledPlugin] = &[
    BundledPlugin {
        name: "sessions",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/sessions"),
    },
    BundledPlugin {
        name: "thinking",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/thinking"),
    },
    BundledPlugin {
        name: "index",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/index"),
    },
    BundledPlugin {
        name: "webfetch",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/webfetch"),
    },
    BundledPlugin {
        name: "websearch",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/websearch"),
    },
    BundledPlugin {
        name: "bash",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/bash"),
    },
    BundledPlugin {
        name: "batch",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/batch"),
    },
    BundledPlugin {
        name: "grep",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/grep"),
    },
    BundledPlugin {
        name: "glob",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/glob"),
    },
    BundledPlugin {
        name: "skill",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/skill"),
    },
    BundledPlugin {
        name: "question",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/question"),
    },
    BundledPlugin {
        name: "todo_write",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/todo_write"),
    },
    BundledPlugin {
        name: "read",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/read"),
    },
    BundledPlugin {
        name: "write",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/write"),
    },
    BundledPlugin {
        name: "edit",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/edit"),
    },
    // Below the tools it pre-approves: `memory` allows writes into its own
    // state dir, and a rule can only name a registered tool.
    BundledPlugin {
        name: "memory",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/memory"),
    },
    BundledPlugin {
        name: "task",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/task"),
    },
    BundledPlugin {
        name: "permissions",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/permissions"),
    },
    BundledPlugin {
        name: "code_execution",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/code_execution"),
    },
    BundledPlugin {
        name: "completion",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/completion"),
    },
    BundledPlugin {
        name: "view_image",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/view_image"),
    },
    BundledPlugin {
        name: "lib",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/lib"),
    },
    BundledPlugin {
        name: "list",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/list"),
    },
    BundledPlugin {
        name: "docsearch",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/docsearch"),
    },
    BundledPlugin {
        name: "lazygit",
        dir: include_dir!("$CARGO_MANIFEST_DIR/../plugins/lazygit"),
    },
];

/// Every bundled name, not just the default-enabled ones. An external package
/// sharing an owner name with any of them would let one package's unload tear
/// down the other's registrations.
pub(crate) fn is_bundled(name: &str) -> bool {
    BUNDLED_PLUGINS.iter().any(|p| p.name == name)
}

/// A bundled plugin declares its permissions the same way an external one
/// does. Shipping inside the binary buys no implicit grant, so an unreadable
/// manifest fails the load rather than quietly widening anything, and a newly
/// guarded function stays denied until the plugin asks for it.
fn bundled_permissions(plugin: &BundledPlugin) -> Result<PluginPermissions, PluginError> {
    let fail = |message: String| PluginError::BundledManifest {
        plugin: plugin.name.to_owned(),
        message,
    };
    let source = plugin
        .dir
        .get_file(MANIFEST_FILE)
        .and_then(File::contents_utf8)
        .ok_or_else(|| fail(format!("no {MANIFEST_FILE} next to init.lua")))?;
    toml::from_str::<toml::Value>(source)
        .map(|manifest| Requested::from_manifest(&manifest).granted())
        .map_err(|e| fail(e.to_string()))
}

pub(crate) fn lib_dir() -> &'static Dir<'static> {
    &BUNDLED_PLUGINS
        .iter()
        .find(|p| p.name == "lib")
        .expect("lib plugin bundled")
        .dir
}

pub(crate) fn bundled_source(rel_path: &str) -> Option<&'static str> {
    BUNDLED_PLUGINS
        .iter()
        .find_map(|p| p.dir.get_file(rel_path).and_then(File::contents_utf8))
}

/// A package's entrypoints: every `plugin/*.lua`, sorted by filename so load
/// order is deterministic across machines.
///
/// A repository can commit a symlink, so each entry is resolved and checked to
/// be inside the package before it is read.
fn package_entrypoints(root: &Path) -> Result<Vec<PathBuf>, PluginError> {
    let entrypoint_dir = root.join("plugin");
    let entries = match fs::read_dir(&entrypoint_dir) {
        Ok(entries) => entries,
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(PluginError::Io {
                path: entrypoint_dir,
                source,
            });
        }
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| PluginError::Io {
            path: entrypoint_dir.clone(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("lua") {
            continue;
        }
        let resolved = path.canonicalize().map_err(|e| PluginError::Io {
            path: path.clone(),
            source: e,
        })?;
        if !resolved.starts_with(root) {
            return Err(PluginError::PackageEscape { path });
        }
        if resolved.is_file() {
            let Some(file_name) = path.file_name().map(std::ffi::OsString::from) else {
                continue;
            };
            files.push((file_name, resolved));
        }
    }
    // By file name, not by the resolved path: a package may symlink an entry
    // elsewhere inside itself, and load order must still be the order a user
    // sees in `plugin/`.
    files.sort_by(|(a, _), (b, _)| a.cmp(b));
    Ok(files.into_iter().map(|(_, path)| path).collect())
}

pub struct PluginHost {
    inner: LuaThread,
    plugin_rules: Arc<PluginRuleStore>,
    registry: Arc<ToolRegistry>,
}

impl Drop for PluginHost {
    fn drop(&mut self) {
        let Some(handle) = self.inner.join.take() else {
            return;
        };
        // Start the shutdown first, or the join below waits for all
        // queued bulk work to drain.
        self.begin_shutdown();
        let (done_tx, done_rx) = sync_channel(1);
        std::thread::spawn(move || {
            let _ = done_tx.send(handle.join().is_err());
        });
        match done_rx.recv_timeout(SHUTDOWN_TIMEOUT) {
            Ok(true) => tracing::warn!("lua thread panicked on shutdown"),
            Err(_) => tracing::warn!("lua thread did not stop within timeout, detaching"),
            Ok(false) => {}
        }
    }
}

impl PluginHost {
    /// A TUI host with JIT on, so tests get the whole `theodore.ui` surface.
    pub fn new(registry: Arc<ToolRegistry>) -> Result<Self, PluginError> {
        Self::start(registry, Interaction::Tty, true)
    }

    /// `jit: false` (the `--no-jit` flag) runs plugin Lua on the O1
    /// interpreter with full debug info. Applied at VM creation, so
    /// every chunk gets it, init.lua files included.
    ///
    /// Runs on the current tokio runtime, which `main` enters; a test that
    /// builds a host without one gets [`HOST_RUNTIME`].
    pub fn start(
        registry: Arc<ToolRegistry>,
        interaction: Interaction,
        jit: bool,
    ) -> Result<Self, PluginError> {
        let _runtime = enter_test_runtime();
        let plugin_rules = Arc::new(PluginRuleStore::default());
        let lua = runtime::spawn(
            Arc::clone(&registry),
            interaction,
            jit,
            Arc::clone(&plugin_rules),
        )?;
        Ok(Self {
            inner: lua,
            plugin_rules,
            registry,
        })
    }

    /// One status bar line summing up the wrong key spellings and the keys
    /// bound in normal mode only found since the last take. Each finding is in
    /// the log already.
    pub fn take_key_warning(&self) -> Option<String> {
        self.inner.key_lint.take_summary()
    }

    /// The store that `theodore.api.register_permission_rule` writes into. Hand
    /// it to every [`agent::permissions::PermissionManager`] so plugin
    /// rules apply to all sessions.
    pub fn plugin_rules(&self) -> Arc<PluginRuleStore> {
        Arc::clone(&self.plugin_rules)
    }

    /// Stop the Lua thread from taking new work without joining it, so the
    /// caller can rebuild shared state (like the tool registry) while the
    /// old VM winds down on its own. The flag makes the watchdog abort
    /// in-flight callbacks, `Shutdown` on the priority lane skips ahead of
    /// queued bulk work, and swapping the senders for disconnected ones
    /// makes every later host call fail right at the send; `&mut self`
    /// rules out a call racing the swap. `Drop` still joins the thread.
    pub fn begin_shutdown(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        let _ = self.inner.prio_tx.send(Request::Shutdown);
        self.inner.tx = unbounded_channel().0;
        self.inner.prio_tx = unbounded_channel().0;
    }

    /// Boots the runtime and loads every default bundled plugin into
    /// `registry`. For callers that want the full builtin set without
    /// building a config.
    pub fn with_all_builtins(registry: Arc<ToolRegistry>) -> Result<Self, PluginError> {
        let mut host = Self::new(registry)?;
        host.load_builtins(&PluginsConfig::from_plugins(HashMap::new()))?;
        Ok(host)
    }

    /// `warnings` collects non-fatal startup problems (an incompatible
    /// `plugin.toml` skips that directory's Lua) for the caller to surface.
    pub fn load_init_files(
        &self,
        init_files: InitFiles,
        warnings: &mut Vec<String>,
    ) -> Result<Option<RawConfig>, PluginError> {
        self.load_init_files_from_dir(init_files, storage::paths::config_dir().ok(), warnings)
    }

    fn load_init_files_from_dir(
        &self,
        init_files: InitFiles,
        global_dir: Option<PathBuf>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<RawConfig>, PluginError> {
        if init_files == InitFiles::Disabled {
            return Ok(None);
        }

        let mut merged: Option<RawConfig> = None;

        if let Some(global_dir) = global_dir {
            self.run_init_file(
                &global_dir.join("init.lua"),
                ConfigScope::Global,
                &mut merged,
                warnings,
            )?;
        }
        if let InitFiles::GlobalAndProject(path) = &init_files {
            self.run_init_file(path, ConfigScope::Project, &mut merged, warnings)?;
        }

        Ok(merged)
    }

    fn run_init_file(
        &self,
        path: &Path,
        scope: ConfigScope,
        merged: &mut Option<RawConfig>,
        warnings: &mut Vec<String>,
    ) -> Result<(), PluginError> {
        if !path.is_file() {
            return Ok(());
        }
        let source = fs::read_to_string(path).map_err(|e| PluginError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let plugin_dir = path.parent().map(Path::to_path_buf);
        if let Err(e) = check_plugin_compatibility(scope.label(), plugin_dir.as_deref()) {
            warnings.push(format!("{SKIPPED_PLUGIN_WARNING}: {e}"));
            return Ok(());
        }
        let owner = scope.label().to_owned();
        let global = matches!(scope, ConfigScope::Global);
        if let Some(mut raw) = self.send_config_lua(source, scope, plugin_dir)? {
            // A folder cannot vouch for itself: ACP resolves many
            // client-chosen cwds against the config it read once at startup,
            // so one trusted project's `trust.paths` would reach folders
            // nobody ever trusted. The same holds for `instructions`, which
            // picks what a folder's checkout loads into the model. Stripped
            // rather than rejected, because there is no fallback config at
            // this point and a hard error would brick the folder the user
            // just trusted over an ignored setting.
            if !global {
                if std::mem::take(&mut raw.trust).is_set() {
                    warnings.push(format!("{TRUST_SCOPE_WARNING} {owner}"));
                }
                if std::mem::take(&mut raw.instructions).is_set() {
                    warnings.push(format!("{INSTRUCTIONS_SCOPE_WARNING} {owner}"));
                }
            }
            match merged {
                Some(existing) => existing.merge(raw),
                None => *merged = Some(raw),
            }
        }
        warnings.extend(self.permission_name_warning(&owner));
        Ok(())
    }

    pub fn load_builtins(&mut self, config: &PluginsConfig) -> Result<(), PluginError> {
        let result = self.send_builtin_loads(config);
        // Armed even when a load failed, so a caller that only warns about the
        // error is not left interpreting for the rest of the session.
        let _ = self.inner.tx.send(Request::WarmJit);
        result
    }

    fn send_builtin_loads(&self, config: &PluginsConfig) -> Result<(), PluginError> {
        for (plugin, opts) in &config.opts {
            // An enabled package takes its options when the package itself
            // loads, and an enabled builtin takes them in the loop below.
            if config.packages.contains(plugin) || config.names.contains(plugin) {
                continue;
            }
            // What is left is a name that exists but is not loading: a builtin
            // or a package the config disabled, or one discovery refused. It
            // cannot be a typo, because the config layer validated every
            // `plugins.<name>` key against the same names before this ran. A
            // package used to reach this as an error, which stopped project from
            // starting over options it was already ignoring.
            let keys: Vec<&str> = opts.keys().map(String::as_str).collect();
            tracing::warn!(
                plugin = plugin.as_str(),
                keys = keys.join(", "),
                "nothing named {} is loading; its plugins.{} options are ignored",
                plugin,
                plugin
            );
        }
        if let Some(unknown) = config
            .names
            .iter()
            .find(|name| !BUNDLED_PLUGINS.iter().any(|p| p.name == name.as_str()))
        {
            return Err(PluginError::UnknownPlugin {
                plugin: unknown.clone(),
            });
        }
        // `BUNDLED_PLUGINS` order, not `config.names` order, because a rule can
        // only name a registered tool, so whoever owns a tool loads before
        // whoever pre-approves it. `DEFAULT_BUILTINS` stays alphabetical for
        // the config surface.
        for bundled in BUNDLED_PLUGINS {
            let Some(builtin) = config.names.iter().find(|n| n.as_str() == bundled.name) else {
                continue;
            };
            let dir = &bundled.dir;
            let init = dir
                .get_file("init.lua")
                .and_then(|f| f.contents_utf8())
                .ok_or_else(|| PluginError::Lua {
                    plugin: builtin.clone(),
                    source: mlua::Error::runtime("bundled plugin missing init.lua"),
                })?;
            let permissions = bundled_permissions(bundled)?;
            let name: Arc<str> = Arc::from(builtin.as_str());
            let opts = config
                .opts
                .get(builtin.as_str())
                .cloned()
                .map(Arc::new)
                .unwrap_or_default();
            self.send_load(
                Arc::clone(&name),
                vec![LoadChunk::bundled(name.as_ref(), init)],
                LoadContext {
                    opts,
                    ..LoadContext::plain(None, permissions)
                },
            )?;
        }
        Ok(())
    }

    fn send_load(
        &self,
        name: Arc<str>,
        chunks: Vec<LoadChunk>,
        context: LoadContext,
    ) -> Result<(), PluginError> {
        self.ask(|reply| Request::LoadSource {
            name,
            chunks,
            context,
            reply,
        })?
    }

    /// Option specs declared by loaded plugins via `theodore.api.register_options`,
    /// keyed by plugin name.
    pub fn plugin_options(&self) -> Result<PluginOptionSpecs, PluginError> {
        self.ask(|reply| Request::CollectPluginOptions { reply })
    }

    /// Runs a source as the global `init.lua`.
    ///
    /// The one scope where `theodore.pack.add` may declare packages, so it is its
    /// own method: deriving the privilege from a source name would let any
    /// caller reach it by spelling the name the right way.
    pub fn send_global_init_lua(
        &self,
        source: String,
        plugin_dir: Option<PathBuf>,
    ) -> Result<Option<RawConfig>, PluginError> {
        self.send_config_lua(source, ConfigScope::Global, plugin_dir)
    }

    /// Runs a source as a config chunk named after itself. It gets the
    /// read-only `theodore.pack` table.
    pub fn send_run_init_lua(
        &self,
        source: String,
        source_name: String,
        plugin_dir: Option<PathBuf>,
    ) -> Result<Option<RawConfig>, PluginError> {
        self.send_config_lua(source, ConfigScope::Named(source_name), plugin_dir)
    }

    fn send_config_lua(
        &self,
        source: String,
        scope: ConfigScope,
        plugin_dir: Option<PathBuf>,
    ) -> Result<Option<RawConfig>, PluginError> {
        self.ask(|reply| Request::RunInitLua {
            source,
            scope,
            plugin_dir,
            reply,
        })?
    }

    pub fn unload(&self, plugin: &str) -> Result<(), PluginError> {
        self.ask(|reply| Request::ClearPlugin {
            plugin: Arc::from(plugin),
            reply,
        })
    }

    fn ask<T>(&self, request: impl FnOnce(SyncSender<T>) -> Request) -> Result<T, PluginError> {
        let (reply_tx, reply_rx) = sync_channel(1);
        self.inner
            .tx
            .send(request(reply_tx))
            .map_err(|_| PluginError::HostDead)?;
        reply_rx.recv().map_err(|_| PluginError::HostDead)
    }

    /// Runs a source with every permission granted, for tests and embedders.
    /// Lua arriving from disk must not: it goes through
    /// [`PluginHost::load_builtins`], [`PluginHost::load_packages`] or the
    /// `init.lua` path, each of which derives its grant from a manifest.
    pub fn load_source(&self, name: &str, source: &str) -> Result<(), PluginError> {
        self.load_source_with_opts(name, source, serde_json::Map::new())
    }

    pub fn load_source_with_opts(
        &self,
        name: &str,
        source: &str,
        opts: serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), PluginError> {
        self.send_load(
            Arc::from(name),
            vec![LoadChunk::new(name, source)],
            LoadContext {
                opts: Arc::new(opts),
                ..LoadContext::plain(None, PluginPermissions::trusted())
            },
        )
    }

    pub fn load_source_with_permissions(
        &self,
        name: &str,
        source: &str,
        permissions: PluginPermissions,
    ) -> Result<(), PluginError> {
        self.send_load(
            Arc::from(name),
            vec![LoadChunk::new(name, source)],
            LoadContext::plain(None, permissions),
        )
    }

    pub fn load_plugin_file(&self, path: &Path) -> Result<(), PluginError> {
        let source = fs::read_to_string(path).map_err(|e| PluginError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let plugin_dir = path.parent().map(Path::to_path_buf);
        check_plugin_compatibility(USER_PLUGIN, plugin_dir.as_deref())?;
        let permissions = load_plugin_permissions(plugin_dir.as_deref());
        // Test-only path today. Once user plugin dirs exist: derive a real
        // plugin name, since the hardcoded "user" would collide across files,
        // pass the `plugins.<name>` opts through, and teach the
        // unknown-plugin guards about user plugin names.
        self.send_load(
            Arc::from(USER_PLUGIN),
            vec![LoadChunk::new(path.display().to_string(), source)],
            LoadContext::plain(plugin_dir, permissions),
        )
    }

    /// Packages declared by `theodore.pack.add` in `init.lua`.
    ///
    /// Read after the init files have run, which is when the declared set is
    /// complete and before anything is installed.
    pub fn declared_packages(&self) -> Result<Vec<crate::api::pack::Declared>, PluginError> {
        self.ask(|reply| Request::CollectPackages { reply })
    }

    fn run_pack_loader(
        &self,
        declared: crate::api::pack::Declared,
        package: &DiscoveredPackage,
        permissions: PluginPermissions,
        opts: PluginOpts,
    ) -> Result<(), PluginError> {
        check_plugin_compatibility(&package.name, Some(&package.dir))?;
        self.ask(|reply| Request::RunPackLoader {
            declared,
            context: LoadContext {
                plugin_dir: Some(package.dir.clone()),
                permissions,
                opts,
                revision_guard: package.revision_guard.clone(),
                package: true,
            },
            reply,
        })?
    }

    /// Loads one external package directory as a single owner.
    ///
    /// Every `plugin/*.lua` becomes a chunk, and the chunks share one
    /// environment, so what one file registers the next can use. The whole set
    /// commits or none of it does.
    pub fn load_package(
        &self,
        name: &str,
        dir: &Path,
        permissions: PluginPermissions,
        opts: PluginOpts,
    ) -> Result<(), PluginError> {
        self.load_package_with_guard(name, dir, permissions, opts, None)
    }

    fn load_package_with_guard(
        &self,
        name: &str,
        dir: &Path,
        permissions: PluginPermissions,
        opts: PluginOpts,
        revision_guard: Option<Arc<pack::lock::Lock>>,
    ) -> Result<(), PluginError> {
        // Refused here and not only in discovery, because loading an owner
        // drops that owner's existing registrations first. A package named
        // after a bundled plugin would unload the builtin before its own
        // entrypoint ever ran, so every caller has to be gated, not just the
        // one that walks the site directory.
        if is_bundled(name) {
            return Err(PluginError::PackageNameConflict {
                name: name.to_owned(),
                path: dir.to_path_buf(),
            });
        }
        // Resolved once here, so the manifest, the entrypoints, and later
        // `require` calls all agree on one directory even if the path they came
        // from changes underneath us.
        let root = dir.canonicalize().map_err(|e| PluginError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
        // Gated next to the bundled-name refusal and before any chunk is read,
        // so a package that outran this Project registers nothing at all.
        check_plugin_compatibility(name, Some(&root))?;
        let files = package_entrypoints(&root)?;
        if files.is_empty() {
            return Err(PluginError::PackageEmpty {
                name: name.to_owned(),
                path: root,
            });
        }

        let mut chunks = Vec::with_capacity(files.len());
        for path in files {
            let source = fs::read_to_string(&path).map_err(|e| PluginError::Io {
                path: path.clone(),
                source: e,
            })?;
            chunks.push(LoadChunk::new(path.display().to_string(), source));
        }
        self.send_load(
            Arc::from(name),
            chunks,
            LoadContext {
                plugin_dir: Some(root),
                permissions,
                opts,
                revision_guard,
                package: true,
            },
        )
    }

    /// Refuses further `theodore.packadd` calls, and returns anything the queue
    /// still holds.
    ///
    /// One call and not a read followed by a close, because a Lua task can
    /// record an activation between the two and closing would strand it.
    pub fn seal_pack_ops(&self) -> Result<Vec<crate::api::pack::PackOp>, PluginError> {
        self.ask(|reply| Request::SealPackOps { reply })
    }

    /// Takes the package operations Lua recorded, leaving the queue empty.
    ///
    /// Called by the host after the initiating task has exited, which keeps a
    /// load off the thread that requested it.
    fn take_pending_pack_ops(&self) -> Result<Vec<crate::api::pack::PackOp>, PluginError> {
        self.ask(|reply| Request::TakePackOps { reply })
    }

    /// Loads every package that should be loaded now: the `start/` ones, and
    /// the `opt/` ones that `theodore.packadd` named.
    ///
    /// Activation names are collected here rather than acted on inside
    /// `packadd`, because a load waits on a reply from the runtime thread that
    /// `packadd` is called on. They are collected after each round as well as
    /// before the first, so a package that activates another one still has it
    /// loaded in this startup rather than the next.
    pub fn load_packages(
        &self,
        packages: &[DiscoveredPackage],
        config: &PluginsConfig,
    ) -> Vec<String> {
        self.load_declared_packages(packages, &[], config)
    }

    /// The names the plugin registered that project's own permission defaults are
    /// keyed on. Taking such a name is allowed, and a drop-in replacement may
    /// want the builtin's rules, but the user has to be told which rules the
    /// plugin just inherited. One warning lists them all, because the TUI
    /// flashes a single warning and a per-tool one would drop the rest.
    fn permission_name_warning(&self, plugin: &str) -> Option<String> {
        let snapshot = self.registry.iter();
        let names: Vec<String> = snapshot
            .iter()
            .filter(|t| t.source.plugin.as_ref() == plugin)
            .filter(|t| carries_builtin_defaults(t.name()))
            .map(|t| format!("`{}`", t.name()))
            .collect();
        if names.is_empty() {
            return None;
        }
        Some(format!(
            "{plugin}: registered {}, so it {PERMISSION_NAME_WARNING}",
            names.join(", ")
        ))
    }

    /// As `load_packages`, with the declarations that may carry a custom
    /// loader. A package with no matching declaration loads its `plugin/*.lua`.
    pub fn load_declared_packages(
        &self,
        packages: &[DiscoveredPackage],
        declared: &[crate::api::pack::Declared],
        config: &PluginsConfig,
    ) -> Vec<String> {
        let mut warnings = Vec::new();
        let mut loaded: Vec<&str> = Vec::new();
        let mut round: Vec<&DiscoveredPackage> = packages
            .iter()
            .filter(|pkg| pkg.eager && config.packages.iter().any(|n| n == &pkg.name))
            .collect();

        // A `loop` and not `while !round.is_empty()`: with no `start` package
        // installed the first round is empty, and the names `init.lua` already
        // recorded still have to be collected.
        loop {
            for pkg in round.drain(..) {
                let opts = config
                    .opts
                    .get(&pkg.name)
                    .cloned()
                    .map(Arc::new)
                    .unwrap_or_default();
                let permissions = crate::pack::effective_grant(pkg);
                loaded.push(&pkg.name);
                let custom = declared
                    .iter()
                    .find(|declaration| declaration.spec.name == pkg.name)
                    .filter(|declaration| {
                        matches!(declaration.load, crate::api::pack::LoadMode::Custom(_))
                            && matches!(
                                &pkg.origin,
                                crate::pack::Origin::Fetched { src }
                                    if src == &declaration.spec.src
                            )
                    });
                let result = match custom {
                    Some(declaration) => self.run_pack_loader(
                        declaration.clone(),
                        pkg,
                        permissions,
                        opts,
                    ),
                    None => self.load_package_with_guard(
                        &pkg.name,
                        &pkg.dir,
                        permissions,
                        opts,
                        pkg.revision_guard.clone(),
                    ),
                };
                match result {
                    Ok(()) => warnings.extend(self.permission_name_warning(&pkg.name)),
                    Err(e) if e.is_version_floor() => {
                        tracing::warn!(
                            package = %pkg.name,
                            path = %pkg.dir.display(),
                            error = %e,
                            "{SKIPPED_PLUGIN_WARNING}"
                        );
                        warnings.push(format!("{SKIPPED_PLUGIN_WARNING}: {e}"));
                    }
                    Err(e) => {
                        tracing::error!(
                            package = %pkg.name,
                            path = %pkg.dir.display(),
                            error = %e,
                            "failed to load package"
                        );
                        warnings.push(format!("{}: failed to load: {e}", pkg.name));
                    }
                }
            }

            let ops = match self.take_pending_pack_ops() {
                Ok(ops) => ops,
                Err(e) => {
                    warnings.push(format!("could not read package activations: {e}"));
                    break;
                }
            };
            for op in ops {
                let crate::api::pack::PackOp::Activate { name } = op;
                if loaded.contains(&name.as_str()) {
                    continue;
                }
                // Refused rather than loaded when the config disabled it, so
                // `packadd` cannot be a way around `plugins.<name>.enabled`.
                let found = packages
                    .iter()
                    .find(|pkg| pkg.name == name && config.packages.iter().any(|n| n == &pkg.name));
                match found {
                    Some(pkg) => round.push(pkg),
                    None => warnings.push(format!(
                        "packadd {name:?}: no package with that name is installed"
                    )),
                }
            }
            if round.is_empty() {
                break;
            }
        }
        // Nothing drains the queue after this, so `packadd` is closed rather
        // than left accepting names no one will read. Closing returns whatever
        // arrived since the last round, which is reported rather than dropped:
        // that request was going to be honoured a moment earlier.
        match self.seal_pack_ops() {
            Ok(leftover) => {
                for op in leftover {
                    let crate::api::pack::PackOp::Activate { name } = op;
                    warnings.push(format!(
                        "packadd {name:?}: arrived after the packages had loaded"
                    ));
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "could not close the package activation queue");
            }
        }
        warnings
    }

    pub fn event_handle(&self) -> EventHandle {
        EventHandle {
            tx: self.inner.tx.clone(),
            prio_tx: self.inner.prio_tx.clone(),
            moves: self.inner.moves.clone(),
            layered: Arc::clone(&self.inner.layered),
            background: self.inner.background.clone(),
        }
    }

    pub fn command_reader(&self) -> LuaCommandReader {
        self.inner.command_reader.clone()
    }

    pub fn keymap_reader(&self) -> KeymapReader {
        self.inner.keymap_reader.clone()
    }

    pub fn hint_reader(&self) -> HintReader {
        self.inner.hint_reader.clone()
    }

    pub fn input_rules_reader(&self) -> InputRulesReader {
        self.inner.input_rules_reader.clone()
    }

    /// The one receiver of what plugins ask of the UI, for the event loop to
    /// own. `None` once taken. The loop closes it when it stops draining, before
    /// teardown runs `SessionEnd`, so a handler is turned away at the send
    /// instead of parking on a reply that never comes.
    pub fn take_ui_action_rx(&mut self) -> Option<UnboundedReceiver<UiAction>> {
        self.inner.ui_action_rx.take()
    }

    /// Rings when a plugin changes a window or what one shows.
    pub fn ui_waker(&self) -> UiWaker {
        self.inner.ui_waker.clone()
    }
}

#[derive(Clone)]
pub struct EventHandle {
    pub(crate) tx: UnboundedSender<Request>,
    /// User-initiated requests bypass queued bulk work (session restores).
    prio_tx: UnboundedSender<Request>,
    moves: UnboundedSender<MoveRequest>,
    /// Published by the Lua thread and read without touching it: whether
    /// asking a chain can change the answer at all.
    layered: Arc<LayeredTools>,
    background: BackgroundTasks,
}

impl EventHandle {
    pub(crate) fn from_tx(tx: UnboundedSender<Request>) -> Self {
        Self {
            tx,
            prio_tx: unbounded_channel().0,
            moves: unbounded_channel().0,
            layered: Arc::default(),
            background: BackgroundTasks::default(),
        }
    }

    /// Esc in a plugin task's tab. Ends the session as stopped by the user,
    /// so the plugin's pending `:prompt()` returns "stopped by user".
    /// Synchronous on purpose: the registry is a mutex the Lua thread shares,
    /// so a busy Lua thread cannot delay the stop.
    pub fn cancel_plugin_session(&self, id: &str) {
        self.background.stop(id, Cutter::User);
    }

    #[doc(hidden)]
    pub fn disconnected_for_test() -> Self {
        Self::from_tx(unbounded_channel().0)
    }

    /// Whether a plugin is layering either of the plan form slots. False on a
    /// stock install, where the form opens in the frame the plan lands in: a
    /// request loop busy with a `/reload` or a long tool call would otherwise
    /// keep the user waiting for an answer that cannot differ.
    pub fn plan_form_layered(&self) -> bool {
        self.layered.layers_surface(PLAN_FORM_SLOT)
            || self.layered.layers_surface(PLAN_FORM_ACTIONS_SLOT)
    }

    /// Runs the handler behind a plugin row of {session}'s plan form, named
    /// by its position in the menu [`Self::open_plan_form`] built and the
    /// {generation} that menu was published with.
    ///
    /// The receiver answers whether the row's built-in action still runs, and
    /// disconnects when the pick never reached the host, so the caller can
    /// tell the user instead of going quiet.
    pub fn run_plan_action(
        &self,
        session: String,
        generation: u64,
        row: usize,
        path: String,
        parallel: bool,
    ) -> oneshot::Receiver<PlanActionOutcome> {
        let (reply, rx) = oneshot::channel();
        let _ = self.prio_tx.send(Request::RunPlanAction {
            session,
            generation,
            row,
            path,
            parallel,
            reply,
        });
        rx
    }

    /// Asks the `ui.plan_form*` chains what to draw for a draft that just
    /// landed, starting from the {rows} the host proposes. The menu answers
    /// with {request} as its generation. The receiver answers `None` when a
    /// layer took the form over, and disconnects when the host is gone, which
    /// leaves the caller the built-in form.
    pub fn open_plan_form(
        &self,
        path: String,
        session: String,
        request: u64,
        rows: Vec<PlanFormRow>,
    ) -> oneshot::Receiver<Option<PlanMenu>> {
        let (reply, rx) = oneshot::channel();
        let _ = self.prio_tx.send(Request::OpenPlanForm {
            path,
            session,
            request,
            rows,
            reply,
        });
        rx
    }

    /// True when no runtime is draining requests. Production handles stay
    /// connected for the host's lifetime; the disconnected-for-test handle
    /// and a host whose thread has shut down both report true. Callers use
    /// this to skip async side effects (e.g. a restore-complete flip) that
    /// no live consumer would ever observe.
    pub fn is_disconnected(&self) -> bool {
        self.tx.is_closed() && self.prio_tx.is_closed()
    }

    pub fn run_command(&self, plugin: Arc<str>, command: Arc<str>, args: String, depth: u8) {
        let _ = self.prio_tx.send(Request::RunCommand {
            plugin,
            command,
            args,
            depth,
        });
    }

    pub async fn package_context(&self) -> Result<crate::pack::PackContext, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Request::CollectPackageContext { reply: reply_tx })
            .map_err(|_| PACK_STATE_UNAVAILABLE.to_owned())?;
        let (declared, active) = reply_rx
            .await
            .map_err(|_| PACK_STATE_UNAVAILABLE.to_owned())?;
        let installed = crate::pack::installed_names()
            .await
            .ok_or_else(|| "could not read the package lockfile".to_owned())?;

        Ok(crate::pack::PackContext::new(declared, installed, active))
    }

    /// `session` names the session whose prompt is being built, so content
    /// callbacks can tell it apart from the focused tab.
    pub async fn collect_prompt_slots(&self, session: Option<&str>) -> ResolvedPrompts {
        let (tx, rx) = oneshot::channel();
        let _ = self.tx.send(Request::CollectPromptSlots {
            session: session.map(str::to_owned),
            reply: tx,
        });
        rx.await.unwrap_or_default()
    }

    pub fn request_restore(&self, item: RestoreItem, event_tx: agent::EventSender) {
        let _ = self.tx.send(Request::RestoreToolAsync { item, event_tx });
    }

    /// `row` is the 1-based line in the tool's live buffer, 0 for clicks
    /// outside it (header line etc.).
    pub fn request_click(&self, tool_use_id: String, row: usize) {
        let _ = self.tx.send(Request::ClickTool {
            tool_use_id,
            row,
            fallback: None,
        });
    }

    /// Like [`Self::request_click`], but when the runtime no longer holds
    /// a live or warm handle for the tool it restores from `item` (whose
    /// `clicks` must already include `row`) and emits fresh snapshots on
    /// `event_tx`. Callers need no knowledge of the runtime's warm cache.
    pub fn request_click_with_fallback(
        &self,
        tool_use_id: String,
        row: usize,
        item: RestoreItem,
        event_tx: agent::EventSender,
    ) {
        let _ = self.tx.send(Request::ClickTool {
            tool_use_id,
            row,
            fallback: Some(Box::new(ClickFallback { item, event_tx })),
        });
    }

    /// Asks the call to move to the background. The answer arrives once its
    /// `ctx:on_background` hook ran.
    pub fn request_background(&self, tool_use_id: String) -> oneshot::Receiver<MoveOutcome> {
        let (request, rx) = MoveRequest::by_user(tool_use_id);
        let _ = self.moves.send(request);
        rx
    }

    pub fn send_restore_complete(&self, flag: Arc<AtomicBool>) {
        let _ = self.tx.send(Request::RestoreComplete { flag });
    }

    /// Blocks until every restore item queued so far has finished; restores
    /// run as spawned tasks, and the `RestoreComplete` flag flips only once
    /// the whole batch has landed, projectng it the batch barrier.
    #[doc(hidden)]
    pub fn wait_restore_complete_for_test(&self) {
        const DEADLINE: Duration = Duration::from_secs(30);
        let flag = Arc::new(AtomicBool::new(true));
        self.send_restore_complete(Arc::clone(&flag));
        let start = std::time::Instant::now();
        while flag.load(Ordering::Relaxed) {
            assert!(start.elapsed() < DEADLINE, "restore batch never completed");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The one way host code fires an event, so every field it sends is one
    /// [`HostEventKind::fields`](crate::agent_autocmd::HostEventKind::fields)
    /// classifies. {session_id} is the session the event is about.
    pub fn fire(&self, session_id: Option<&dyn Display>, event: HostEvent<'_>) {
        let _ = self.tx.send(Request::FireAutocmd {
            event: event.name().to_owned(),
            data: event.payload(session_id),
            message: event.lua_message().cloned(),
        });
    }

    /// Headless drivers install their own provider so `theodore.session.read` has
    /// something to answer with instead of "no interactive UI attached". The UI
    /// leaves the slot empty and answers through its event loop, which owns the
    /// live session runtimes.
    pub fn install_session_snapshot(&self, provider: crate::api::session::SessionSnapshotFn) {
        let _ = self.tx.send(Request::InstallSessionSnapshot { provider });
    }

    /// Queue the kill of session-owned jobs and the `SessionEnd` dispatch,
    /// then return. Call from every session-end path so a Lua monitor can
    /// stay a plugin. A caller that must not outrun the handlers wants
    /// [`Self::end_sessions`].
    ///
    /// Nothing waits here, so handlers get no deadline and the UI is still
    /// there to answer them.
    pub fn end_session(&self, session: ProjectId, reason: SessionEndReason) {
        let _ = self.tx.send(Request::EndSession(EndSession {
            session,
            reason,
            wait: None,
        }));
    }

    /// [`Self::end_session`] for process exit and an ACP session close: wait
    /// until the handlers ran and the jobs were reaped, so the `Shutdown`
    /// that follows on the priority lane cannot skip ahead of them.
    ///
    /// Every session is queued first and the deadline is shared, so quitting
    /// with many tabs open costs one `SHUTDOWN_TIMEOUT`, not one per tab.
    pub async fn end_sessions(
        &self,
        sessions: impl IntoIterator<Item = ProjectId>,
        reason: SessionEndReason,
    ) {
        let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
        let waits: Vec<_> = sessions
            .into_iter()
            .filter_map(|session| {
                Some((session, self.send_end_session(session, reason, deadline)?))
            })
            .collect();
        for (session, reply_rx) in waits {
            if !matches!(timeout_at(deadline.into(), reply_rx).await, Ok(Ok(()))) {
                tracing::warn!(
                    session = %session,
                    "SessionEnd did not finish within timeout, continuing teardown"
                );
            }
        }
    }

    fn send_end_session(
        &self,
        session: ProjectId,
        reason: SessionEndReason,
        deadline: Instant,
    ) -> Option<oneshot::Receiver<()>> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(Request::EndSession(EndSession {
                session,
                reason,
                wait: Some((deadline, reply_tx)),
            }))
            .ok()?;
        Some(reply_rx)
    }

    /// Whether the keystroke reached the Lua thread's queue. `false` says the
    /// host is gone, which the caller answers by running the built-in binding
    /// for the key in the same keystroke.
    pub fn run_keybind_callback(&self, ticket: KeybindTicket) -> bool {
        self.prio_tx
            .send(Request::RunKeybindCallback { ticket })
            .is_ok()
    }
}
