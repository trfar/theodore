use std::io;
use std::path::Path;
use std::sync::Arc;

use config::{host_allowed, is_valid_host_pattern};
use mlua::{Error as LuaError, Function, IntoLuaMulti, Lua, Result as LuaResult};
use semver::Version;
use tracing::warn;

use crate::error::PluginError;

pub use config::Permission;

pub(crate) const MANIFEST_FILE: &str = "plugin.toml";
pub(crate) const NET_HOSTS_KEY: &str = "net_hosts";
const MIN_PROJECT_VERSION: &str = "min_project_version";
const PERMISSION_DENIED: &str = "permission denied";
pub(crate) const OUTSIDE_CEILING: &str =
    "is not in the capability of the action this code runs for";
pub(crate) const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");
/// What sending a chat message takes. Enter sends the text in the chat input,
/// so writing that text takes it too.
pub const SENDS_PROMPT: &[Permission] = &[Permission::Agent, Permission::SessionWrite];

/// The hosts a plugin declared it talks to, or `None` when it declared no
/// list at all.
///
/// The two are different answers, not a list and an empty one: `net = true`
/// with no `net_hosts` predates the allowlist and keeps meaning "any public
/// host", while a list present means exactly those hosts. Shared because every
/// `theodore.net` call in one plugin reads the same list.
pub type NetHosts = Option<Arc<[String]>>;

/// Where a plugin is allowed to send bytes, as one answer rather than two
/// lists that a call site could consult one of.
#[derive(Clone, Debug, Default)]
pub struct NetEgress {
    declared: NetHosts,
}

impl NetEgress {
    pub fn new(declared: NetHosts) -> Self {
        Self { declared }
    }

    /// The raw manifest list. `allows` reads a missing list as "any host",
    /// and some callers need to treat it as "no host" instead.
    pub(crate) fn declared(&self) -> &NetHosts {
        &self.declared
    }

    /// Whether this plugin may reach `host:port`: its manifest says so.
    pub(crate) fn allows(&self, host: &str, port: u16) -> bool {
        let Some(declared) = &self.declared else {
            return true;
        };
        host_allowed(host, port, declared)
    }

    /// What {other} reaches that this egress does not. Hosts compare as plain
    /// text, so `*.example.com` does not cover `api.example.com`. That can only
    /// refuse too much.
    fn uncovered(&self, other: &Self) -> Option<Missing> {
        match (&self.declared, &other.declared) {
            (None, _) => None,
            (Some(_), None) => Some(Missing::Hosts),
            (Some(mine), Some(theirs)) => theirs
                .iter()
                .all(|host| mine.contains(host))
                .then_some(())
                .map_or(Some(Missing::Hosts), |_| None),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PluginPermissions {
    allowed: [bool; Permission::COUNT],
    net_hosts: NetHosts,
    /// The plugin whose `project` global holds these grants, which a
    /// [`Ceiling`] is matched against. `None` for grants no global holds yet.
    owner: Option<Arc<str>>,
}

impl PluginPermissions {
    pub fn trusted() -> Self {
        Self {
            allowed: [true; Permission::COUNT],
            net_hosts: None,
            owner: None,
        }
    }

    pub fn denied() -> Self {
        Self {
            allowed: [false; Permission::COUNT],
            net_hosts: None,
            owner: None,
        }
    }

    /// These grants as {plugin}'s, so the [`Ceiling`] of an action {plugin}
    /// owns applies to them.
    pub(crate) fn owned_by(mut self, plugin: Arc<str>) -> Self {
        self.owner = Some(plugin);
        self
    }

    pub fn owner(&self) -> Option<&str> {
        self.owner.as_deref()
    }

    pub fn net_hosts(&self) -> NetHosts {
        self.net_hosts.clone()
    }

    pub fn set_net_hosts(&mut self, hosts: NetHosts) {
        self.net_hosts = hosts;
    }

    /// Builds a set from the names an approval records.
    ///
    /// A name this build does not know is ignored rather than treated as a
    /// grant, so an approval file written by a newer project cannot widen what an
    /// older one allows.
    pub fn from_approved<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut out = Self::denied();
        for name in names {
            if let Some(perm) = Permission::from_key(name) {
                out.set(perm, true);
            }
        }
        out
    }

    pub fn is_allowed(&self, perm: Permission) -> bool {
        self.allowed[perm as usize]
    }

    pub fn lacking(&self) -> impl Iterator<Item = Permission> + '_ {
        Permission::ALL
            .iter()
            .copied()
            .filter(|&perm| !self.is_allowed(perm))
    }

    pub fn from_manifest(manifest: &toml::Value) -> Self {
        let perms = manifest.get("permissions");
        let mut allowed = [true; Permission::COUNT];
        for &perm in Permission::ALL {
            allowed[perm as usize] = perms
                .and_then(|p| p.get(perm.manifest_key()))
                .and_then(toml::Value::as_bool)
                .unwrap_or(true);
        }
        Self {
            allowed,
            net_hosts: net_hosts_from_manifest(manifest),
            owner: None,
        }
    }

    pub fn set(&mut self, perm: Permission, value: bool) {
        self.allowed[perm as usize] = value;
    }

    /// The first of {needed} this set lacks, in the order the guard lists them.
    pub(crate) fn first_denied(&self, needed: &[Permission]) -> Option<Permission> {
        needed.iter().copied().find(|&perm| !self.is_allowed(perm))
    }

    /// The grants both this and {other} hold, with this set's hosts and owner.
    pub(crate) fn intersect(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for &perm in Permission::ALL {
            out.set(perm, self.is_allowed(perm) && other.is_allowed(perm));
        }
        out
    }

    /// This grant as far as the code running now may use it, see [`Ceiling`].
    pub(crate) fn now(&self, lua: &Lua) -> Self {
        match lua.app_data_ref::<Ceiling>() {
            Some(ceiling) if ceiling.binds(self.owner()) => self.intersect(&ceiling.0),
            _ => self.clone(),
        }
    }

    /// A function that needs every permission in {needed}. Without one of
    /// them it is replaced by a stub naming the first one missing, and with
    /// them all it still asks the [`Ceiling`] at every call.
    pub fn guard<F, A, R>(&self, needed: &[Permission], lua: &Lua, f: F) -> LuaResult<Function>
    where
        F: Fn(&Lua, A) -> LuaResult<R> + Send + 'static,
        A: mlua::FromLuaMulti,
        R: IntoLuaMulti,
    {
        match self.first_denied(needed) {
            None => {
                let owner = self.owner.clone();
                let needed: Box<[Permission]> = needed.into();
                lua.create_function(move |lua, args| {
                    check_ceiling(lua, owner.as_deref(), &needed)?;
                    f(lua, args)
                })
            }
            Some(perm) => denied_stub(lua, perm),
        }
    }

    pub fn guard_async<F, Fut, A, R>(
        &self,
        needed: &[Permission],
        lua: &Lua,
        f: F,
    ) -> LuaResult<Function>
    where
        F: Fn(Lua, A) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = LuaResult<R>> + Send + 'static,
        A: mlua::FromLuaMulti,
        R: IntoLuaMulti,
    {
        match self.first_denied(needed) {
            None => {
                let owner = self.owner.clone();
                let needed: Box<[Permission]> = needed.into();
                lua.create_async_function(move |lua, args| {
                    let call =
                        check_ceiling(&lua, owner.as_deref(), &needed).map(|()| f(lua, args));
                    async move { call?.await }
                })
            }
            Some(perm) => denied_stub(lua, perm),
        }
    }
}

/// A plugin's grant plus the egress `theodore.net` checks, provider origins and all.
///
/// Build it once per `project` global and clone it from there. The egress learns
/// about each provider as the plugin registers it, so a command has to carry
/// this very value. A fresh one would know none of them and let through the
/// borrowing it is meant to catch.
#[derive(Clone, Debug)]
pub struct PluginReach {
    permissions: PluginPermissions,
    egress: NetEgress,
}

impl PluginReach {
    pub fn new(permissions: PluginPermissions) -> Self {
        let egress = NetEgress::new(permissions.net_hosts());
        Self {
            permissions,
            egress,
        }
    }

    pub fn is_allowed(&self, perm: Permission) -> bool {
        self.permissions.is_allowed(perm)
    }

    /// The plugin this reach is, `None` for one that no `project` global holds.
    pub fn owner(&self) -> Option<&Arc<str>> {
        self.permissions.owner.as_ref()
    }

    /// See [`PluginPermissions::owned_by`].
    pub fn owned_by(&self, plugin: Arc<str>) -> Self {
        Self {
            permissions: self.permissions.clone().owned_by(plugin),
            egress: self.egress.clone(),
        }
    }

    pub(crate) fn permissions(&self) -> &PluginPermissions {
        &self.permissions
    }

    pub(crate) fn egress(&self) -> &NetEgress {
        &self.egress
    }

    /// This reach as far as the code running now may use it, see [`Ceiling`].
    pub(crate) fn now(&self, lua: &Lua) -> Self {
        Self {
            permissions: self.permissions.now(lua),
            egress: self.egress.clone(),
        }
    }

    /// The grants both this and {other} hold. The egress and owner are this
    /// reach's, so {other} has to be the same plugin's reach, which shares
    /// that egress.
    pub fn intersect(&self, other: &Self) -> Self {
        Self {
            permissions: self.permissions.intersect(&other.permissions),
            egress: self.egress.clone(),
        }
    }

    /// This reach cut down to {perms}, the part of it an owner says a caller
    /// has to match. The egress stays, so a `net` among them is still
    /// weighed host by host.
    pub(crate) fn only(&self, perms: &[Permission]) -> Self {
        let mut permissions = self.permissions.clone();
        for &perm in Permission::ALL {
            permissions.set(perm, perms.contains(&perm));
        }
        Self {
            permissions,
            egress: self.egress.clone(),
        }
    }

    /// Asked when one plugin runs another's command. The handler runs with
    /// {needed}, so a caller that falls short anywhere could borrow that reach
    /// and pick the arguments.
    ///
    /// A caller with `run` skips the egress check. Any process it starts can
    /// reach any host anyway, so comparing addresses would only refuse.
    pub fn first_missing(&self, needed: &Self) -> Option<Missing> {
        if let Some(perm) = Permission::ALL
            .iter()
            .copied()
            .find(|&perm| needed.is_allowed(perm) && !self.is_allowed(perm))
        {
            return Some(Missing::Permission(perm));
        }
        if !needed.is_allowed(Permission::Net) || self.is_allowed(Permission::Run) {
            return None;
        }
        self.egress.uncovered(&needed.egress)
    }
}

/// Why a plugin may not run something, one variant per fix the author can
/// make, so the message never points at the wrong one.
#[derive(Debug, PartialEq, Eq)]
pub enum Missing {
    Permission(Permission),
    Hosts,
}

impl Missing {
    /// What the plugin lacks, after the name of what it tried to run.
    fn shortfall(&self) -> String {
        match self {
            Self::Permission(perm) => format!("needs '{perm}'"),
            Self::Hosts => format!("reaches hosts this plugin's {NET_HOSTS_KEY} leaves out"),
        }
    }

    fn fix(&self) -> Option<String> {
        let fix = match self {
            Self::Permission(_) => "grant it",
            Self::Hosts => "list them",
        };
        Some(format!("{fix} in {MANIFEST_FILE} next to the plugin file"))
    }

    /// The refusal for {name}, short enough to flash: the name, what is
    /// missing and the fix come first, so a line cut to the screen's width
    /// still says all three.
    pub fn refusal(&self, name: &str) -> String {
        let shortfall = self.shortfall();
        match self.fix() {
            Some(fix) => format!("{name} {shortfall}: {fix}"),
            None => format!("{name} {shortfall}"),
        }
    }
}

/// The one edit that closes a permission gap. Every key is named because a
/// user `init.lua` with no manifest is denied everything, and a bare "denied"
/// does not tell its author that a file is missing, let alone which one.
pub(crate) fn grant_hint(perms: &[Permission]) -> String {
    let keys = perms
        .iter()
        .map(|perm| format!("`{perm} = true`"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("Add {keys} under `[permissions]` in the {MANIFEST_FILE} next to the plugin file")
}

/// What a package's `plugin.toml` asks for.
///
/// Deny by default: an omitted key is *not requested*. That is the opposite of
/// [`PluginPermissions::from_manifest`], which stays permissive for a local
/// `init.lua` the user wrote themselves. The two parsers are separate because
/// the inputs differ in trust, not in shape: a package manifest arrives with
/// downloaded code and must not be able to widen its own access.
///
/// This is a distinct type so an effective grant can never be built by
/// accident from a request alone.
#[derive(Debug, Clone)]
pub struct Requested {
    permissions: PluginPermissions,
}

impl Requested {
    pub fn none() -> Self {
        Self {
            permissions: PluginPermissions::denied(),
        }
    }

    pub fn from_manifest(manifest: &toml::Value) -> Self {
        let perms = manifest.get("permissions");
        let mut allowed = [false; Permission::COUNT];
        for &perm in Permission::ALL {
            allowed[perm as usize] = perms
                .and_then(|p| p.get(perm.manifest_key()))
                .and_then(toml::Value::as_bool)
                .unwrap_or(false);
        }
        Self {
            permissions: PluginPermissions {
                allowed,
                net_hosts: net_hosts_from_manifest(manifest),
                owner: None,
            },
        }
    }

    pub fn is_requested(&self, perm: Permission) -> bool {
        self.permissions.is_allowed(perm)
    }

    /// The hosts the manifest asks to reach, `None` for every host. A request,
    /// like every other name in here, so the approval store is what decides
    /// whether they are granted.
    pub fn net_hosts(&self) -> Option<&[String]> {
        self.permissions.net_hosts.as_deref()
    }

    pub fn names(&self) -> Vec<String> {
        Permission::ALL
            .iter()
            .filter(|permission| self.is_requested(**permission))
            .map(|permission| permission.to_string())
            .collect()
    }

    /// Code whose files nobody fetched gets what it asks for: a package the
    /// user installed by hand, or a plugin bundled into the binary. Only a
    /// package project downloaded has to be intersected with an approval.
    pub fn granted(self) -> PluginPermissions {
        self.permissions
    }

    /// Effective permissions for a managed package: the request and the user's
    /// approval must agree.
    ///
    /// The host list comes from the request alone. It is a narrowing the
    /// package wrote about itself, and the approval it needs is the decision to
    /// load the package at all, which the caller has already made by the time
    /// the two are intersected.
    pub fn intersect(&self, approved: &PluginPermissions) -> PluginPermissions {
        let mut out = PluginPermissions::denied();
        for &perm in Permission::ALL {
            out.set(
                perm,
                self.permissions.is_allowed(perm) && approved.is_allowed(perm),
            );
        }
        out.set_net_hosts(self.permissions.net_hosts());
        out
    }
}

/// `[permissions] net_hosts = ["api.example.com", "*.example.com"]`.
///
/// An absent key is `None` and not an empty list: see [`NetHosts`]. Entries
/// that are not strings are dropped, since a manifest cannot be trusted to be
/// well formed and a malformed entry must not widen the list it appears in.
fn net_hosts_from_manifest(manifest: &toml::Value) -> NetHosts {
    let hosts = manifest
        .get("permissions")?
        .get(NET_HOSTS_KEY)?
        .as_array()?
        .iter()
        .filter_map(|host| host.as_str().map(str::to_owned))
        .collect::<Vec<_>>();
    Some(hosts.into())
}

/// A typo in `net_hosts` grants nothing. Without this warning the author only
/// sees a blocked request later, with no hint that the list itself was wrong.
pub(crate) fn warn_invalid_net_hosts(plugin: &str, hosts: &NetHosts) {
    let entries = hosts.as_deref().unwrap_or_default();
    for entry in entries.iter().filter(|entry| !is_valid_host_pattern(entry)) {
        warn!(plugin, entry, "ignoring unparseable net_hosts entry");
    }
}

/// Reads a package's requested permissions.
///
/// Only an absent manifest means "requests nothing". A manifest that exists but
/// cannot be read or parsed is an error, because silently treating it as empty
/// would load the package and then fail every guarded call it makes, which
/// reports the typo as a permission problem instead of a syntax one.
pub(crate) fn load_requested_permissions(
    plugin_dir: &Path,
) -> Result<Requested, crate::error::PluginError> {
    let manifest_path = plugin_dir.join(MANIFEST_FILE);
    let content = match std::fs::read_to_string(&manifest_path) {
        Ok(content) => content,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Requested::none()),
        Err(source) => {
            return Err(crate::error::PluginError::Io {
                path: manifest_path,
                source,
            });
        }
    };
    requested_permissions_from_text(&content, &manifest_path)
}

pub(crate) fn requested_permissions_from_text(
    content: &str,
    manifest_path: &Path,
) -> Result<Requested, PluginError> {
    toml::from_str::<toml::Value>(content)
        .map(|value| Requested::from_manifest(&value))
        .map_err(|error| PluginError::PackageManifest {
            path: manifest_path.to_path_buf(),
            message: error.to_string(),
        })
}

fn denied_stub(lua: &Lua, perm: Permission) -> LuaResult<Function> {
    lua.create_function(move |_, _: mlua::MultiValue| -> LuaResult<mlua::Value> {
        Err(denied_error(perm))
    })
}

/// The most the code of one plugin may use while it runs, kept as Lua app
/// data.
///
/// A plugin action runs for its caller with only its price, the owner's
/// grants cut down to the capability it declared. The caller set up what the
/// callback reads, like the chat input, so with the owner's other grants it
/// could steer them. Every guarded call of the owner checks this, and so does
/// the reach a call hands to the UI. The tasks and timers the owner starts
/// meanwhile inherit it. Other plugins' code that runs inside, like an
/// autocmd the callback fires, keeps its own grants: the owner's grants
/// were never theirs to lose.
#[derive(Clone, Debug)]
pub(crate) struct Ceiling(pub(crate) PluginPermissions);

impl Ceiling {
    /// The ceiling up now when it binds {plugin}, which a task {plugin}
    /// starts runs under.
    pub(crate) fn current_for(lua: &Lua, plugin: &str) -> Option<Self> {
        lua.app_data_ref::<Self>()
            .filter(|ceiling| ceiling.binds(Some(plugin)))
            .map(|ceiling| ceiling.clone())
    }

    /// Grants no `project` global holds belong to no plugin, so no ceiling is
    /// theirs, not even one that lost its owner by mistake.
    fn binds(&self, owner: Option<&str>) -> bool {
        owner.is_some() && self.0.owner() == owner
    }
}

fn check_ceiling(lua: &Lua, owner: Option<&str>, needed: &[Permission]) -> LuaResult<()> {
    match lua.app_data_ref::<Ceiling>() {
        Some(ceiling) if ceiling.binds(owner) => match ceiling.0.first_denied(needed) {
            Some(perm) => Err(ceiling_error(perm)),
            None => Ok(()),
        },
        _ => Ok(()),
    }
}

/// `Err` when {granted}, checked outside [`PluginPermissions::guard`], does
/// not hold {perm} for the code running now.
pub(crate) fn require(lua: &Lua, granted: &PluginPermissions, perm: Permission) -> LuaResult<()> {
    if !granted.is_allowed(perm) {
        return Err(denied_error(perm));
    }
    check_ceiling(lua, granted.owner(), &[perm])
}

fn ceiling_error(perm: Permission) -> LuaError {
    let msg = format!("{PERMISSION_DENIED}: '{perm}' {OUTSIDE_CEILING}");
    warn!(permission = %perm, "{msg}");
    LuaError::runtime(msg)
}

pub(crate) fn denied_error(perm: Permission) -> LuaError {
    let msg = format!(
        "{PERMISSION_DENIED}: '{perm}' not granted for this plugin. {}",
        grant_hint(&[perm])
    );
    warn!(permission = %perm, "{msg}");
    LuaError::runtime(msg)
}

pub(crate) fn load_plugin_permissions(plugin_dir: Option<&Path>) -> PluginPermissions {
    load_plugin_manifest(plugin_dir)
        .as_ref()
        .map_or_else(PluginPermissions::denied, PluginPermissions::from_manifest)
}

/// Host-side gate, run before any Lua from `plugin_dir` reaches the runtime.
/// An `Err` means the directory is refused; the startup path turns it into a
/// warning and skips the plugin, so one bad `min_project_version` cannot keep
/// Project from booting.
pub(crate) fn check_plugin_compatibility(
    plugin: &str,
    plugin_dir: Option<&Path>,
) -> Result<(), PluginError> {
    let Some(manifest) = load_plugin_manifest(plugin_dir) else {
        return Ok(());
    };
    let Some(required) = manifest.get(MIN_PROJECT_VERSION) else {
        return Ok(());
    };
    check_minimum_version(plugin, required, RUNTIME_VERSION)
}

fn load_plugin_manifest(plugin_dir: Option<&Path>) -> Option<toml::Value> {
    let dir = plugin_dir?;
    let manifest_path = dir.join(MANIFEST_FILE);
    match std::fs::read_to_string(&manifest_path) {
        Ok(content) => match toml::from_str::<toml::Value>(&content) {
            Ok(manifest) => Some(manifest),
            Err(e) => {
                warn!(
                    path = %manifest_path.display(),
                    error = %e,
                    "invalid {MANIFEST_FILE}, denying all permissions"
                );
                None
            }
        },
        Err(e) => {
            if e.kind() == io::ErrorKind::NotFound {
                warn!(
                    dir = %dir.display(),
                    "no {MANIFEST_FILE} next to plugin; all permissions denied. Create one \
                     (even an empty file) next to it to grant permissions"
                );
            } else {
                warn!(
                    path = %manifest_path.display(),
                    error = %e,
                    "cannot read {MANIFEST_FILE}, denying all permissions"
                );
            }
            None
        }
    }
}

fn check_minimum_version(
    plugin: &str,
    required: &toml::Value,
    running: &str,
) -> Result<(), PluginError> {
    let required = required
        .as_str()
        .ok_or_else(|| PluginError::InvalidMinimumVersionType {
            plugin: plugin.to_owned(),
        })?;
    let required =
        Version::parse(required).map_err(|source| PluginError::InvalidMinimumVersion {
            plugin: plugin.to_owned(),
            version: required.to_owned(),
            source,
        })?;
    let running = Version::parse(running).map_err(|source| PluginError::InvalidRuntimeVersion {
        version: running.to_owned(),
        source,
    })?;
    if required > running {
        return Err(PluginError::ProjectVersionTooOld {
            plugin: plugin.to_owned(),
            required,
            running,
        });
    }
    Ok(())
}
