//! Global package declarations and read-only package state.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lua_macro::{lua_fn, lua_table};
use pack::Spec;
use pack::lockfile::Lockfile;
use pack::manager::Manager;
use mlua::{Lua, MultiValue, RegistryKey, Result as LuaResult, Table, Value as LuaValue};
use tokio::task::spawn_blocking;

use crate::api::util::convert::reject_unknown_fields;
use crate::api::util::pair::{Pair, err_pair};

/// What `pack.add` and `packadd` refuse once startup has loaded the declared
/// set: nothing reads either list again, so a late call has to say so rather
/// than record something that will never happen.
const AFTER_LOAD: &str = "packages have already been loaded";
/// A name is one package. Two sources under it are a mistake in `init.lua`,
/// not a preference to resolve silently.
const ALREADY_DECLARED: &str = "is already declared";
const LOCKFILE_UNREADABLE_ERR: &str = "pack.get: pack lockfile is unreadable";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadMode {
    Eager,
    Dormant,
    Custom(Arc<RegistryKey>),
}

impl LoadMode {
    /// Whether the package loads at startup. `load = false` keeps it installed
    /// but dormant until `theodore.packadd` names it.
    ///
    /// Matched exhaustively so a new mode has to state which side it is on
    /// rather than silently defaulting to loading downloaded code.
    pub fn is_eager(&self) -> bool {
        match self {
            Self::Eager | Self::Custom(_) => true,
            Self::Dormant => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Declared {
    pub spec: Spec,
    pub load: LoadMode,
    pub confirm: bool,
    pub data: Option<Arc<RegistryKey>>,
}

#[derive(Debug, Default, Clone)]
pub struct PackDeclarations {
    pub specs: Vec<Declared>,
    pub active: BTreeSet<String>,
    pub pending: Vec<PackOp>,
    pub drained: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackOp {
    Activate { name: String },
}

fn finish(spec: Spec) -> LuaResult<Spec> {
    if pack::git::http_source_has_userinfo(&spec.src) {
        let source = crate::pack::sanitize_message(&pack::git::redact(&spec.src));
        return Err(mlua::Error::runtime(format!(
            "pack.add: source {source:?} contains HTTP credentials; use a Git credential helper instead"
        )));
    }
    if !pack::name_is_safe(&spec.name) {
        let source = crate::pack::sanitize_message(&pack::git::redact(&spec.src));
        return Err(mlua::Error::runtime(format!(
            "pack.add: {:?} is not a usable package name for {source:?}; set 'name' explicitly",
            spec.name
        )));
    }
    if crate::loader::is_bundled(&spec.name) {
        return Err(mlua::Error::runtime(format!(
            "pack.add: {:?} is the name of a builtin plugin; set 'name' to something else",
            spec.name
        )));
    }
    Ok(spec)
}

fn parse_spec(lua: &Lua, value: LuaValue) -> LuaResult<(Spec, Option<Arc<RegistryKey>>)> {
    let table = match value {
        LuaValue::String(source) => {
            return finish(Spec::new(source.to_str()?.to_owned())).map(|spec| (spec, None));
        }
        LuaValue::Table(table) => table,
        other => {
            return Err(mlua::Error::runtime(format!(
                "pack.add: each spec must be a string or a table, got {}",
                other.type_name()
            )));
        }
    };
    reject_unknown_fields(&table, &["src", "name", "version", "data"], "pack.add spec")?;

    let source = match table.get::<LuaValue>("src")? {
        LuaValue::String(source) => source.to_str()?.to_owned(),
        LuaValue::Nil => return Err(mlua::Error::runtime("pack.add: spec is missing 'src'")),
        other => {
            return Err(mlua::Error::runtime(format!(
                "pack.add: 'src' must be a string, got {}",
                other.type_name()
            )));
        }
    };
    if source.trim().is_empty() {
        return Err(mlua::Error::runtime("pack.add: 'src' must not be empty"));
    }

    let mut spec = Spec::new(source);
    match table.get::<LuaValue>("name")? {
        LuaValue::Nil => {}
        LuaValue::String(name) => {
            let name = name.to_str()?.to_owned();
            if name.is_empty() {
                return Err(mlua::Error::runtime("pack.add: 'name' must not be empty"));
            }
            spec = spec.with_name(name);
        }
        other => {
            return Err(mlua::Error::runtime(format!(
                "pack.add: 'name' must be a string, got {}",
                other.type_name()
            )));
        }
    }
    match table.get::<LuaValue>("version")? {
        LuaValue::Nil => {}
        LuaValue::String(version) => {
            let version = version.to_str()?.to_owned();
            if version.trim().is_empty() {
                return Err(mlua::Error::runtime(
                    "pack.add: 'version' must not be empty",
                ));
            }
            spec = spec.with_version(version);
        }
        other => {
            return Err(mlua::Error::runtime(format!(
                "pack.add: 'version' must be a string, got {}",
                other.type_name()
            )));
        }
    }
    let data = match table.get::<LuaValue>("data")? {
        LuaValue::Nil => None,
        value => Some(Arc::new(lua.create_registry_value(value)?)),
    };
    finish(spec).map(|spec| (spec, data))
}

/// Declare global packages after the global `init.lua` finishes.
///
/// @param specs table Sources or tables with `src`, `name`, `version`, and `data`.
/// @param opts table? `confirm` controls source confirmation. `load` is a
///   boolean or a custom loader function.
/// @example
/// theodore.pack.add({
///   { src = "https://github.com/user/project-goal", version = "main" },
/// })
#[lua_fn]
fn add(lua: &Lua, specs: Table, opts: Option<Table>) -> LuaResult<()> {
    let unavailable = || mlua::Error::runtime("pack.add: not available here");
    if lua.app_data_ref::<PackDeclarations>().is_none() {
        return Err(unavailable());
    }
    let (load, confirm) = parse_options(lua, opts)?;
    let mut parsed = Vec::new();
    for entry in specs.sequence_values::<LuaValue>() {
        let (spec, data) = parse_spec(lua, entry?)?;
        parsed.push(Declared {
            spec,
            load: load.clone(),
            confirm,
            data,
        });
    }

    let mut declarations = lua
        .app_data_mut::<PackDeclarations>()
        .ok_or_else(unavailable)?;
    if declarations.drained {
        return Err(mlua::Error::runtime(format!("pack.add: {AFTER_LOAD}")));
    }
    for declared in parsed {
        let existing = declarations
            .specs
            .iter()
            .find(|existing| existing.spec.name == declared.spec.name);
        match existing {
            Some(existing) if existing.spec != declared.spec => {
                let source =
                    crate::pack::sanitize_message(&pack::git::redact(&existing.spec.src));
                return Err(mlua::Error::runtime(format!(
                    "pack.add: {:?} {ALREADY_DECLARED} for {source:?}",
                    declared.spec.name
                )));
            }
            Some(_) => {}
            None => declarations.specs.push(declared),
        }
    }
    Ok(())
}

fn parse_options(lua: &Lua, opts: Option<Table>) -> LuaResult<(LoadMode, bool)> {
    let Some(opts) = opts else {
        return Ok((LoadMode::Eager, true));
    };
    reject_unknown_fields(&opts, &["confirm", "load"], "pack.add")?;
    let confirm = match opts.get::<LuaValue>("confirm")? {
        LuaValue::Nil => true,
        LuaValue::Boolean(confirm) => confirm,
        other => {
            return Err(mlua::Error::runtime(format!(
                "pack.add: 'confirm' must be a boolean, got {}",
                other.type_name()
            )));
        }
    };
    let load = match opts.get::<LuaValue>("load")? {
        LuaValue::Nil | LuaValue::Boolean(true) => LoadMode::Eager,
        LuaValue::Boolean(false) => LoadMode::Dormant,
        LuaValue::Function(function) => {
            LoadMode::Custom(Arc::new(lua.create_registry_value(function)?))
        }
        other => {
            return Err(mlua::Error::runtime(format!(
                "pack.add: 'load' must be a boolean or function, got {}",
                other.type_name()
            )));
        }
    };
    Ok((load, confirm))
}

fn enqueue(lua: &Lua, name: String) -> LuaResult<()> {
    if !pack::name_is_safe(&name) {
        return Err(mlua::Error::runtime(format!(
            "pack: {name:?} is not a usable package name"
        )));
    }
    let mut declarations = lua
        .app_data_mut::<PackDeclarations>()
        .ok_or_else(|| mlua::Error::runtime("pack: not available here"))?;
    if declarations.drained {
        return Err(mlua::Error::runtime(format!("theodore.packadd: {AFTER_LOAD}")));
    }
    let operation = PackOp::Activate { name };
    if !declarations.pending.contains(&operation) {
        declarations.pending.push(operation);
    }
    Ok(())
}

/// Load an installed package that is not active.
///
/// @param name string Package name.
#[lua_fn]
fn packadd(lua: &Lua, name: String) -> LuaResult<()> {
    enqueue(lua, name)
}

pub(crate) fn add_packadd(lua: &Lua, theodore: &Table) -> LuaResult<()> {
    theodore.set("packadd", lua.create_function(packadd)?)
}

/// Get package state without changing the installed set.
///
/// Reading the lockfile yields, so this cannot run in a callback that must
/// not yield, like a `table.sort` comparator or a metamethod.
///
/// @param names table? Package names. Omit for all managed packages.
/// @param opts table? Reserved. Omit it.
/// @return (table?, string?) Package records with `spec`, `path`, `rev`, and
///   `active`, or nil plus an error when the pack lockfile cannot be read.
#[lua_fn]
async fn get(lua: Lua, names: Option<Table>, opts: Option<Table>) -> LuaResult<Pair<Table>> {
    if let Some(opts) = opts {
        reject_unknown_fields(&opts, &[], "pack.get")?;
    }
    let requested: Option<Vec<String>> = names
        .map(|table| table.sequence_values::<String>().collect())
        .transpose()?;
    let declarations = lua
        .app_data_ref::<PackDeclarations>()
        .ok_or_else(|| mlua::Error::runtime("pack.get: not available here"))?
        .clone();
    let Some((lock, paths)) = spawn_blocking(read_recorded)
        .await
        .map_err(mlua::Error::external)?
    else {
        return Ok(err_pair(LOCKFILE_UNREADABLE_ERR));
    };
    let packages = package_state_table(&lua, requested, &declarations, &lock, &paths)?;
    Ok((Some(packages), None))
}

/// The lockfile and where each package it records is on disk, read as one
/// blocking job so the Lua thread yields instead of waiting on the disk.
fn read_recorded() -> Option<(Lockfile, HashMap<String, PathBuf>)> {
    let lock = crate::pack::read_lockfile(crate::pack::lockfile_path().as_deref())?;
    let paths = recorded_paths(&lock, crate::pack::site_dir().ok().as_deref());
    Some((lock, paths))
}

fn recorded_paths(lock: &Lockfile, site: Option<&Path>) -> HashMap<String, PathBuf> {
    let Some(site) = site else {
        return HashMap::new();
    };
    let manager = Manager::new(site);
    lock.install_order()
        .filter_map(|name| Some((name.to_owned(), manager.resolve(lock, name)?)))
        .collect()
}

fn package_state_table(
    lua: &Lua,
    requested: Option<Vec<String>>,
    declarations: &PackDeclarations,
    lock: &Lockfile,
    paths: &HashMap<String, PathBuf>,
) -> LuaResult<Table> {
    let names = requested.unwrap_or_else(|| {
        let mut names: Vec<String> = declarations
            .specs
            .iter()
            .map(|declared| declared.spec.name.clone())
            .collect();
        let extras: Vec<String> = lock
            .install_order()
            .filter(|name| !names.iter().any(|known| known == *name))
            .map(str::to_owned)
            .collect();
        names.extend(extras);
        names
    });
    let result = lua.create_table()?;
    for (index, name) in names.into_iter().enumerate() {
        let declared = declarations
            .specs
            .iter()
            .find(|declared| declared.spec.name == name);
        let locked = lock
            .get(&name)
            .filter(|entry| declared.is_none_or(|declared| declared.spec.src == entry.src));
        if declared.is_none() && locked.is_none() {
            return Err(mlua::Error::runtime(format!(
                "pack.get: package {name:?} is not installed"
            )));
        }
        let fallback;
        let spec = match declared {
            Some(declared) => &declared.spec,
            None => {
                let entry = locked.expect("checked above");
                fallback = Spec::new(entry.src.clone()).with_name(name.clone());
                &fallback
            }
        };
        let item = lua.create_table()?;
        item.set(
            "spec",
            spec_to_lua(
                lua,
                spec,
                declared.and_then(|declared| declared.data.as_ref()),
            )?,
        )?;
        item.set(
            "path",
            locked
                .and_then(|_| paths.get(&name))
                .map(|path| path.display().to_string()),
        )?;
        item.set("rev", locked.map(|entry| entry.rev.as_str()))?;
        item.set("active", declarations.active.contains(&name))?;
        result.set(index + 1, item)?;
    }
    Ok(result)
}

pub(crate) fn spec_to_lua(
    lua: &Lua,
    spec: &Spec,
    data: Option<&Arc<RegistryKey>>,
) -> LuaResult<Table> {
    let table = lua.create_table()?;
    table.set("src", pack::git::redact(&spec.src))?;
    table.set("name", spec.name.as_str())?;
    if let Some(version) = &spec.version {
        table.set("version", version.as_str())?;
    }
    if let Some(data) = data {
        table.set("data", lua.registry_value::<LuaValue>(data.as_ref())?)?;
    }
    Ok(table)
}

pub(crate) fn create_pack_read_table(lua: &Lua) -> LuaResult<Table> {
    let table = lua.create_table()?;
    table.set(
        "add",
        lua.create_function(|_, _: MultiValue| -> LuaResult<()> {
            Err(mlua::Error::runtime(
                "theodore.pack.add is only available in the global init.lua",
            ))
        })?,
    )?;
    table.set(
        "get",
        lua.create_async_function(|lua, (names, opts): (Option<Table>, Option<Table>)| {
            get(lua, names, opts)
        })?,
    )?;
    Ok(table)
}

lua_table! {
    /// Declare global packages and inspect package state.
    ///
    /// `add` is available only in the global `init.lua`. `get` is read-only
    /// and is available in project config and packages.
    "theodore.pack" => pub(crate) fn create_pack_table(), DOCS [
        add, get,
    ]
}
