use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::InstructionBlock;
use crate::command::{git_remote_urls, project_ancestor_dirs};
use crate::prompt::{PromptId, ResolvedPrompts};
use crate::template::Vars;
use config::{InstructionsConfig, project};
use providers::model::Model;

const INSTRUCTION_FILES: &[&str] = &[
    "AGENTS.md",
    "CLAUDE.md",
    ".github/copilot-instructions.md",
    "COPILOT.md",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    "CONVENTIONS.md",
    "GEMINI.md",
    "CODING_AGENT.md",
];

const LOCAL_INSTRUCTION_FILE: &str = "AGENTS.local.md";
const GLOBAL_INSTRUCTION_FILE: &str = "AGENTS.md";

/// Instruction files the model has seen this session. Startup inserts the
/// root files; a subdirectory file is inserted by the dispatcher only once its
/// block lands on an output the model reads, so a cancelled child or an
/// output with no slot for it leaves the file unseen for the next call.
#[derive(Clone, Default)]
pub struct LoadedInstructions(Arc<Mutex<HashSet<PathBuf>>>);

impl LoadedInstructions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn contains(&self, path: &Path) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(path)
    }

    pub fn contains_or_insert(&self, path: PathBuf) -> bool {
        let mut set = self.0.lock().unwrap_or_else(|e| e.into_inner());
        !set.insert(path)
    }
}

/// Instruction files found during one model call, at any nesting depth.
/// Blocks used to ride on each child's text, and a `code_execution` script
/// that filtered that text lost them. Nested calls share the parent's handle
/// instead, and the dispatcher drains it onto the model call's output.
#[derive(Clone, Default)]
pub struct CallInstructions(Arc<Mutex<Vec<InstructionBlock>>>);

impl CallInstructions {
    /// Siblings under one `batch` can find the same file before either is
    /// marked seen, so a path is kept once.
    pub fn record(&self, blocks: Vec<InstructionBlock>) {
        let mut found = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for block in blocks {
            if !found.iter().any(|seen| seen.path == block.path) {
                found.push(block);
            }
        }
    }

    pub fn take(&self) -> Vec<InstructionBlock> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

#[derive(Default)]
pub struct Instructions {
    pub text: String,
    pub loaded: LoadedInstructions,
    /// The resolved file list, fixed for the session's lifetime: resolving
    /// again per subdirectory walk would probe git remotes again.
    pub files: Arc<Vec<String>>,
}

/// Whether `name` is an instruction file under the session's resolved list.
/// Entries match by file name too, so a nested entry like
/// `.github/copilot-instructions.md` also covers a bare
/// `copilot-instructions.md`. The local file always counts: it loads
/// regardless of the list.
pub fn is_instruction_file(files: &[String], name: &str) -> bool {
    name == LOCAL_INSTRUCTION_FILE
        || files
            .iter()
            .any(|f| f == name || Path::new(f).file_name().is_some_and(|n| n == name))
}

/// Plan mode is left out on purpose. It reaches the model as a context update,
/// so toggling it never rewrites the prompt.
pub fn build_system_prompt(
    vars: &Vars,
    instructions: &str,
    slots: &ResolvedPrompts,
    model: &Model,
) -> String {
    let vars = vars.clone().set("{model}", model.spec());
    if slots.has_template(PromptId::System) {
        return slots.render(PromptId::System, &vars, instructions);
    }
    let env = vars.apply("\n\n{environment}");
    let env = format!("{env}\n- Model: {}", model.spec());
    let instructions = format!("{env}{instructions}");
    slots.render(PromptId::System, &vars, &instructions)
}

fn read_unseen(path: &Path, loaded: &LoadedInstructions) -> Option<(PathBuf, String)> {
    let canonical = path.canonicalize().ok()?;
    if loaded.contains(&canonical) {
        return None;
    }
    let content = fs::read_to_string(&canonical).ok()?;
    Some((canonical, content))
}

/// Root files go straight into the system prompt, so reading one is seeing it.
fn read_instruction(path: &Path, loaded: &LoadedInstructions) -> Option<(PathBuf, String)> {
    let (canonical, content) = read_unseen(path, loaded)?;
    loaded.contains_or_insert(canonical.clone());
    Some((canonical, content))
}

pub fn default_instruction_files() -> Vec<String> {
    INSTRUCTION_FILES
        .iter()
        .map(|file| file.to_string())
        .collect()
}

/// The file list that applies in `cwd`: the configured `instructions.files`,
/// narrowed by the first `instructions.overrides` entry matching this
/// checkout, falling back to the built-in list. No `overrides` means the
/// checkout is never probed: the list cannot depend on it.
fn resolve_instruction_files(config: &InstructionsConfig, cwd: &Path) -> Vec<String> {
    if config.overrides.is_empty() {
        return config
            .files
            .clone()
            .unwrap_or_else(default_instruction_files);
    }
    let root = project::project_root(cwd);
    let remotes = if config.needs_remotes() {
        git_remote_urls(&root)
    } else {
        Vec::new()
    };
    config.resolve_files(&root, &remotes, INSTRUCTION_FILES)
}

fn collect_instruction_files(
    cwd: &str,
    global_dir: Option<&Path>,
    loaded: &LoadedInstructions,
    files: &[String],
) -> Vec<(String, String)> {
    let mut out = Vec::new();

    let ancestor_dirs: Vec<_> = project_ancestor_dirs(Path::new(cwd)).collect();
    let has_git_root = ancestor_dirs.iter().any(|dir| dir.join(".git").exists());
    let project_dirs = if has_git_root {
        ancestor_dirs
    } else {
        ancestor_dirs.into_iter().take(1).collect()
    };

    // Load root instructions first so cwd instructions come last and override on conflicts.
    for dir in project_dirs.into_iter().rev() {
        for filename in files {
            if let Some((canonical, content)) = read_instruction(&dir.join(filename), loaded) {
                out.push((
                    format!("Project instructions ({})", canonical.display()),
                    content,
                ));
                break;
            }
        }

        if let Some((canonical, content)) =
            read_instruction(&dir.join(LOCAL_INSTRUCTION_FILE), loaded)
        {
            out.push((
                format!("Local instructions ({})", canonical.display()),
                content,
            ));
        }
    }

    if let Some(dir) = global_dir
        && let Some((canonical, content)) =
            read_instruction(&dir.join(GLOBAL_INSTRUCTION_FILE), loaded)
    {
        out.push((
            format!("Global instructions ({})", canonical.display()),
            content,
        ));
    }

    out
}

pub fn load_instruction_text(cwd: &str, config: &InstructionsConfig) -> String {
    load_instruction_text_with_global_dir(
        cwd,
        storage::paths::config_dir().ok().as_deref(),
        config,
    )
}

pub(crate) fn load_instruction_text_with_global_dir(
    cwd: &str,
    global_dir: Option<&Path>,
    config: &InstructionsConfig,
) -> String {
    let loaded = LoadedInstructions::new();
    let names = resolve_instruction_files(config, Path::new(cwd));
    let files = collect_instruction_files(cwd, global_dir, &loaded, &names);

    let mut text = String::new();
    for (label, content) in files {
        text.push_str(&format!("\n\n{label}:\n{content}"));
    }
    text
}

pub fn load_instructions(cwd: &str, config: &InstructionsConfig) -> Instructions {
    load_instructions_with_global_dir(
        cwd,
        storage::paths::config_dir().ok().as_deref(),
        config,
    )
}

pub(crate) fn load_instructions_with_global_dir(
    cwd: &str,
    global_dir: Option<&Path>,
    config: &InstructionsConfig,
) -> Instructions {
    let mut instr = Instructions::default();
    let names = resolve_instruction_files(config, Path::new(cwd));
    let files = collect_instruction_files(cwd, global_dir, &instr.loaded, &names);
    instr.files = Arc::new(names);

    for (label, content) in files {
        instr.text.push_str(&format!("\n\n{label}:\n{content}"));
    }

    instr
}

/// Read-only against `loaded`: the dispatcher marks a file seen when it
/// attaches the block, not when it is found.
pub fn find_subdirectory_instructions(
    dir: &Path,
    cwd: &Path,
    loaded: &LoadedInstructions,
    files: &[String],
) -> Vec<InstructionBlock> {
    let Ok(cwd) = cwd.canonicalize() else {
        return Vec::new();
    };
    let Ok(dir) = dir.canonicalize() else {
        return Vec::new();
    };

    if !dir.starts_with(&cwd) || dir == cwd {
        return Vec::new();
    }

    let mut results = Vec::new();
    let mut current = dir.as_path();
    while current != cwd {
        for filename in files {
            if let Some((canonical, content)) = read_unseen(&current.join(filename), loaded) {
                results.push(InstructionBlock {
                    path: canonical.display().to_string(),
                    content,
                });
                break;
            }
        }
        current = match current.parent() {
            Some(p) => p,
            None => break,
        };
    }
    results
}
