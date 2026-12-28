use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use lua::agent_autocmd::HostEvent;
use lua::{BuiltinAction, PackCommand, PackPreparation, PluginReach};
use storage::input_history::InputHistory;
use storage::paths;

use super::{
    App, BTW_USAGE_MSG, COMMAND_DEPTH_MSG, LOCKDOWN_OFF_MSG, LOCKDOWN_ON_MSG, MAX_COMMAND_DEPTH,
    QUIT_COMMAND, QueuedMessage, UNKNOWN_COMMAND_PREFIX, YOLO_OFF_MSG, YOLO_ON_MSG,
};
use crate::components::command::ParsedCommand;
use crate::components::{Action, ExitRequest, Status};

impl App {
    /// Entry point for `project.api.run_command`: splits a command line into the
    /// name and args the input bar would hand over, leading colon optional.
    /// `Err` means nothing ran at all, so the Lua caller can say why.
    pub(crate) fn run_cmdline(
        &mut self,
        cmdline: &str,
        depth: u8,
        caller: &PluginReach,
    ) -> Result<Vec<Action>, String> {
        if depth > MAX_COMMAND_DEPTH {
            return Err(COMMAND_DEPTH_MSG.to_string());
        }
        let trimmed = cmdline.trim();
        let (name, args) = trimmed
            .split_once(char::is_whitespace)
            .unwrap_or((trimmed, ""));
        let resolved = self
            .command_palette
            .resolve_for_plugin(&format!(":{}", name.trim_start_matches(':')), caller)?;
        Ok(self.execute_command(
            ParsedCommand {
                name: resolved,
                args: args.trim().to_string(),
                bang: false,
            },
            depth,
        ))
    }

    /// {depth} is the `project.api.run_command` hop count, forwarded to a Lua
    /// handler so an alias cycle keeps counting. 0 when the user typed it.
    pub(super) fn execute_command(&mut self, cmd: ParsedCommand, depth: u8) -> Vec<Action> {
        match cmd.name.as_str() {
            ":compact" => {
                let instructions = (!cmd.args.is_empty()).then(|| cmd.args.clone());
                if self.status == Status::Streaming {
                    self.queue_compact(instructions);
                    return vec![];
                }
                self.mark_compacting();
                vec![Action::Compact(instructions)]
            }
            ":btw" => {
                let question = cmd.args.trim().to_string();
                if question.is_empty() {
                    self.flash(BTW_USAGE_MSG.into());
                    vec![]
                } else {
                    vec![Action::Btw(question)]
                }
            }
            ":reset" => self.reset_session(),
            ":fork" => self.fork_session(),
            ":model" => self.run_builtin(BuiltinAction::ModelPicker),
            ":theme" => {
                self.theme_picker.open();
                vec![]
            }
            ":cd" => self.cmd_cd(&cmd.args),
            ":yolo" => {
                let enabled = self.permissions.toggle_yolo();
                let msg = if enabled { YOLO_ON_MSG } else { YOLO_OFF_MSG };
                self.flash(msg.into());
                vec![]
            }
            ":lockdown" => {
                let enabled = self.permissions.toggle_lockdown();
                let msg = if enabled { LOCKDOWN_ON_MSG } else { LOCKDOWN_OFF_MSG };
                self.flash(msg.into());
                vec![]
            }
            QUIT_COMMAND => self.quit(),
            ":reload" => self.reload(cmd.bang),
            name @ (":packupdate" | ":packdel") => {
                match PackCommand::parse(name, &cmd.args, cmd.bang) {
                    Ok(command) => vec![Action::PreparePack(command)],
                    Err(message) => {
                        self.flash(message);
                        vec![]
                    }
                }
            }
            name if name.starts_with(":project:") || name.starts_with(":user:") => {
                self.execute_custom_command(name, &cmd.args)
            }
            name if self.command_palette.find_lua_command(name).is_some() => {
                self.run_lua_command(name, cmd.args, depth);
                vec![]
            }
            _ => vec![],
        }
    }

    fn run_lua_command(&self, name: &str, args: String, depth: u8) {
        let Some(lua_cmd) = self.command_palette.find_lua_command(name) else {
            return;
        };
        self.lua_event_handle.run_command(
            Arc::clone(&lua_cmd.plugin),
            Arc::clone(&lua_cmd.name),
            args,
            depth,
        );
    }

    pub(crate) fn handle_pack_preparation(&mut self, preparation: PackPreparation) -> Vec<Action> {
        match preparation {
            PackPreparation::Complete(report) => {
                self.flash(report.message());
                Vec::new()
            }
            PackPreparation::Ready(plan) => self.quit_with(ExitRequest::Pack(plan)),
            PackPreparation::Review { prompt, plan } => {
                self.open_prompt(|app| app.pack_review.open(prompt, plan));
                Vec::new()
            }
        }
    }

    fn execute_custom_command(&mut self, name: &str, args: &str) -> Vec<Action> {
        let Some(cmd) = self.command_palette.find_custom_command(name) else {
            self.flash(format!("{UNKNOWN_COMMAND_PREFIX} {name}"));
            return vec![];
        };
        self.submit_or_queue(QueuedMessage {
            text: cmd.render(args),
            images: Vec::new(),
        })
    }

    fn cmd_cd(&mut self, args: &str) -> Vec<Action> {
        let path = if args.is_empty() {
            paths::home().unwrap_or_default()
        } else {
            match args.strip_prefix('~') {
                Some(rest) => {
                    let home = paths::home().unwrap_or_default();
                    if rest.is_empty() {
                        home
                    } else {
                        home.join(rest.trim_start_matches('/'))
                    }
                }
                None => PathBuf::from(args),
            }
        };
        self.save_input_history();
        match env::set_current_dir(&path) {
            Ok(()) => {
                if let Ok(canonical) = env::current_dir() {
                    let max_entries = self.input_box.history().max_entries();
                    self.input_box.set_history(InputHistory::load(
                        &self.storage,
                        &canonical,
                        max_entries,
                    ));
                    self.state
                        .session_mut()
                        .set_cwd(canonical.to_string_lossy().into_owned());
                    self.fire_session_event(HostEvent::SessionCwdChanged {
                        cwd: &canonical.to_string_lossy(),
                    });
                }
                self.status_bar.refresh_cwd();
                self.flash(format!("cd {}", path.display()))
            }
            Err(e) => self.flash(format!("cd: {e}")),
        }
        vec![]
    }
}
