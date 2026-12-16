use std::borrow::Cow;
use std::env;

use jiff::Zoned;

/// What every prompt states about where it runs, the main one and subagents'
/// alike, so none of them can drift out of step.
const ENVIRONMENT: &str =
    "Environment:\n- Working directory: {cwd}\n- Platform: {platform}\n- Date: {date}";

/// `{environment}` goes first, so the placeholders it brings in are filled by
/// the vars after it.
pub fn env_vars() -> Vars {
    let cwd = env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| ".".into());
    let date = Zoned::now().strftime("%Y-%m-%d").to_string();
    Vars::new()
        .set("{environment}", ENVIRONMENT)
        .set("{cwd}", cwd)
        .set("{platform}", env::consts::OS)
        .set("{date}", date)
}

#[derive(Default, Clone)]
pub struct Vars(Vec<(&'static str, String)>);

impl Vars {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn set(mut self, key: &'static str, val: impl Into<String>) -> Self {
        self.0.push((key, val.into()));
        self
    }

    pub fn apply<'a>(&self, s: &'a str) -> Cow<'a, str> {
        if self.0.is_empty() || !s.contains('{') {
            return Cow::Borrowed(s);
        }
        let mut out = s.to_string();
        for (k, v) in &self.0 {
            out = out.replace(k, v);
        }
        Cow::Owned(out)
    }
}
