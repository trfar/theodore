use std::collections::HashSet;
use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use color_eyre::Result;
use color_eyre::eyre::{Context, eyre};

use config::{ModelPolicy, ProviderConfig, SessionDefaults};
use providers::model::{Model, ModelTier};
use providers::provider::provider_for_slug;
use providers::{AgentError, Timeouts, custom};
use storage::StateDir;
use storage::log::RotatingFileWriter;
use storage::model::{read_model, read_thinking};
use serde_json::Value;
use tracing::{Event, Subscriber};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields, MakeWriter};
use tracing_subscriber::registry::LookupSpan;


const LOG_ENV: &str = "PROJECT_LOG";
const LOG_ENV_SHARED: &str = "RUST_LOG";
const DEFAULT_LOG_LEVEL: LevelFilter = LevelFilter::INFO;

const STARTUP_TIERS: [ModelTier; 2] = [ModelTier::Strong, ModelTier::Medium];

/// The model to start on, plus a warning when the saved one had to be skipped.
/// A saved model the policy excludes is skipped quietly, as the user chose that.
/// Logging is not up this early, so the caller has to show the warning.
pub fn resolve_model(
    explicit: Option<&str>,
    provider_config: &ProviderConfig,
    storage: &StateDir,
) -> Result<(Model, Option<String>)> {
    let policy = &provider_config.model_policy;
    if let Some(spec) = explicit {
        if !policy.allows(spec) {
            return Err(eyre!(
                "model {spec:?} is not allowed by provider model policy"
            ));
        }
        let model = Model::from_spec(spec).context("invalid --model spec")?;
        return Ok((model, None));
    }
    let Some(spec) = read_model(storage).filter(|spec| policy.allows(spec)) else {
        return Ok((fallback_model(provider_config)?, None));
    };
    let skipped = match saved_model(&spec) {
        Ok(model) => return Ok((model, None)),
        Err(reason) => format!("saved model {spec} unavailable ({reason:#})"),
    };
    match fallback_model(provider_config) {
        Ok(model) => {
            let warning = format!("{skipped}, using {}", model.spec());
            Ok((model, Some(warning)))
        }
        Err(error) => Err(error.wrap_err(skipped)),
    }
}

fn saved_model(spec: &str) -> Result<Model> {
    let model = Model::from_spec(spec)?;
    provider_ready(&model.provider)?;
    Ok(model)
}

fn fallback_model(provider_config: &ProviderConfig) -> Result<Model> {
    let policy = &provider_config.model_policy;
    if let Some(spec) = provider_config.default_model.as_deref() {
        if !policy.allows(spec) {
            return Err(eyre!(
                "default model {spec:?} is not allowed by provider model policy"
            ));
        }
        return Model::from_spec(spec).context("invalid default_model in config");
    }
    auto_detect_model(policy).ok_or_else(|| {
        let policy_note = if policy.is_restrictive() {
            "\nnote: an allowed_models/excluded_models policy is active and may exclude every candidate"
        } else {
            ""
        };
        eyre!(
            "no provider available - set an API key, run `td auth login`, or use -m to specify a model{policy_note}"
        )
    })
}

fn provider_ready(slug: &str) -> Result<(), AgentError> {
    provider_for_slug(slug, Timeouts::default()).map(drop)
}

/// `always_thinking` pins the level. Without it, a fresh session starts at
/// whatever `/thinking` last set, the way the model comes back too, and at
/// `adaptive` when that was never set; a model that cannot run that level
/// clamps it when the session loads.
pub fn remember_thinking(defaults: &mut SessionDefaults, storage: &StateDir) {
    if defaults.thinking.is_none() {
        defaults.thinking = read_thinking(storage);
    }
}

fn auto_detect_model(policy: &ModelPolicy) -> Option<Model> {
    let mut checked = HashSet::new();
    user_provider_models()
        .filter(|model| policy.allows(&model.spec()))
        .find(|model| {
            checked.insert(Arc::clone(&model.provider)) && provider_ready(&model.provider).is_ok()
        })
}

/// `providers.toml` entries. Sorted by slug, so startup picks the same
/// provider every run.
fn user_provider_models() -> impl Iterator<Item = Model> {
    custom::startup_specs(&STARTUP_TIERS)
        .into_iter()
        .map(|spec| Model::from_spec(&spec))
        .filter_map(Result::ok)
}

pub fn install_panic_log_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "unknown panic payload".into()
        };
        let location = info.location().map(|l| l.to_string());
        tracing::error!(
            panic.payload = %payload,
            panic.location = location.as_deref().unwrap_or("<unknown>"),
            "panic occurred"
        );
        prev(info);
    }));
}

/// The writer every event goes through.
///
/// A bare `Mutex` would do, except `tracing_subscriber`'s blanket impl unwraps
/// the poison, so a single panic raised while a line was being written turned
/// every later log call into a panic of its own. Taking the guard back out of
/// the poison keeps a wounded process writing its own post mortem.
struct SharedWriter(Mutex<RotatingFileWriter>);

struct SharedGuard<'a>(MutexGuard<'a, RotatingFileWriter>);

impl Write for SharedGuard<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl<'a> MakeWriter<'a> for SharedWriter {
    type Writer = SharedGuard<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        SharedGuard(self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// `PROJECT_LOG` is ours and is taken literally, `PROJECT_LOG=off` included.
///
/// `RUST_LOG` belongs to every Rust program on the machine, and `EnvFilter`
/// drops any target no directive names, so a `RUST_LOG=other_crate=debug` left
/// in a shell profile for an unrelated project silenced project entirely. We still
/// read it, and a value that names a level decides ours, but a value that only
/// lists other people's targets gets our level added underneath, so a foreign
/// variable can add to our logs and never take them away.
fn log_filter() -> EnvFilter {
    let read = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    build_log_filter(read(LOG_ENV).as_deref(), read(LOG_ENV_SHARED).as_deref())
}

/// Pure core of `log_filter`, so tests never have to set a process wide
/// variable and race every other test in the binary.
fn build_log_filter(ours: Option<&str>, shared: Option<&str>) -> EnvFilter {
    for (name, value, is_ours) in [(LOG_ENV, ours, true), (LOG_ENV_SHARED, shared, false)] {
        let Some(value) = value else {
            continue;
        };
        match EnvFilter::builder().parse(value) {
            Ok(filter) if is_ours || sets_a_level(value) => return filter,
            Ok(filter) => return filter.add_directive(DEFAULT_LOG_LEVEL.into()),
            Err(error) => eprintln!("project: ignoring {name}={value:?}: {error}"),
        }
    }
    EnvFilter::default().add_directive(DEFAULT_LOG_LEVEL.into())
}

/// Whether a filter string carries a bare level such as `debug`, as opposed to
/// only per target directives like `foo=debug`.
///
/// Empty pieces are skipped here, as `EnvFilter` skips them too. `LevelFilter`
/// reads an empty string as `error`, so the trailing comma in
/// `RUST_LOG=other_crate=debug,` would look like a level and cost us the log.
fn sets_a_level(value: &str) -> bool {
    value
        .split(',')
        .map(str::trim)
        .any(|part| !part.is_empty() && part.parse::<LevelFilter>().is_ok())
}

struct ProjectJson<E> {
    inner: E,
    project: Value,
}

impl<S, N, E> FormatEvent<S, N> for ProjectJson<E>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
    E: FormatEvent<S, N>,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let mut line = String::new();
        self.inner
            .format_event(ctx, Writer::new(&mut line), event)?;
        // Keep the JSON formatter's fields and spans verbatim instead of
        // parsing and serializing every event a second time.
        let fields = line.strip_prefix('{').ok_or(fmt::Error)?;
        write!(writer, "{{\"project\":{},{}", self.project, fields)
    }
}

/// Logging is the first thing to set up and the last thing allowed to stop the
/// program, but a failure here used to be swallowed whole, so an unwritable log
/// dir looked exactly like an idle one: no logs, no reason, no clue.
pub fn init_logging(storage_config: &config::StorageConfig, project: &Path) {
    let writer =
        match RotatingFileWriter::new(storage_config.max_log_bytes, storage_config.max_log_files) {
            Ok(writer) => writer,
            Err(error) => {
                eprintln!("project: logging disabled, cannot open the log file: {error}");
                return;
            }
        };
    tracing_subscriber::fmt()
        .json()
        // The config belongs to the launch project even after `/cd`. Binding
        // it here also covers worker threads without carrying a span to each.
        .map_event_format(|inner| ProjectJson {
            inner,
            project: project.to_string_lossy().into_owned().into(),
        })
        .with_env_filter(log_filter())
        .with_writer(SharedWriter(Mutex::new(writer)))
        .init();
}
