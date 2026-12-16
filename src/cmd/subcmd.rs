use std::env;
use std::path::Path;

use color_eyre::Result;
use color_eyre::eyre::{Context, bail};

use agent::HostPrompt;
use agent::tools::ToolRegistry;
use config::project::TrustMode;
use config::providers::{
    ProviderDef, ProvidersConfig, resolve_api_key_env, resolve_base_url, resolve_default_model,
    resolve_display_name, slugify,
};
use providers::provider::{ProviderStatus, fetch_all_models};
use storage::StateDir;
use storage::auth::ProviderCredentials;
use storage::auth::{
    delete_provider_credentials, load_provider_credentials, save_provider_credentials,
};
use storage::model::persist_model;
use storage::stdin;

use crate::cli::{PromptArgs, PromptVariant};

const CONFIGURED: &str = "\x1b[32m✓\x1b[0m";
const UNCONFIGURED: &str = " ";
const CUSTOM_PROVIDER_LABEL: &str = "Custom provider...";
const PLAN_PREVIEW_PATH: &str = "plan.md";

pub async fn auth_login(provider: Option<&str>, storage: &StateDir) -> Result<()> {
    match provider {
        Some(slug) => {
            let slug = slugify(slug);
            if ProvidersConfig::load().get(&slug).is_none() {
                bail!("unknown provider '{slug}' - run `td auth login` to add one");
            }
            login_provider(&slug, storage).await?;
        }
        None => login_interactive(storage).await?,
    }
    Ok(())
}

async fn login_provider(slug: &str, storage: &StateDir) -> Result<()> {
    let config = ProvidersConfig::load();
    let def = config.get(slug).cloned();

    let display = resolve_display_name(slug, def.as_ref());
    let api_key = stdin::prompt(&format!("  {display} API key (or Enter to skip): ")).await?;

    let has_key = !api_key.is_empty();
    if has_key {
        let creds = ProviderCredentials {
            api_key,
            host: None,
        };
        save_provider_credentials(storage, slug, &creds).context("save credentials")?;
    }

    let default_model = resolve_default_model(slug, config.get(slug));
    if let Some(model) = &default_model {
        persist_model(storage, model);
    }

    println!();
    println!("  \x1b[32m✓\x1b[0m Configured: {}", display);
    if let Some(url) = resolve_base_url(slug, config.get(slug)) {
        println!("  Endpoint: {}", url);
    }
    if let Some(model) = &default_model {
        println!("  Default model: {}", model);
    }
    if has_key {
        println!("  Credentials: ~/.local/state/theodore/auth/{}.json", slug);
    } else {
        let env_var = resolve_api_key_env(slug, config.get(slug));
        println!(
            "  Set API key via: {} or run: td auth login {}",
            env_var, slug
        );
    }

    Ok(())
}

/// One line of the `td auth login` picker.
struct LoginRow {
    status: &'static str,
    label: String,
    target: LoginTarget,
}

/// What picking a [`LoginRow`] starts.
enum LoginTarget {
    Provider(String),
    Custom,
}

impl LoginRow {
    fn new(status: &'static str, slug: &str, display_name: &str, target: LoginTarget) -> Self {
        Self {
            status,
            label: format!("{slug:<14} {display_name}"),
            target,
        }
    }

    fn provider(status: &'static str, slug: &str, display_name: &str) -> Self {
        Self::new(status, slug, display_name, LoginTarget::Provider(slug.to_owned()))
    }
}

async fn login_interactive(storage: &StateDir) -> Result<()> {
    let config = ProvidersConfig::load();
    let mut rows: Vec<LoginRow> = Vec::new();

    let saved = |slug: &str| load_provider_credentials(storage, slug).is_some();
    let mark = |configured: bool| if configured { CONFIGURED } else { UNCONFIGURED };

    for (slug, def) in &config.providers {
        let display = def.display_name.as_deref().unwrap_or(slug);
        rows.push(LoginRow::provider(mark(saved(slug)), slug, display));
    }
    rows.push(LoginRow {
        status: UNCONFIGURED,
        label: CUSTOM_PROVIDER_LABEL.to_owned(),
        target: LoginTarget::Custom,
    });

    println!();
    println!("  Available providers:");
    println!();
    for (i, row) in rows.iter().enumerate() {
        println!("  {} {}. {}", row.status, i + 1, row.label);
    }
    println!();

    let choice: usize = stdin::prompt(&format!("  Select [1-{}]: ", rows.len()))
        .await?
        .parse()
        .context("enter a number")?;

    let Some(row) = choice.checked_sub(1).and_then(|i| rows.into_iter().nth(i)) else {
        bail!("invalid selection");
    };
    match row.target {
        LoginTarget::Provider(slug) => login_provider(&slug, storage).await,
        LoginTarget::Custom => login_custom(storage).await,
    }
}

async fn login_custom(storage: &StateDir) -> Result<()> {
    let slug = slugify(&stdin::prompt("  Provider name: ").await?);
    if slug.is_empty() {
        bail!("provider name cannot be empty");
    }

    let base_url = stdin::prompt("  Base URL: ").await?;
    if base_url.is_empty() {
        bail!("base URL cannot be empty");
    }

    let display_name = format!("Custom ({slug})");
    let api_key_env = format!("{}_API_KEY", slug.to_uppercase().replace('-', "_"));

    let api_key = stdin::prompt("  API key (or Enter to skip): ").await?;

    let mut config = ProvidersConfig::load();
    let provider_def = ProviderDef {
        display_name: Some(display_name),
        protocol: Some(config::providers::Protocol::Openai),
        base_url: Some(base_url.clone()),
        api_key_env: Some(api_key_env.clone()),
        discover_models: true,
        ..Default::default()
    };

    let has_key = !api_key.is_empty();
    if has_key {
        let creds = ProviderCredentials {
            api_key,
            host: None,
        };
        save_provider_credentials(storage, &slug, &creds).context("save credentials")?;
    }

    config.upsert(slug.clone(), provider_def);
    config.save().context("save providers.toml")?;

    println!();
    println!("  \x1b[32m✓\x1b[0m Configured: {}", slug);
    println!("  Endpoint: {}", base_url);
    if has_key {
        println!("  Credentials: ~/.local/state/theodore/auth/{}.json", slug);
    } else {
        println!(
            "  Set API key via: {} or run: td auth login {}",
            api_key_env, slug
        );
    }
    println!("  Use with: td -m {}/<model>", slug);

    Ok(())
}

pub async fn auth_logout(provider: &str, storage: &StateDir) -> Result<()> {
    let slug = slugify(provider);
    let removed_key = delete_provider_credentials(storage, &slug).context("delete credentials")?;
    let mut config = ProvidersConfig::load();
    let removed_entry = config.remove(&slug);
    if removed_entry {
        config.save().context("save providers.toml")?;
    }
    if removed_key {
        println!("Removed credentials for '{slug}'.");
    }
    if removed_entry {
        println!("Removed '{slug}' from providers.toml.");
    }
    if !(removed_key || removed_entry) {
        println!("No credentials stored for '{slug}'.");
    }
    Ok(())
}

pub async fn auth_status(storage: &StateDir) -> Result<()> {
    let config = ProvidersConfig::load();

    println!();
    if config.providers.is_empty() {
        println!("  No providers configured. Run: td auth login");
        println!();
        return Ok(());
    }
    for (slug, def) in &config.providers {
        let display = def.display_name.as_deref().unwrap_or(slug);
        if let Some(creds) = load_provider_credentials(storage, slug) {
            println!(
                "  \x1b[32m✓\x1b[0m {:<14} {} (key: {})",
                slug,
                display,
                creds.masked_api_key()
            );
        } else {
            let default_env = format!("{}_API_KEY", slug.to_uppercase().replace('-', "_"));
            let env_var = def.api_key_env.as_deref().unwrap_or(&default_env);
            if env::var(env_var).is_ok() {
                println!(
                    "  \x1b[33m~\x1b[0m {:<14} {} (via {})",
                    slug, display, env_var
                );
            } else {
                println!(
                    "  \x1b[31m✗\x1b[0m {:<14} {} (run: td auth login {})",
                    slug, display, slug
                );
            }
        }
    }
    println!();

    Ok(())
}

pub async fn models(
    no_plugins: bool,
    no_jit: bool,
    trust_mode: TrustMode,
) -> Result<()> {
    // Model listing calls plugin hooks, so the host outlives the fetch.
    let (_host, config) = super::cli_stack(no_plugins, no_jit, trust_mode).await?;

    fetch_all_models(
        &config.provider.model_policy,
        |batch| {
            for model in batch.models {
                println!("{model}");
            }
            if let ProviderStatus::Failed(warning) = batch.status {
                eprintln!("warning: {warning}");
            }
        },
        None,
    )
    .await;

    Ok(())
}

pub async fn index(
    path: &str,
    no_plugins: bool,
    no_jit: bool,
    trust_mode: TrustMode,
) -> Result<()> {
    // Load-bearing binding: `index` is a Lua builtin, and dropping the host
    // stops the Lua thread the tool runs on.
    let (_host, _config) = super::cli_stack(no_plugins, no_jit, trust_mode).await?;

    let abs_path = Path::new(path)
        .canonicalize()
        .unwrap_or_else(|_| Path::new(path).to_path_buf());
    let input = serde_json::json!({"path": abs_path.to_str().unwrap_or(path)});
    let reg = ToolRegistry::global_arc();
    let entry = reg
        .get("index")
        .ok_or_else(|| color_eyre::eyre::eyre!("index tool not registered"))?;
    let inv = entry
        .tool
        .parse(&input)
        .map_err(|e| color_eyre::eyre::eyre!("parse index input: {e}"))?;
    let ctx = agent::tools::cli_tool_ctx();
    let result = inv.execute(&ctx).await;
    match result.output {
        Ok(output) => print!("{}", output.as_text()),
        Err(e) => bail!("index failed: {e}"),
    }
    Ok(())
}

pub async fn prompt(
    PromptArgs {
        variant,
        plan,
        tools,
        names,
    }: PromptArgs,
    host_prompt: HostPrompt,
    no_plugins: bool,
    no_jit: bool,
    trust_mode: TrustMode,
) -> Result<()> {
    use agent::agent::{load_instruction_text, plan_mode_update};
    use agent::prompt::PromptId;
    use agent::template;
    use agent::tools::{
        DescriptionContext, RequestTools, ToolAudience, ToolFilter, ToolRegistry,
    };
    use providers::Model;

    if plan && !matches!(variant, PromptVariant::System) {
        bail!("--plan can only be used with the 'system' prompt variant");
    }

    let (host, config) = super::cli_stack(no_plugins, no_jit, trust_mode).await?;

    let vars = template::env_vars();
    let reg = ToolRegistry::global_arc();

    if tools {
        let ctx = DescriptionContext {
            filter: &ToolFilter::All,
            audience: ToolAudience::MAIN,
        };
        let defs = reg.described_definitions(&vars, &ctx, true, true).await;
        if names {
            for name in defs
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|d| d["name"].as_str())
            {
                println!("{name}");
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&defs)?);
        }
        return Ok(());
    }

    let cwd = env::current_dir().unwrap_or_else(|_| ".".into());
    let instructions = load_instruction_text(&cwd.to_string_lossy(), &config.agent.instructions);
    let slots = host.event_handle().collect_prompt_slots(None).await;

    let output = match variant {
        PromptVariant::System => {
            let Some(model_spec) = config.provider.default_model.as_deref() else {
                bail!("no default model set - run `td auth login` and pick a default model");
            };
            let model = Model::from_spec(model_spec).context("invalid default model")?;
            let prompt = host_prompt
                .context(
                    &vars,
                    &instructions,
                    &slots,
                    &model,
                    RequestTools::default(),
                )
                .system;
            // Plan mode reaches the model as a context update after the
            // prompt, so this shows that message too.
            if plan {
                format!(
                    "{prompt}\n\n{}",
                    plan_mode_update(Path::new(PLAN_PREVIEW_PATH), &slots)
                )
            } else {
                prompt
            }
        }
        PromptVariant::Research => slots.render(PromptId::Research, &vars, &instructions),
        PromptVariant::General => slots.render(PromptId::General, &vars, &instructions),
    };

    print!("{output}");
    Ok(())
}
