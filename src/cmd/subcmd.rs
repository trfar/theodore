use std::env;
use std::path::Path;

use color_eyre::Result;
use color_eyre::eyre::{Context, bail};

use agent::HostPrompt;
use agent::tools::ToolRegistry;
use config::project::TrustMode;
use providers::provider::{ProviderStatus, fetch_all_models};

use crate::cli::{PromptArgs, PromptVariant};

const PLAN_PREVIEW_PATH: &str = "plan.md";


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
        let defs = reg.described_definitions(&vars, &ctx, true).await;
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
                bail!("no default model set - declare one in providers.toml or config");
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
