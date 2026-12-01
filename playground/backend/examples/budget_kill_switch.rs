//! # Run Budgets and the Kill Switch
//!
//! New in ADK-Rust 3.0: every run can carry a `RunBudget`, and every runner has a
//! `GovernanceControl` kill switch. This program:
//!
//! 1. Caps each run at $0.05. Each model call reports $0.02, so the third call takes the
//!    run to $0.06. A limit blocks new work once it is reached: the tool call that third
//!    response asked for is answered `not run`, no further model call starts, a final event
//!    names the limit (`budget.cost`), and the stream yields a `ResourceExhausted` error.
//! 2. Freezes the runner's kill switch: the next run is refused with `governance.frozen`
//!    before the session is read or any model is called.
//! 3. Unfreezes it: the next run goes through.
//!
//! The model is scripted (`adk_model::ScriptedLlm`) and reports a fixed price per call, so
//! the output is deterministic, free and needs no API key. Environment variables: none.

use std::collections::HashMap;
use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_core::{
    AdkError, BUDGET_LIMIT_KEY, Content, Event, Part, RunBudget, SessionId, Tool, ToolContext,
    UsageMetadata, UserId,
};
use adk_model::{ScriptedLlm, ScriptedResponse};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};

const APP: &str = "stock";
const USER: &str = "ops";
const SESSION: &str = "s1";
/// What each scripted model call reports it cost, in US dollars.
const PRICE_PER_CALL: f64 = 0.02;
/// The most one run may spend, in US dollars.
const RUN_CAP: f64 = 0.05;

/// Reads the stock level of one warehouse.
struct CheckStock;

#[async_trait]
impl Tool for CheckStock {
    fn name(&self) -> &str {
        "check_stock"
    }

    fn description(&self) -> &str {
        "Returns the units in stock at one warehouse."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": { "warehouse": { "type": "string" } },
            "required": ["warehouse"]
        }))
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        let warehouse = args["warehouse"].as_str().unwrap_or_default();
        let units = match warehouse {
            "nairobi" => 1_240,
            "mombasa" => 310,
            "kisumu" => 75,
            _ => 0,
        };
        Ok(json!({ "warehouse": warehouse, "units": units }))
    }
}

/// A scripted reply that reports the fixed price, as a provider's usage would.
fn priced(reply: ScriptedResponse) -> ScriptedResponse {
    reply.with_usage(UsageMetadata {
        prompt_token_count: 900,
        candidates_token_count: 40,
        total_token_count: 940,
        cost: Some(PRICE_PER_CALL),
        ..Default::default()
    })
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("== Run budgets and the kill switch ==\n");

    // Three model turns, each a stock check. The fourth warehouse would need a fourth turn;
    // none is scripted, because the budget stops the run before another model call.
    let model = Arc::new(ScriptedLlm::new(
        "scripted-model",
        ["nairobi", "mombasa", "kisumu"].map(|warehouse| {
            priced(ScriptedResponse::function_call(
                "check_stock",
                json!({ "warehouse": warehouse }),
            ))
        }),
    ));
    let agent = LlmAgentBuilder::new("stock_checker")
        .instruction("Check the stock of every warehouse the user names, one call at a time.")
        .model(model.clone())
        .tool(Arc::new(CheckStock))
        .build()?;

    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: APP.into(),
            user_id: USER.into(),
            session_id: Some(SESSION.into()),
            state: HashMap::new(),
        })
        .await?;
    // Each run gets fresh counters for these limits.
    let runner = Runner::builder()
        .app_name(APP)
        .agent(Arc::new(agent))
        .session_service(sessions as Arc<dyn SessionService>)
        .budget(RunBudget::new().max_cost_usd(RUN_CAP).max_model_calls(10))
        .build()?;

    println!("1 · a run capped at ${RUN_CAP:.2}; each model call reports ${PRICE_PER_CALL:.2}");
    run_turn(
        &runner,
        "Check stock in Nairobi, Mombasa, Kisumu and Eldoret.",
    )
    .await?;
    println!(
        "  model requests sent: {} (spend reached the cap, so no further call started)",
        model.requests().len()
    );

    println!("\n2 · an operator freezes the kill switch");
    runner
        .governance()
        .freeze("incident 4012: stock numbers look wrong");
    println!(
        "  frozen: {} · reason: {}",
        runner.governance().is_frozen(),
        runner.governance().reason().unwrap_or_default()
    );
    run_turn(&runner, "Check stock in Eldoret.").await?;
    println!(
        "  model requests sent: {} (unchanged: nothing reached the model)",
        model.requests().len()
    );

    println!("\n3 · the operator unfreezes it");
    runner.governance().unfreeze();
    model.push(priced(ScriptedResponse::text(
        "Nairobi has 1240 units and Mombasa 310. The budget stopped the run before Kisumu \
         and Eldoret were checked.",
    )));
    run_turn(&runner, "Summarize what you found.").await?;
    println!("  model requests sent: {}", model.requests().len());

    println!(
        "\nThe budget stopped a run that would have overspent, and the kill switch stopped \
         every run until it was lifted. Neither error is retryable, so a retry loop does not \
         spin against them."
    );
    Ok(())
}

/// Runs one turn and prints its events, the budget's final event, and the error it ends with.
async fn run_turn(runner: &Runner, text: &str) -> anyhow::Result<()> {
    println!("  user: {text}");
    let mut stream = runner
        .run(
            UserId::new(USER)?,
            SessionId::new(SESSION)?,
            Content::new("user").with_text(text),
        )
        .await?;
    while let Some(item) = stream.next().await {
        match item {
            Ok(event) => show(&event),
            Err(error) => {
                print_error(&error);
                break;
            }
        }
    }
    Ok(())
}

fn show(event: &Event) {
    if let Some(code) = &event.llm_response.error_code {
        let limit = event
            .provider_metadata
            .get(BUDGET_LIMIT_KEY)
            .map(String::as_str)
            .unwrap_or("-");
        println!(
            "  stop event: {code} · limit {limit} · {}",
            event.llm_response.error_message.as_deref().unwrap_or("")
        );
    }
    let Some(content) = &event.llm_response.content else {
        return;
    };
    for part in &content.parts {
        match part {
            Part::FunctionCall { name, args, .. } => println!("  model -> {name} {args}"),
            Part::FunctionResponse {
                function_response, ..
            } => println!("  tool  <- {}", function_response.response),
            Part::Text { text } if !text.trim().is_empty() => println!("  model: {text}"),
            _ => {}
        }
    }
}

fn print_error(error: &AdkError) {
    println!(
        "  run ended: {} ({:?}, retryable: {}) {}",
        error.code,
        error.category,
        error.is_retryable(),
        error.message
    );
}
