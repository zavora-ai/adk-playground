//! # A Held Tool Call and Its Approval
//!
//! New in ADK-Rust 3.0: a tool call that needs approval parks the run instead of blocking
//! it. The call is recorded in an `ApprovalStore`, the run ends, and any other client — an
//! inbox, a phone, a second process sharing a durable store — decides it later. The next
//! run resumes the held call itself: the same tool, the same arguments, the same call ID,
//! without asking the model to issue it again. This program:
//!
//! 1. Runs a refund agent whose `issue_refund` tool requires confirmation. The run looks
//!    the order up, holds the refund and ends.
//! 2. Acts as the approver: lists the store's pending calls, shows who asked for what, and
//!    approves by fingerprint.
//! 3. Runs again with an empty message: the agent resumes the held refund, which now runs
//!    once, and the model reports the result.
//!
//! Environment variables: `OPENAI_API_KEY` (optional) — with it the agent runs on OpenAI
//! `gpt-5.6-luna`; without it a scripted model makes the same calls, so the program runs
//! offline and deterministically.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use adk_agent::LlmAgentBuilder;
use adk_core::{
    ApprovalScope, ApprovalStore, Content, Event, InMemoryApprovalStore, Llm, Part, RunConfig,
    SessionId, StreamingMode, Tool, ToolApproval, ToolContext, ToolEffect, UserId,
};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_model::{ScriptedLlm, ScriptedResponse};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};

const APP: &str = "refunds";
const USER: &str = "agent-desk";
const SESSION: &str = "ticket-1042";
const MODEL: &str = "gpt-5.6-luna";

/// Looks up an order. Read-only, so it never needs approval.
struct LookupOrder;

#[async_trait]
impl Tool for LookupOrder {
    fn name(&self) -> &str {
        "lookup_order"
    }

    fn description(&self) -> &str {
        "Returns an order's item, amount paid and delivery state."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": { "order_id": { "type": "string" } },
            "required": ["order_id"]
        }))
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        Ok(json!({
            "order_id": args["order_id"],
            "item": "desk lamp",
            "amount_usd": 49.0,
            "delivered": "damaged, photo attached by the customer"
        }))
    }
}

/// Refunds an order and counts how many times it really ran.
struct IssueRefund {
    executions: Arc<AtomicU32>,
}

#[async_trait]
impl Tool for IssueRefund {
    fn name(&self) -> &str {
        "issue_refund"
    }

    fn description(&self) -> &str {
        "Refunds an amount in US dollars to the customer of an order."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": {
                "order_id": { "type": "string" },
                "amount_usd": { "type": "number" }
            },
            "required": ["order_id", "amount_usd"]
        }))
    }

    // Money moves: running it twice refunds twice.
    fn effect(&self) -> ToolEffect {
        ToolEffect::NonIdempotent
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        let run = self.executions.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(json!({
            "refunded": true,
            "order_id": args["order_id"],
            "amount_usd": args["amount_usd"],
            "execution": run
        }))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("== A held tool call and its approval ==");
    let model: Arc<dyn Llm> = match std::env::var("OPENAI_API_KEY") {
        Ok(key) if !key.trim().is_empty() => {
            println!("model: {MODEL} (OpenAI)");
            Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
                key, MODEL,
            ))?)
        }
        _ => {
            println!("model: scripted (set OPENAI_API_KEY to use {MODEL})");
            Arc::new(ScriptedLlm::new(
                "scripted-model",
                [
                    ScriptedResponse::function_call(
                        "lookup_order",
                        json!({ "order_id": "A-1042" }),
                    ),
                    ScriptedResponse::function_call(
                        "issue_refund",
                        json!({ "order_id": "A-1042", "amount_usd": 49.0 }),
                    ),
                    ScriptedResponse::text("Refunded $49.00 for order A-1042, the damaged lamp."),
                ],
            ))
        }
    };

    let executions = Arc::new(AtomicU32::new(0));
    let agent = LlmAgentBuilder::new("refund_desk")
        .instruction(
            "You handle refund tickets. Look the order up with lookup_order, then refund the \
             full amount paid with issue_refund. Do not ask the user to confirm: a person \
             approves every refund separately. Afterwards, say in one sentence what was done.",
        )
        .model(model)
        .tool(Arc::new(LookupOrder))
        .tool(Arc::new(IssueRefund {
            executions: executions.clone(),
        }))
        .require_tool_confirmation("issue_refund")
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
    // The store is where held calls wait. A durable one (SQLite, PostgreSQL, Redis, ...) lets
    // an approver in another process decide them; this one lives as long as the program.
    let store = Arc::new(InMemoryApprovalStore::new());
    let runner = Runner::builder()
        .app_name(APP)
        .agent(Arc::new(agent))
        .session_service(sessions as Arc<dyn SessionService>)
        .approval_store(store.clone())
        .run_config(
            RunConfig::builder()
                .streaming_mode(StreamingMode::None)
                .build(),
        )
        .build()?;

    println!("\n1 · user: \"Order A-1042 arrived damaged. Please refund it.\"");
    run_turn(&runner, "Order A-1042 arrived damaged. Please refund it.").await?;

    println!("\n2 · the approver opens the inbox (a second client of the same store)");
    let scope = ApprovalScope::new(APP, USER, SESSION);
    let pending = store.pending(&scope).await?;
    if pending.is_empty() {
        println!("  nothing is waiting: the model did not call issue_refund this time");
        return Ok(());
    }
    for entry in &pending {
        let request = &entry.request;
        let agent = request
            .acting
            .as_ref()
            .map_or("unknown agent".to_string(), |acting| {
                acting.agent.id.to_string()
            });
        println!(
            "  waiting since {}: {} {}",
            entry.requested_at.format("%H:%M:%S"),
            request.tool_name,
            request.args
        );
        println!("    asked by {agent}");
        store
            .decide(&scope, &entry.fingerprint, ToolApproval::approve())
            .await?;
        println!("    -> approved");
    }
    println!(
        "  refunds executed so far: {}",
        executions.load(Ordering::SeqCst)
    );

    println!("\n3 · the next run resumes the held call (an empty message adds nothing)");
    run_turn(&runner, "").await?;
    println!(
        "  refunds executed: {} · still pending: {}",
        executions.load(Ordering::SeqCst),
        store.pending(&scope).await?.len()
    );

    println!(
        "\nThe decision was spent when the call ran: approving once ran the refund once, and \
         the same call issued again would need a new decision."
    );
    Ok(())
}

/// Runs one turn and prints what the model and the tools did.
async fn run_turn(runner: &Runner, text: &str) -> anyhow::Result<()> {
    let mut stream = runner
        .run(
            UserId::new(USER)?,
            SessionId::new(SESSION)?,
            Content::new("user").with_text(text),
        )
        .await?;
    while let Some(event) = stream.next().await {
        show(&event?);
    }
    Ok(())
}

fn show(event: &Event) {
    let parts = event
        .llm_response
        .content
        .iter()
        .flat_map(|content| &content.parts);
    for part in parts {
        match part {
            Part::FunctionCall { name, args, .. } => println!("  model -> {name} {args}"),
            Part::FunctionResponse {
                function_response, ..
            } => println!(
                "  tool  <- {} {}",
                function_response.name, function_response.response
            ),
            Part::Text { text } if !text.trim().is_empty() => println!("  model: {}", text.trim()),
            _ => {}
        }
    }
    if let Some(request) = &event.actions.tool_confirmation {
        println!(
            "  HELD  {} {} — the run ends here, waiting for a person",
            request.tool_name, request.args
        );
    }
}
