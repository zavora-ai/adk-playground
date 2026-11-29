//! # An Approval Is Bound to Its Arguments
//!
//! New in ADK-Rust 3.0: a decision authorizes one exact call. Its key, the call's
//! fingerprint, is made of the acting agent, the tool's origin and declaration, the tool
//! name and the canonical arguments. This program:
//!
//! 1. Installs a `DeclarativePolicy` under which `send_report` always needs approval.
//! 2. Pre-approves one call, "send the weekly report to a@example.com", before any run
//!    makes it (`ToolConfirmationRequest::for_tool(..).fingerprint()`).
//! 3. Lets the agent make that exact call: it runs.
//! 4. Lets the agent make the same call with another recipient, under the same run
//!    configuration and the same approval: it is held, because its fingerprint differs.
//!
//! The model is scripted (`adk_model::ScriptedLlm`), so the run is deterministic, free and
//! needs no API key. Environment variables: none.

use std::collections::HashMap;
use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_core::{
    ActingContext, AgentPrincipal, Content, DeclarativePolicy, Event, Part, RunConfig, SessionId,
    Tool, ToolApproval, ToolConfirmationRequest, ToolContext, ToolEffect, UserId,
};
use adk_model::{ScriptedLlm, ScriptedResponse};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};

const APP: &str = "reports";
const AGENT: &str = "reporter";
const USER: &str = "ana";
const SESSION: &str = "s1";

/// The five parts of a fingerprint, in order; `ToolConfirmationRequest::fingerprint`
/// separates them with U+001F.
const PARTS: [&str; 5] = ["agent", "origin", "declaration", "tool", "arguments"];

/// Emails a named report. Sending twice sends two emails, so its effect is `NonIdempotent`.
struct SendReport;

#[async_trait]
impl Tool for SendReport {
    fn name(&self) -> &str {
        "send_report"
    }

    fn description(&self) -> &str {
        "Emails a named report to one recipient."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": {
                "to": { "type": "string", "description": "The recipient's email address" },
                "report": { "type": "string", "description": "The report's name" }
            },
            "required": ["to", "report"]
        }))
    }

    fn effect(&self) -> ToolEffect {
        ToolEffect::NonIdempotent
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        Ok(json!({ "status": "sent", "to": args["to"], "report": args["report"] }))
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("== An approval is bound to its arguments ==\n");

    // Every call to send_report needs a person; a tool no rule names is denied by default.
    let policy = DeclarativePolicy::builder()
        .require_approval("send_report", "reports leave the company")
        .build();
    println!("policy: send_report requires approval; every other tool is denied by default\n");

    // The model's calls, in order. The first lists its arguments in another key order than the
    // approval below: the fingerprint is canonical over key order, so it still matches.
    let model = Arc::new(ScriptedLlm::new(
        "scripted-model",
        [
            ScriptedResponse::function_call(
                "send_report",
                json!({ "to": "a@example.com", "report": "weekly" }),
            ),
            ScriptedResponse::text("Sent the weekly report to a@example.com."),
            ScriptedResponse::function_call(
                "send_report",
                json!({ "to": "b@example.com", "report": "weekly" }),
            ),
        ],
    ));
    let agent = LlmAgentBuilder::new(AGENT)
        .instruction("You email reports with send_report when asked.")
        .model(model)
        .tool(Arc::new(SendReport))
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
    let runner = Runner::builder()
        .app_name(APP)
        .agent(Arc::new(agent))
        .session_service(sessions as Arc<dyn SessionService>)
        .tool_policy(Arc::new(policy))
        .build()?;

    // Step 1: an approver decides one call before any run makes it. The agent `reporter` of
    // app `reports` acts as `urn:adk:agent:reports/reporter` unless configured otherwise.
    let reporter = ActingContext::new(AgentPrincipal::derived(APP, AGENT));
    let approved = ToolConfirmationRequest::for_tool(
        &SendReport,
        json!({ "report": "weekly", "to": "a@example.com" }),
    )
    .with_acting_context(reporter)
    .fingerprint();
    println!("step 1 · an approver approves one exact call, before any run makes it");
    print_parts(&approved);
    let config = RunConfig::builder()
        .tool_approval(approved.clone(), ToolApproval::approve())
        .build();

    // Step 2: the approved call itself.
    println!("\nstep 2 · user: \"Send the weekly report to a@example.com\"");
    let held = run_turn(
        &runner,
        "Send the weekly report to a@example.com",
        config.clone(),
    )
    .await?;
    if held.is_empty() {
        println!("  -> the call matched the approval's fingerprint and ran");
    }

    // Step 3: the same tool and the same approval, another recipient.
    println!(
        "\nstep 3 · user: \"Now send it to b@example.com too\" (same run config, same approval)"
    );
    let held = run_turn(&runner, "Now send it to b@example.com too", config).await?;
    for request in &held {
        let fingerprint = request.fingerprint();
        println!(
            "  -> held: {} {} — no decision exists for this fingerprint",
            request.tool_name, request.args
        );
        print_parts(&fingerprint);
        println!(
            "     differs from the approved call in: {}",
            differences(&approved, &fingerprint).join(", ")
        );
    }

    // Step 4: the approved arguments, called by another agent, would not match either.
    let intern = ToolConfirmationRequest::for_tool(
        &SendReport,
        json!({ "to": "a@example.com", "report": "weekly" }),
    )
    .with_acting_context(ActingContext::new(AgentPrincipal::derived(APP, "intern")))
    .fingerprint();
    println!("\nstep 4 · the approved arguments, as agent `intern` would call them (computed)");
    println!(
        "  differs from the approved call in: {}",
        differences(&approved, &intern).join(", ")
    );

    println!(
        "\nOne approval authorized one call. A new recipient, another agent, another MCP \
         server's tool of the same name, or a redefined tool each needs its own decision."
    );
    Ok(())
}

/// Runs one turn, prints it, and returns the calls it held for approval.
async fn run_turn(
    runner: &Runner,
    text: &str,
    config: RunConfig,
) -> anyhow::Result<Vec<ToolConfirmationRequest>> {
    let mut stream = runner
        .run_with_config(
            UserId::new(USER)?,
            SessionId::new(SESSION)?,
            Content::new("user").with_text(text),
            Some(config),
        )
        .await?;
    let mut held = Vec::new();
    while let Some(event) = stream.next().await {
        let event = event?;
        show(&event);
        if let Some(request) = event.actions.tool_confirmation.clone() {
            held.push(request);
        }
    }
    Ok(held)
}

fn show(event: &Event) {
    let Some(content) = &event.llm_response.content else {
        return;
    };
    for part in &content.parts {
        match part {
            Part::FunctionCall { name, args, .. } => println!("  model -> {name} {args}"),
            Part::FunctionResponse {
                function_response, ..
            } => println!(
                "  tool  <- {} {}",
                function_response.name, function_response.response
            ),
            Part::Text { text } if !text.trim().is_empty() => println!("  model: {text}"),
            _ => {}
        }
    }
}

/// Prints a fingerprint part by part, the declaration digest shortened.
fn print_parts(fingerprint: &str) {
    for (label, value) in PARTS.iter().zip(fingerprint.split('\u{1f}')) {
        let shown = match *label {
            "declaration" if value.len() > 20 => {
                format!("{}…", value.chars().take(20).collect::<String>())
            }
            _ => value.to_string(),
        };
        println!("     {label:<12} {shown}");
    }
}

/// The parts in which two fingerprints differ.
fn differences(a: &str, b: &str) -> Vec<&'static str> {
    PARTS
        .iter()
        .zip(a.split('\u{1f}').zip(b.split('\u{1f}')))
        .filter(|(_, (left, right))| left != right)
        .map(|(label, _)| *label)
        .collect()
}
