//! # Agent-Drawn UI: a Form Whose Send Is a Request
//!
//! New in ADK-Rust 3.0: with `adk-surface`'s `genui` feature an agent draws forms, cards and
//! tables in a person's thread through render tools (`DrawToolset`). A drawing never
//! decides anything. Each one is validated before it is shown, and a form's Send never runs
//! a tool: it asks for the call, the drawing agent holds it, and the person decides it like
//! any held call. This program runs that path without a browser:
//!
//! 1. The agent tries to draw an invoice form whose button reads "Allow once". The
//!    validator refuses it (`genui.refused.looks_like_decision`), and the agent reads why.
//! 2. It draws the form again with a plain "Send" button: validated, versioned, shown.
//! 3. The person fills it in and presses Send. The program builds the call as the surface
//!    engine does — the tool and constants from the stored drawing, the person's values for
//!    the bound fields — and runs it as a `RequestedCall`. The agent's `ToolPolicy` allows
//!    `send_invoice` outright, yet the call is held: pressing Send is never the approval.
//! 4. The person approves the held call; the next run resumes it and it runs once.
//!
//! The model is scripted (`adk_model::ScriptedLlm`), so the run is deterministic, free and
//! needs no API key. Environment variables: none.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use adk_agent::LlmAgentBuilder;
use adk_core::{
    ApprovalScope, ApprovalStore, Content, DeclarativePolicy, Event, InMemoryApprovalStore, Part,
    PolicyRule, RequestContext, RequestedCall, RequestedVia, RunConfig, SessionId, SubjectRef,
    Tool, ToolApproval, ToolContext, ToolEffect, UserId,
};
use adk_model::{ScriptedLlm, ScriptedResponse};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use adk_surface::genui::{ActionArg, DrawToolset, DrawnEnvelope};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};

const APP: &str = "finance";
const USER: &str = "ana";
const SESSION: &str = "thread-1";

/// Sends an invoice and counts how many times it really ran.
struct SendInvoice {
    sent: Arc<AtomicU32>,
}

#[async_trait]
impl Tool for SendInvoice {
    fn name(&self) -> &str {
        "send_invoice"
    }

    fn description(&self) -> &str {
        "Emails an invoice for an amount in US dollars."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": {
                "to": { "type": "string" },
                "amount": { "type": "number" },
                "invoice": { "type": "string" }
            },
            "required": ["to", "amount", "invoice"]
        }))
    }

    fn effect(&self) -> ToolEffect {
        ToolEffect::NonIdempotent
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        let count = self.sent.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(
            json!({ "sent": true, "invoice": args["invoice"], "to": args["to"], "times_sent": count }),
        )
    }
}

/// The invoice form, its one button labelled `button`.
fn invoice_form(button: &str) -> Value {
    json!({
        "surfaceId": "invoice-10",
        "title": "Invoice INV-10",
        "description": "Check the recipient and the amount, then send it.",
        "fields": [
            { "name": "to", "label": "To", "type": "email", "required": true },
            { "name": "amount", "label": "Amount (USD)", "type": "number", "value": 4200 }
        ],
        "actions": [{
            "id": "send",
            "label": button,
            "tool": "send_invoice",
            "args": { "to": { "path": "/to" }, "amount": { "path": "/amount" }, "invoice": "INV-10" }
        }]
    })
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("== Agent-drawn UI: a form whose Send is a request ==\n");

    let model = Arc::new(ScriptedLlm::new(
        "scripted-model",
        [
            ScriptedResponse::function_call("render_form", invoice_form("Allow once")),
            ScriptedResponse::function_call("render_form", invoice_form("Send")),
            ScriptedResponse::text("I drew invoice INV-10. Check it and press Send."),
            ScriptedResponse::text("Invoice INV-10 went to billing@example.com."),
        ],
    ));
    let sent = Arc::new(AtomicU32::new(0));
    let agent = LlmAgentBuilder::new("finance")
        .instruction("You prepare invoices and draw them as forms for the person to send.")
        .model(model.clone())
        .tool(Arc::new(SendInvoice { sent: sent.clone() }))
        .toolset(Arc::new(DrawToolset::forms()))
        .build()?;

    // The render tools are read-only, and the policy allows send_invoice outright: the model
    // could call it unasked. A person's Send is held all the same.
    let policy = DeclarativePolicy::builder()
        .allow_read_only()
        .rule(PolicyRule::allow("send_invoice"))
        .build();
    let store = Arc::new(InMemoryApprovalStore::new());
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
        .approval_store(store.clone())
        .build()?;
    // The person is signed in: only an authenticated run may carry a call a person asks for.
    let signed_in = RequestContext {
        user_id: USER.into(),
        scopes: Vec::new(),
        metadata: HashMap::new(),
    };

    println!("1-2 · user: \"Draft invoice INV-10 for billing@example.com, $4,200\"");
    let drawn = run_turn(
        &runner,
        "Draft invoice INV-10 for billing@example.com, $4,200",
        RunConfig::builder()
            .request_context(signed_in.clone())
            .build(),
    )
    .await?;
    let Some(form) = drawn else {
        println!("  no form was shown");
        return Ok(());
    };

    println!("\n3 · the person fills in the form and presses Send");
    let values = json!({ "/to": "billing@example.com", "/amount": 4200 });
    println!("  values: {values}");
    let Some(action) = form.actions.iter().find(|action| action.id == "send") else {
        println!("  the form declares no `send` action");
        return Ok(());
    };
    // As the surface engine does: the tool and the constants come from the stored drawing,
    // only the bound fields from what the person typed.
    let args: serde_json::Map<String, Value> = action
        .args
        .iter()
        .map(|(name, arg)| {
            let value = match arg {
                ActionArg::Field(field) => values[field.path.as_str()].clone(),
                ActionArg::Constant(constant) => constant.clone(),
            };
            (name.clone(), value)
        })
        .collect();
    let call = RequestedCall::new(
        &action.tool,
        Value::Object(args),
        SubjectRef::human(USER),
        RequestedVia::form(&form.surface_id, form.version, &action.id),
    );
    println!(
        "  requested call {} {} via form {} v{}",
        call.tool_name, call.args, form.surface_id, form.version
    );
    let requests_before = model.requests().len();
    run_turn(
        &runner,
        "",
        RunConfig::builder()
            .request_context(signed_in.clone())
            .requested_call(call)
            .build(),
    )
    .await?;
    println!(
        "  model calls during that run: {} · invoices sent: {}",
        model.requests().len() - requests_before,
        sent.load(Ordering::SeqCst)
    );

    println!("\n4 · the person approves the held call on the home's own card");
    let scope = ApprovalScope::new(APP, USER, SESSION);
    for entry in store.pending(&scope).await? {
        println!(
            "  pending: {} {}",
            entry.request.tool_name, entry.request.args
        );
        store
            .decide(&scope, &entry.fingerprint, ToolApproval::approve())
            .await?;
        println!("  -> approved");
    }
    run_turn(
        &runner,
        "",
        RunConfig::builder().request_context(signed_in).build(),
    )
    .await?;
    println!("  invoices sent: {}", sent.load(Ordering::SeqCst));

    println!(
        "\nThe drawing asked; the person decided. A refused drawing never reached the thread, \
         and the Send press alone ran nothing."
    );
    Ok(())
}

/// Runs one turn, prints it, and returns the last drawing a render tool showed.
async fn run_turn(
    runner: &Runner,
    text: &str,
    config: RunConfig,
) -> anyhow::Result<Option<DrawnEnvelope>> {
    let mut stream = runner
        .run_with_config(
            UserId::new(USER)?,
            SessionId::new(SESSION)?,
            Content::new("user").with_text(text),
            Some(config),
        )
        .await?;
    let mut drawn = None;
    while let Some(event) = stream.next().await {
        let event = event?;
        show(&event);
        for part in event
            .llm_response
            .content
            .iter()
            .flat_map(|content| &content.parts)
        {
            if let Part::FunctionResponse {
                function_response, ..
            } = part
                && let Some(envelope) = DrawnEnvelope::from_response(&function_response.response)
            {
                drawn = Some(envelope);
            }
        }
    }
    Ok(drawn)
}

fn show(event: &Event) {
    for part in event
        .llm_response
        .content
        .iter()
        .flat_map(|content| &content.parts)
    {
        match part {
            Part::FunctionCall { name, args, id, .. } => {
                let asked = id
                    .as_deref()
                    .filter(|id| RequestedCall::is_requested_id(id))
                    .map_or("", |_| " (asked for by the person)");
                let shown = match args.get("actions") {
                    Some(actions) => format!("form, button {}", actions[0]["label"]),
                    None => args.to_string(),
                };
                println!("  call  -> {name} {shown}{asked}");
            }
            Part::FunctionResponse {
                function_response, ..
            } => {
                let response = &function_response.response;
                match DrawnEnvelope::from_response(response) {
                    Some(envelope) => println!(
                        "  tool  <- shown: '{}' version {} ({:?}), digest {}…",
                        envelope.surface_id,
                        envelope.version,
                        envelope.kind,
                        envelope.digest().chars().take(12).collect::<String>()
                    ),
                    None => {
                        let text = response.to_string();
                        let first_line = text.lines().next().unwrap_or_default();
                        println!(
                            "  tool  <- {} {}",
                            function_response.name,
                            first_line.chars().take(200).collect::<String>()
                        );
                    }
                }
            }
            Part::Text { text } if !text.trim().is_empty() => {
                let first_line = text.trim().lines().next().unwrap_or_default();
                println!(
                    "  text: {}",
                    first_line.chars().take(200).collect::<String>()
                );
            }
            _ => {}
        }
    }
    if let Some(request) = &event.actions.tool_confirmation {
        println!(
            "  HELD  {} {} — waiting for the person's decision",
            request.tool_name, request.args
        );
    }
}
