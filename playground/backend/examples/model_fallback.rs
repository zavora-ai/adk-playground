//! # Model Fallback Order
//!
//! New in ADK-Rust 3.0: `FallbackLlm` wraps an ordered chain of models of any provider. Each
//! request goes to the first model; when that model fails on a configured trigger, the same
//! request goes to the next one, and the first model that answers keeps the turn. The chain
//! is an `Llm`, so an agent takes it like any other model. This program runs three turns:
//!
//! 1. The first model is overloaded (503) and the second is retired (404): both are default
//!    triggers, so the third model answers. The answer's `provider_metadata["fallback"]`
//!    names the model that answered and why each earlier one was skipped.
//! 2. The first model rejects its API key. `AuthFailure` is off by default — another model
//!    rarely fixes a credential problem — so the chain stops with that error.
//! 3. The same chain with `fall_back_on(FallbackTrigger::AuthFailure)`: the backup answers.
//!
//! The failing models are scripted (`adk_model::ScriptedLlm`). Environment variables:
//! `OPENAI_API_KEY` (optional) — with it, the last model of each chain is OpenAI
//! `gpt-5.6-luna`; without it, a scripted backup answers, so the program runs offline too.

use std::collections::HashMap;
use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_core::{
    AdkError, Content, ErrorCategory, ErrorComponent, Llm, LlmResponse, RunConfig, SessionId,
    StreamingMode, UserId,
};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_model::{FallbackLlm, FallbackTrigger, ScriptedLlm, ScriptedResponse};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use futures::StreamExt;
use serde_json::Value;

const BACKUP_MODEL: &str = "gpt-5.6-luna";
const QUESTION: &str = "In one sentence: why would an application keep a second model ready?";

/// The model that answers when the others fail: OpenAI with a key, scripted without one.
fn backup() -> anyhow::Result<Arc<dyn Llm>> {
    match std::env::var("OPENAI_API_KEY") {
        Ok(key) if !key.trim().is_empty() => Ok(Arc::new(OpenAIResponsesClient::new(
            OpenAIResponsesConfig::new(key, BACKUP_MODEL),
        )?)),
        _ => {
            let mut answer = LlmResponse::new(Content::new("model").with_text(
                "So that an outage, a retired model id or a spent quota at one provider does \
                 not stop the application from answering.",
            ));
            answer.model = Some("scripted-backup".into());
            answer.provider = Some("scripted".into());
            Ok(Arc::new(ScriptedLlm::new("scripted-backup", [answer])))
        }
    }
}

/// A scripted model whose only call fails with `error`, as a provider would report it.
fn failing(name: &str, category: ErrorCategory, code: &'static str, message: &str) -> Arc<dyn Llm> {
    let error = AdkError::new(ErrorComponent::Model, category, code, message);
    Arc::new(ScriptedLlm::new(name, [ScriptedResponse::error(error)]))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("== Model fallback order ==");
    match std::env::var("OPENAI_API_KEY") {
        Ok(key) if !key.trim().is_empty() => println!("backup model: {BACKUP_MODEL} (OpenAI)"),
        _ => println!("backup model: scripted (set OPENAI_API_KEY to use {BACKUP_MODEL})"),
    }

    println!("\n1 · overloaded, then retired, then the backup");
    let chain = FallbackLlm::builder(failing(
        "scripted-primary",
        ErrorCategory::Unavailable,
        "model.upstream.unavailable",
        "503: the model is overloaded",
    ))
    .fallback(failing(
        "scripted-retired",
        ErrorCategory::NotFound,
        "model.upstream.not_found",
        "404: this model id was retired",
    ))
    .fallback(backup()?)
    .build();
    ask(chain).await?;

    println!("\n2 · the first model rejects its API key, with the default triggers");
    let chain = FallbackLlm::builder(failing(
        "scripted-primary",
        ErrorCategory::Unauthorized,
        "model.upstream.unauthorized",
        "401: the API key was rejected",
    ))
    .fallback(backup()?)
    .build();
    ask(chain).await?;

    println!("\n3 · the same failure, with AuthFailure added to the triggers");
    let chain = FallbackLlm::builder(failing(
        "scripted-primary",
        ErrorCategory::Unauthorized,
        "model.upstream.unauthorized",
        "401: the API key was rejected",
    ))
    .fallback(backup()?)
    .fall_back_on(FallbackTrigger::AuthFailure)
    .build();
    ask(chain).await?;

    println!(
        "\nOnly an error a model reports moves the chain on. A refusal by the run's budget, \
         its spend ledger or the kill switch ends the chain with that error."
    );
    Ok(())
}

/// Asks `chain`, through an agent, one question and prints who answered and why.
async fn ask(chain: FallbackLlm) -> anyhow::Result<()> {
    let models: Vec<&str> = chain.models().iter().map(|model| model.name()).collect();
    let triggers: Vec<&str> = chain
        .triggers()
        .iter()
        .map(|trigger| trigger.as_str())
        .collect();
    println!("  chain:    {}", models.join(" -> "));
    println!("  triggers: {}", triggers.join(", "));

    let agent = LlmAgentBuilder::new("assistant")
        .instruction("Answer in one plain sentence.")
        .model(Arc::new(chain))
        .build()?;
    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "fallback".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state: HashMap::new(),
        })
        .await?;
    // One complete response per model call, which carries the fallback marker.
    let runner = Runner::builder()
        .app_name("fallback")
        .agent(Arc::new(agent))
        .session_service(sessions as Arc<dyn SessionService>)
        .run_config(
            RunConfig::builder()
                .streaming_mode(StreamingMode::None)
                .build(),
        )
        .build()?;

    let mut stream = runner
        .run(
            UserId::new("user")?,
            SessionId::new("s1")?,
            Content::new("user").with_text(QUESTION),
        )
        .await?;
    while let Some(item) = stream.next().await {
        let event = match item {
            Ok(event) => event,
            Err(error) => {
                println!(
                    "  no fallback: {} ({:?}) {}",
                    error.code, error.category, error.message
                );
                return Ok(());
            }
        };
        let response = &event.llm_response;
        if let Some(text) = response
            .content
            .as_ref()
            .and_then(|content| content.parts.iter().find_map(|part| part.text()))
        {
            println!("  answer:   {}", text.trim());
        }
        if let Some(model) = &response.model {
            println!(
                "  answered by: {model} ({})",
                response.provider.as_deref().unwrap_or("unknown provider")
            );
        }
        match response
            .provider_metadata
            .as_ref()
            .and_then(|metadata| metadata.get("fallback"))
        {
            Some(marker) => print_marker(marker),
            None if response.content.is_some() => {
                println!("  fallback: none — the first model answered")
            }
            None => {}
        }
    }
    Ok(())
}

/// Prints the `fallback` marker: the answering model's position and each skipped model.
fn print_marker(marker: &Value) {
    println!(
        "  fallback: answered at position {} of the chain (0 is the first model)",
        marker["position"]
    );
    for skipped in marker["skipped"].as_array().into_iter().flatten() {
        println!(
            "    skipped {} because {} ({})",
            skipped["model"].as_str().unwrap_or("?"),
            skipped["reason"].as_str().unwrap_or("?"),
            skipped["error_code"].as_str().unwrap_or("no code"),
        );
    }
}
