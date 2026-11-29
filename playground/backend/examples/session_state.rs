use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, GetRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("OPENAI_API_KEY")?;
    let model = Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        &api_key,
        "gpt-5.6-luna",
    ))?);

    let agent = Arc::new(
        LlmAgentBuilder::new("stateful_assistant")
            .instruction(
                "You are a helpful assistant. Remember context from previous messages. \
                 Be concise.",
            )
            .model(model)
            .build()?,
    );

    // Create session service and a session with initial state
    let sessions = Arc::new(InMemorySessionService::new());
    let mut initial_state = HashMap::new();
    initial_state.insert("user_preference".to_string(), "concise answers".into());

    sessions
        .create(CreateRequest {
            app_name: "demo".into(),
            user_id: "alice".into(),
            session_id: Some("session-1".into()),
            state: initial_state,
        })
        .await?;

    let runner = Runner::builder()
        .app_name("demo")
        .agent(agent)
        .session_service(sessions.clone())
        .build()?;

    // Turn 1
    println!("--- Turn 1 ---");
    let msg1 = Content::new("user").with_text("My name is Alice and I love Rust.");
    let mut stream = runner
        .run(UserId::new("alice")?, SessionId::new("session-1")?, msg1)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!("\n");

    // Turn 2 — agent should remember the name from Turn 1
    println!("--- Turn 2 ---");
    let msg2 = Content::new("user").with_text("What's my name and what language do I like?");
    let mut stream = runner
        .run(UserId::new("alice")?, SessionId::new("session-1")?, msg2)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!();

    // Show session info
    let session = sessions
        .get(GetRequest {
            app_name: "demo".into(),
            user_id: "alice".into(),
            session_id: "session-1".into(),
            num_recent_events: None,
            after: None,
        })
        .await?;
    println!("\nSession ID: {}", session.id());
    println!("Events count: {}", session.events().len());
    Ok(())
}
