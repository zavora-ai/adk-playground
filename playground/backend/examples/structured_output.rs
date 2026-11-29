use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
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
        LlmAgentBuilder::new("reviewer")
            .instruction("You review movies. Always respond with structured JSON.")
            .model(model)
            .output_schema(serde_json::json!({
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "year": { "type": "integer" },
                    "rating": { "type": "number", "description": "Rating out of 10" },
                    "genre": { "type": "string" },
                    "summary": { "type": "string", "description": "2-3 sentence review" },
                    "recommended": { "type": "boolean" }
                },
                "required": ["title", "year", "rating", "genre", "summary", "recommended"]
            }))
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::builder()
        .app_name("playground")
        .agent(agent)
        .session_service(sessions)
        .build()?;

    let message = Content::new("user").with_text("Review the movie Inception");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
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
    Ok(())
}
