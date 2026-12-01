use adk_core::{Content, Part, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic Vision Agent — Image Analysis with Tools ──
// Claude can see images via URL. This agent analyzes images and uses a tool
// to log structured observations. Demonstrates Part::FileData for image input
// combined with function tools in a Runner-based agent.

#[derive(Deserialize, JsonSchema)]
struct LogObservationArgs {
    /// Category of the observation (e.g., "animal", "scene", "object")
    category: String,
    /// Confidence level from 0.0 to 1.0
    confidence: f64,
    /// Detailed description of what was observed
    description: String,
}

/// Log a structured observation about an image.
#[tool]
async fn log_observation(args: LogObservationArgs) -> adk_tool::Result<serde_json::Value> {
    println!(
        "  📝 Observation logged: [{}] {:.0}% — {}",
        args.category,
        args.confidence * 100.0,
        args.description
    );
    Ok(serde_json::json!({
        "status": "logged",
        "category": args.category,
        "confidence": args.confidence
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("Set ANTHROPIC_API_KEY in your .env file");

    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(&api_key, "claude-sonnet-5-5").with_max_tokens(1024),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("vision_analyst")
            .instruction(
                "You are an image analysis agent. When given an image, analyze it carefully \
                 and use the log_observation tool to record each distinct observation with \
                 a category and confidence score. After logging observations, provide a \
                 brief natural language summary.",
            )
            .model(model)
            .tool(Arc::new(LogObservation))
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    let uid = UserId::new("user")?;
    let sid = SessionId::new("s1")?;
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid.to_string()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::builder()
        .app_name("playground")
        .agent(agent)
        .session_service(sessions)
        .build()?;

    println!("=== Anthropic Vision Agent — Image Analysis ===\n");

    // Send an image URL + text prompt as a multi-part message
    // The ADK-Rust architecture diagram, served from the project's own repository.
    let image_url =
        "https://raw.githubusercontent.com/zavora-ai/adk-rust/main/assets/architecture.png";
    println!("🖼️  Analyzing image: {}\n", image_url);

    let message = Content {
        role: "user".to_string(),
        parts: vec![
            Part::FileData {
                mime_type: "image/png".to_string(),
                file_uri: image_url.to_string(),
                annotations: None,
            },
            Part::Text {
                text: "Analyze this image. Log each observation using the tool, then summarize."
                    .to_string(),
            },
        ],
    };

    let mut stream = runner.run(uid, sid, message).await?;
    println!("🔍 Agent analyzing...\n");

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

    println!("\n\n=== Vision Capabilities ===");
    println!("• Part::FileData with image URL → Claude analyzes the image");
    println!("• Tools work alongside vision — structured extraction from images");
    println!("• Supports JPEG, PNG, GIF, WebP via URL or base64 inline data");
    Ok(())
}
