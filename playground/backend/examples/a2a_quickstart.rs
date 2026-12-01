use adk_rust::model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use adk_rust::server::A2aServer;
use std::sync::Arc;
use std::time::Duration;

const ADDR: &str = "127.0.0.1:8003";

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init()
        .ok();

    let api_key =
        std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set in .env or environment");

    let model = OpenAIResponsesClient::new(OpenAIResponsesConfig::new(api_key, "gpt-5.6-luna"))?;

    let agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("a2a-quickstart-agent")
            .description("A minimal A2A-capable AI assistant built with ADK-Rust")
            .instruction("You are a helpful assistant exposed via the A2A protocol. Answer questions clearly and concisely.")
            .model(Arc::new(model))
            .build()?,
    );

    // 1. Serve the agent over A2A. In your own service this is the last line of `main`:
    //    `server.serve().await?` runs until the process stops.
    let server = A2aServer::builder().agent(agent).bind_addr(ADDR).build()?;
    let serving = tokio::spawn(server.serve());
    println!("🚀 ADK-Rust A2A agent running on http://{ADDR}\n");

    // 2. Act as another agent: discover this one by its card, then send it a message.
    let base = format!("http://{ADDR}");
    let client = reqwest::Client::new();
    let card_url = format!("{base}/.well-known/agent-card.json");
    let mut card = None;
    for _ in 0..50 {
        match client.get(&card_url).send().await {
            Ok(response) => {
                card = Some(response);
                break;
            }
            Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
        }
    }
    let card = card.ok_or("the A2A server did not start listening within five seconds")?;
    println!("GET /.well-known/agent-card.json → {}", card.status());
    let card: serde_json::Value = card.json().await?;
    println!("  name:        {}", card["name"]);
    println!("  description: {}\n", card["description"]);

    let request = serde_json::json!({
        "jsonrpc": "2.0",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "parts": [{ "kind": "text", "text": "Hello, what can you do?" }],
                "messageId": "test-1"
            }
        },
        "id": "req-1"
    });
    let reply = client.post(format!("{base}/a2a")).json(&request).send().await?;
    println!("POST /a2a (message/send) → {}", reply.status());
    let reply: serde_json::Value = reply.json().await?;
    println!("{}\n", serde_json::to_string_pretty(&reply)?);

    println!("Try it yourself while a server like this one is running:");
    println!("  curl http://localhost:8003/.well-known/agent-card.json | jq .");

    // 3. The demonstration is over, so the server stops with it.
    serving.abort();
    Ok(())
}
