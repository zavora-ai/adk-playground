//! Voice Order Desk: a spoken question is transcribed on the Mac's GPU by MLX Whisper, and an
//! agent answers it by looking the order up with a tool.
//!
//! ```text
//! WAV file -> MlxSttProvider (Whisper on Metal) -> text -> LlmAgent -> lookup_order -> answer
//! ```

use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use adk_agent::LlmAgentBuilder;
use adk_audio::{AudioFormat, MlxSttProvider, SttOptions, SttProvider, decode};
use adk_core::{Agent, Content, Part, SessionId, UserId};
use adk_model::anthropic::{AnthropicClient, AnthropicConfig};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use futures::StreamExt;

mod tools;
use tools::LookupOrder;

const APP: &str = "voice_order_desk";
const CALLER: &str = "caller";
const CALL: &str = "call-1";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let mut clips: Vec<String> = std::env::args().skip(1).collect();
    // `--speak` plays each question and says each answer with the macOS voice.
    let speak = clips.iter().any(|arg| arg == "--speak");
    clips.retain(|arg| arg != "--speak");
    anyhow::ensure!(
        !clips.is_empty(),
        "pass one or more WAV files, e.g. `cargo run -- audio/*.wav` after ./make-samples.sh"
    );

    let api_key = std::env::var("ANTHROPIC_API_KEY").map_err(|_| {
        anyhow::anyhow!("ANTHROPIC_API_KEY is not set: copy .env.example to .env and add your key")
    })?;
    let model = AnthropicClient::new(AnthropicConfig::new(&api_key, "claude-sonnet-5-5"))?;
    let agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("order_desk")
            .description("Answers spoken questions about orders")
            .instruction(
                "You are an order desk assistant. The customer's words come from speech \
                 recognition, so a word may be misheard. Use lookup_order to check an order \
                 before you answer. Answer in one or two short sentences that read well aloud.",
            )
            .model(Arc::new(model))
            .tool(Arc::new(LookupOrder))
            .build()?,
    );

    // One session for the whole call, so "it" in a later question means the order asked
    // about earlier.
    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: APP.into(),
            user_id: CALLER.into(),
            session_id: Some(CALL.into()),
            state: Default::default(),
        })
        .await?;
    let runner = Runner::builder()
        .app_name(APP)
        .agent(agent)
        .session_service(sessions)
        .build()?;

    // The first run downloads mlx-community/whisper-large-v3-turbo (about 1.6 GB).
    let started = Instant::now();
    let stt = MlxSttProvider::default_whisper().await?;
    println!(
        "[stt]   whisper-large-v3-turbo ready in {:.1?}\n",
        started.elapsed()
    );

    for clip in &clips {
        if speak {
            Command::new("afplay").arg(clip).status()?;
        }
        let audio = decode(&std::fs::read(clip)?, AudioFormat::Wav)?;
        let started = Instant::now();
        let heard = stt
            .transcribe(&audio, &SttOptions::default().with_language("en"))
            .await?;
        println!(
            "[audio] {clip} ({:.1} s)",
            audio.duration_ms as f64 / 1000.0
        );
        println!(
            "[stt]   heard in {:.0?}: {:?}",
            started.elapsed(),
            heard.text
        );
        if heard.text.trim().is_empty() {
            println!("[agent] nothing was said, so the agent is not called\n");
            continue;
        }

        let question = Content::new("user").with_text(&heard.text);
        let mut events = runner
            .run(UserId::new(CALLER)?, SessionId::new(CALL)?, question)
            .await?;
        while let Some(event) = events.next().await {
            let event = event?;
            if event.llm_response.partial {
                continue;
            }
            let Some(content) = event.content() else {
                continue;
            };
            for part in &content.parts {
                match part {
                    Part::FunctionCall { name, args, .. } => println!("[tool]  {name}({args})"),
                    Part::FunctionResponse {
                        function_response, ..
                    } => {
                        println!("[tool]  -> {}", function_response.response);
                    }
                    other => {
                        let Some(text) = other.text().map(str::trim).filter(|t| !t.is_empty())
                        else {
                            continue;
                        };
                        println!("[agent] {text}");
                        if speak {
                            Command::new("say").args(["-v", "Daniel", text]).status()?;
                        }
                    }
                }
            }
        }
        println!();
    }
    Ok(())
}
