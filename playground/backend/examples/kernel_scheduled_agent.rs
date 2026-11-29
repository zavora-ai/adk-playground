//! # A Scheduled Agent on the Kernel
//!
//! New in ADK-Rust 3.0: the agent kernel (`adk_rust::kernel`) starts agents on their own.
//! This agent has a standing `Trigger` on a cron wake and no prompt: at each occurrence the
//! kernel spawns one process, whose turn begins with a wake notice carrying the occurrence
//! (`expression`, `scheduled_for`). The agent checks three services with one tool, records a
//! status report with another, and finishes. The program follows the kernel's event bus,
//! prints the recorded report and the process table, and stops the kernel.
//!
//! The schedule is every ten seconds so the demo finishes quickly; a real one would read
//! `0 0 8 * * Mon-Fri` (08:00 UTC on weekdays). Cron expressions have six fields, seconds
//! first, in UTC. The stores are in memory; the SQLite stores make the same kernel durable,
//! so a missed occurrence is replayed after a restart as its `MissedFirePolicy` says.
//!
//! Environment variables: `OPENAI_API_KEY` (optional) — with it the agent runs on OpenAI
//! `gpt-5.6-luna`; without it a rule-based offline model reads the same wake notice and
//! makes the same tool calls.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use adk_agent::LlmAgentBuilder;
use adk_core::{
    Content, FinishReason, InMemoryRunStore, Llm, LlmRequest, LlmResponse, LlmResponseStream,
    MissedFirePolicy, NewRun, Part, Tool, ToolContext, ToolEffect,
};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_runner::Runner;
use adk_rust::kernel::{
    InMemoryProcessStore, Kernel, KernelConfig, KernelEvent, ProcessFilter, QueueClass, Trigger,
    Wake, WakeOutcome,
};
use adk_session::{InMemorySessionService, SessionService};
use async_trait::async_trait;
use serde_json::{Value, json};

const APP: &str = "status-agent";
const MODEL: &str = "gpt-5.6-luna";
/// Every ten seconds, so the first occurrence comes soon after the kernel starts.
const SCHEDULE: &str = "*/10 * * * * *";
const INSTRUCTION: &str = "You are a scheduled status reporter. No person talks to you: the \
    kernel starts each turn on a schedule, and the turn begins with a wake notice whose \
    payload carries `scheduled_for`. Call check_services once. Then call record_report once \
    with `scheduled_for` copied from the payload, a `status` of `ok` or `attention`, and a \
    one-line summary naming any service that is not ok. Finish with one short sentence.";

/// The kernel's home, under the temp directory so the kernel never touches the user's
/// configuration directory; removed when the program ends, however it ends.
struct TempHome(PathBuf);

impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("== A scheduled agent on the kernel ==");
    let home = TempHome(std::env::temp_dir().join(format!("adk-scheduled-{}", std::process::id())));
    std::fs::create_dir_all(&home.0)?;

    let model: Arc<dyn Llm> = match std::env::var("OPENAI_API_KEY") {
        Ok(key) if !key.trim().is_empty() => {
            println!("model: {MODEL} (OpenAI)");
            Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
                key, MODEL,
            ))?)
        }
        _ => {
            println!("model: offline rules (set OPENAI_API_KEY to use {MODEL})");
            Arc::new(RuleModel)
        }
    };
    let reports = Arc::new(Mutex::new(BTreeMap::<String, Value>::new()));
    let agent = LlmAgentBuilder::new("status_reporter")
        .instruction(INSTRUCTION)
        .model(model)
        .tool(Arc::new(CheckServices))
        .tool(Arc::new(RecordReport {
            reports: reports.clone(),
        }))
        .build()?;
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let runner = Arc::new(
        Runner::builder()
            .app_name(APP)
            .agent(Arc::new(agent))
            .session_service(sessions.clone())
            .build()?,
    );

    // The standing trigger: one process per occurrence, on the background queue. Under the
    // default overlap (`skip`), an occurrence that comes while the last process is still
    // unfinished starts nothing.
    let trigger = Trigger::new(
        "status-check",
        Wake::Cron {
            expr: SCHEDULE.into(),
            missed: MissedFirePolicy::Skip,
        },
        NewRun::new(
            QueueClass::BACKGROUND,
            APP,
            "ops",
            APP,
            json!({ "text": "Scheduled status check." }),
        ),
    );
    let kernel = Kernel::builder()
        .config(
            KernelConfig::default()
                .with_app_name(APP)
                .with_home(&home.0),
        )
        .run_store(Arc::new(InMemoryRunStore::new()))
        .process_store(Arc::new(InMemoryProcessStore::new()))
        .session_service(sessions)
        .agent(APP, runner)
        .trigger(trigger)
        .build()?;
    for trigger in kernel.inventory().triggers {
        println!(
            "trigger \"{}\": {} -> target {} on the {} queue, overlap {:?}",
            trigger.name,
            serde_json::to_string(&trigger.wake)?,
            trigger.target,
            trigger.queue,
            trigger.overlap
        );
    }

    let mut events = kernel.events();
    kernel.start().await?;
    println!("kernel started — no prompt is sent; waiting for the next occurrence\n");

    // Follow the event bus until the first process the schedule started finishes.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    let mut pid: Option<String> = None;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let Ok(Some(record)) = tokio::time::timeout(remaining, events.recv()).await else {
            println!("no scheduled process finished within 60 seconds");
            break;
        };
        match record.event {
            KernelEvent::Wake {
                source,
                key,
                outcome: Some(WakeOutcome::Spawned { pid: spawned, .. }),
                ..
            } if pid.is_none() => {
                println!("  wake    {source}");
                println!("          key {key}");
                println!("          -> spawned process {}", short(&spawned));
                pid = Some(spawned);
            }
            KernelEvent::Process {
                pid: changed,
                from,
                to,
                ..
            } if pid.as_deref() == Some(changed.as_str()) => {
                println!("  process {} {from:?} -> {to:?}", short(&changed));
                if to.is_terminal() {
                    break;
                }
            }
            _ => {}
        }
    }

    // A poisoned lock only means a tool panicked; the reports already recorded still read.
    let recorded = reports
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    println!("\nreports the agent recorded:");
    for report in recorded.values() {
        println!("  {report}");
    }
    if recorded.is_empty() {
        println!("  none");
    }

    println!("\nprocess table:");
    println!(
        "  {:<10} {:<26} {:<11} {:<10} {:>5} {:>5}",
        "PID", "KIND", "QUEUE", "STATE", "MODEL", "TOOLS"
    );
    for process in kernel.processes().ps(ProcessFilter::default()).await? {
        println!(
            "  {:<10} {:<26} {:<11} {:<10} {:>5} {:>5}",
            short(&process.meta.pid),
            process.meta.kind.to_string(),
            process.meta.queue.to_string(),
            format!("{:?}", process.run.state),
            process.view.model_calls,
            process.view.tool_calls
        );
    }

    kernel.stop().await?;
    println!("\nkernel stopped; with durable stores the next start would resume the schedule");
    Ok(())
}

fn short(pid: &str) -> &str {
    pid.get(..8).unwrap_or(pid)
}

/// Reads the health of three services. Fixed numbers, so the demo is repeatable.
struct CheckServices;

#[async_trait]
impl Tool for CheckServices {
    fn name(&self) -> &str {
        "check_services"
    }

    fn description(&self) -> &str {
        "Returns the current health of the api, postgres and queue services."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({ "type": "object", "properties": {} }))
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, _args: Value) -> adk_core::Result<Value> {
        Ok(json!({
            "services": [
                { "name": "api", "status": "ok", "p95_ms": 180 },
                { "name": "postgres", "status": "warn", "disk_used_pct": 91 },
                { "name": "queue", "status": "ok", "backlog": 12 }
            ]
        }))
    }
}

/// Records one status report per occurrence in a shared log.
struct RecordReport {
    reports: Arc<Mutex<BTreeMap<String, Value>>>,
}

#[async_trait]
impl Tool for RecordReport {
    fn name(&self) -> &str {
        "record_report"
    }

    fn description(&self) -> &str {
        "Records the status report for one scheduled occurrence."
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(json!({
            "type": "object",
            "properties": {
                "scheduled_for": { "type": "string" },
                "status": { "type": "string", "enum": ["ok", "attention"] },
                "summary": { "type": "string" }
            },
            "required": ["scheduled_for", "status", "summary"]
        }))
    }

    // Recording the same occurrence again replaces its report, so a recovered attempt may
    // repeat the call.
    fn effect(&self) -> ToolEffect {
        ToolEffect::Idempotent
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        let mut reports = self
            .reports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let occurrence = args["scheduled_for"]
            .as_str()
            .unwrap_or("unscheduled")
            .to_string();
        reports.insert(occurrence.clone(), args);
        Ok(json!({ "recorded": occurrence }))
    }
}

/// The delimiters the kernel puts around a wake's payload, one line of JSON between them.
const PAYLOAD_OPEN: &str = "<<<wake-payload\n";
const PAYLOAD_CLOSE: &str = "\nwake-payload>>>";

/// A model with no network: fixed rules in place of a language model. It reads the same
/// request a real model receives — the kernel's wake notice included — and answers with the
/// same tool calls.
struct RuleModel;

#[async_trait]
impl Llm for RuleModel {
    fn name(&self) -> &str {
        "offline-rules"
    }

    async fn generate_content(
        &self,
        request: LlmRequest,
        _stream: bool,
    ) -> adk_core::Result<LlmResponseStream> {
        let parts = || request.contents.iter().flat_map(|content| &content.parts);
        let answer = |tool: &str| {
            parts().find_map(|part| match part {
                Part::FunctionResponse {
                    function_response, ..
                } if function_response.name == tool => Some(function_response.response.clone()),
                _ => None,
            })
        };
        let call = |name: &str, args: Value| Part::FunctionCall {
            name: name.into(),
            args,
            id: Some(format!("offline-{name}")),
            thought_signature: None,
        };
        let text = |text: String| Part::Text { text };

        let wake = parts().filter_map(Part::text).find_map(wake_payload);
        let part = match (wake, answer("check_services"), answer("record_report")) {
            (None, _, _) => {
                text("No wake notice reached this turn, so there is nothing to do.".into())
            }
            (Some(_), None, _) => call("check_services", json!({})),
            (Some(wake), Some(health), None) => {
                let services = health["services"].as_array().cloned().unwrap_or_default();
                let flagged: Vec<String> = services
                    .iter()
                    .filter(|service| service["status"] != "ok")
                    .map(|service| {
                        format!(
                            "{} is {}",
                            service["name"].as_str().unwrap_or("?"),
                            service["status"].as_str().unwrap_or("?")
                        )
                    })
                    .collect();
                call(
                    "record_report",
                    json!({
                        "scheduled_for": wake["scheduled_for"],
                        "status": if flagged.is_empty() { "ok" } else { "attention" },
                        "summary": if flagged.is_empty() { "all services ok".to_string() } else { flagged.join("; ") },
                    }),
                )
            }
            (Some(wake), Some(_), Some(_)) => text(format!(
                "Recorded the status report for {}.",
                wake["scheduled_for"].as_str().unwrap_or("this occurrence")
            )),
        };

        let mut response = LlmResponse::new(Content {
            role: "model".into(),
            parts: vec![part],
        });
        response.finish_reason = Some(FinishReason::Stop);
        Ok(Box::pin(futures::stream::iter([Ok(response)])))
    }
}

/// The payload of the wake notice in `text`, when the kernel added one.
fn wake_payload(text: &str) -> Option<Value> {
    if !text.contains("[kernel wake ") {
        return None;
    }
    let start = text.find(PAYLOAD_OPEN)? + PAYLOAD_OPEN.len();
    let end = start + text[start..].find(PAYLOAD_CLOSE)?;
    serde_json::from_str(&text[start..end]).ok()
}
