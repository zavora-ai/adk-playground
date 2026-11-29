# Voice Order Desk — a spoken question answered by an agent

A customer asks about an order out loud. Whisper transcribes the recording on the Mac's own
GPU, and an agent answers by looking the order up with a tool.

```text
WAV file -> MlxSttProvider (Whisper on Metal) -> text -> LlmAgent -> lookup_order -> answer
```

## What This Shows

- **`MlxSttProvider`** — `adk-audio`'s `mlx` feature: Whisper speech-to-text on the Metal GPU
  through `mlx-rs`, with no audio leaving the machine
- **`SttProvider::transcribe`** — one `AudioFrame` in, one `Transcript` out; any sample rate
  and channel count is downmixed and resampled to 16 kHz mono
- **A tool the model calls** — `lookup_order`, written with `#[tool]`, is the only source of
  order facts
- **One session for the call** — the second question says "it", and the agent answers from
  the order it looked up in the first

## Flow

| Step | Who | What happens |
|------|-----|--------------|
| 1 | You | Pass one or more WAV files |
| 2 | `MlxSttProvider` | Transcribes each file in about a second |
| 3 | `Runner` | Sends the transcript to the agent as the user's message |
| 4 | Agent | Calls `lookup_order` when the question names an order, then answers |
| 5 | Example | Prints the transcript, the tool call and its result, and the answer |

## Prerequisites

- **Apple Silicon Mac** (`aarch64-apple-darwin`). On any other machine `MlxSttProvider`
  loads and `transcribe` returns an error that names the ONNX and cloud providers to use.
- **Rust 1.95+**, **cmake** and **Xcode** with its Metal toolchain: the `mlx-sys` build
  script compiles MLX and needs network access to fetch it.
- **`ANTHROPIC_API_KEY`** — the agent is `claude-sonnet-5-5`. Speech recognition needs no key.
- **About 1.6 GB of disk** for `mlx-community/whisper-large-v3-turbo`, downloaded from
  Hugging Face on the first run.

## Run

```bash
cd examples/voice_order_desk
cp .env.example .env        # add your ANTHROPIC_API_KEY
./make-samples.sh           # three spoken questions and a silent clip, made with `say`
cargo run -- audio/1-where-is-my-order.wav audio/2-when-did-it-ship.wav audio/3-another-order.wav
```

```text
[stt]   whisper-large-v3-turbo ready in 1.4s

[audio] audio/1-where-is-my-order.wav (4.0 s)
[stt]   heard in 1s: "Hi, where is my order? The order number is 4712."
[tool]  lookup_order({"order_number":"4712"})
[tool]  -> {"carrier":"DHL","expected_delivery":"2026-12-01","items":["Rust in Action (book)","USB-C dock"],"order_number":"4712","shipped_on":"2026-11-27","status":"shipped"}
[agent] Your order 4712 shipped on November 27 with DHL. It should arrive on December 1. It includes Rust in Action and a USB-C dock.

[audio] audio/2-when-did-it-ship.wav (2.3 s)
[stt]   heard in 1s: "When was it sent, and who is the carrier?"
[agent] It was sent on November 27, and the carrier is DHL.

[audio] audio/3-another-order.wav (2.3 s)
[stt]   heard in 1s: "And what about order 5521?"
[tool]  lookup_order({"order_number":"5521"})
[tool]  -> {"expected_ship":"2026-12-02","order_number":"5521","status":"processing"}
[agent] Order 5521 is still being processed and hasn't shipped yet. It's expected to ship on December 2.
```

The model's wording differs from run to run; the transcripts and tool calls do not.

### Hear it

`--speak` plays each question through the speakers and says each answer with the macOS
voice. The speaking is the system `say` command, not an ADK-Rust text-to-speech provider.

```bash
cargo run -- --speak audio/1-where-is-my-order.wav audio/2-when-did-it-ship.wav
```

### Your own recording

Any WAV file works in place of the samples:

```bash
cargo run -- ~/Desktop/my-question.wav
```

## Silence

`audio/4-silence.wav` is three seconds of silence. At the pinned ADK-Rust commit Whisper
answers it with a stock word, and the agent is asked about it:

```text
[audio] audio/4-silence.wav (3.0 s)
[stt]   heard in 942ms: "you"
```

[adk-rust#1559](https://github.com/zavora-ai/adk-rust/pull/1559) makes a silent window
yield an empty transcript. The example already skips the agent when nothing was said, so
moving the pin to a commit that includes it changes this output to:

```text
[stt]   heard in 11ms: ""
[agent] nothing was said, so the agent is not called
```

## Files

| File | Holds |
|------|-------|
| `src/main.rs` | The provider, the agent, the session and the loop over the recordings |
| `src/tools.rs` | `lookup_order`, a two-order stand-in for an order system |
| `make-samples.sh` | Writes the sample recordings to `audio/`, which is not committed |
