#!/usr/bin/env bash
# Writes three spoken questions and one silent clip to audio/ with the macOS `say` voice,
# as 16 kHz mono WAV. Any WAV recording works in their place.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p audio

speak() {
  local name="$1" voice="$2" text="$3"
  say -v "$voice" -o "audio/$name.aiff" "$text"
  afconvert -f WAVE -d LEI16@16000 -c 1 "audio/$name.aiff" "audio/$name.wav"
  rm "audio/$name.aiff"
}

speak 1-where-is-my-order Samantha "Hi, where is my order? The order number is four seven one two."
speak 2-when-did-it-ship Samantha "When was it sent, and who is the carrier?"
speak 3-another-order Daniel "And what about order five five two one?"

# Three seconds of silence, as a WAV header and zeroed samples.
python3 - <<'PY'
import wave
with wave.open("audio/4-silence.wav", "wb") as clip:
    clip.setnchannels(1)
    clip.setsampwidth(2)
    clip.setframerate(16000)
    clip.writeframes(b"\x00\x00" * 16000 * 3)
PY
ls -1 audio
