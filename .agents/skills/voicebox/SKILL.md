---
name: voicebox
description: >
  Local AI voice studio — TTS with voice cloning, transcription, and voice profiles.
  Speaks in cloned voices via MCP. Replaces cloud TTS for hero voiceover when premium
  voice quality and voice cloning matter.
triggers:
  - speak text
  - voice clone
  - text to speech
  - transcribe audio
  - voice profile
  - dictation
  - voice studio
  - voice matching
  - clone voice
  - speech generation
mcp_server: voicebox
---

# Voicebox — Local AI Voice Studio

Voicebox is a Tauri desktop app with a built-in MCP server for voice I/O.
Local-first: TTS engines (Kokoro, Chatterbox, Qwen3-TTS), Whisper STT,
and voice cloning — all on-device.

## Capabilities

| Feature | Engines | Notes |
|---------|---------|-------|
| **TTS (voice cloning)** | Kokoro, Chatterbox, Chatterbox Turbo, Qwen3-TTS | Clone any voice from samples |
| **TTS (preset voices)** | LuxTTS, TADA, Qwen CustomVoice | High-quality preset voices |
| **Transcription** | Whisper, Whisper Turbo | PyTorch or MLX on Apple Silicon |
| **Voice profiles** | Cloned + presets | Per-client voice bindings |
| **Global hotkey** | System-wide | Press-and-hold dictation |

## When to Use in OpenMontage Pipelines

### Hero Voiceover (replaces ElevenLabs/OpenAI TTS)
Use Voicebox for:
- **Narration** in `animated-explainer`, `cinematic`, and `avatar-spokesperson` pipelines
- **Character voices** in `character-animation` pipeline
- **Brand-consistent voice** across a series of videos

Advantage: Local, no API cost, voice cloning from samples, premium quality.

### Transcription (replaces WhisperX/cloud ASR)
Use Voicebox for:
- **Meeting transcription** in `podcast-repurpose` and `talking-head` pipelines
- **Source media transcription** for subtitle generation
- **Multi-language content** analysis

Advantage: Local Whisper with MLX acceleration on Apple Silicon.

### Voice Matching
Use Voicebox for:
- **Consistent narrator** across multiple videos in a series
- **Character voice matching** for animated content
- **Localization** with the same voice in different languages

## MCP Server Usage

The `voicebox` MCP server provides these tools:

```
voicebox.speak(text, profile, engine, personality, language)
voicebox.transcribe(audio)  # base64 or file path
voicebox.list_captures(offset, limit)
voicebox.list_profiles()
```

### Quick Examples

**Speak with a voice profile:**
```
voicebox.speak(text="Welcome to our explainer.", profile="narrator-cloned")
```

**Transcribe audio:**
```
voicebox.transcribe(audio="/path/to/meeting.wav")
```

**List available voices:**
```
voicebox.list_profiles()
```

**List recent captures:**
```
voicebox.list_captures(limit=10)
```

## Integration with OpenMontage Tool Registry

Voicebox tools register as:
- `capability: "tts"` — voice cloning TTS via Kokoro/Chatterbox
- `capability: "transcription"` — Whisper transcription

These can be used as alternatives to cloud TTS/ASR in any pipeline that supports them.
The agent should prefer Voicebox when:
- Voice cloning is needed (clone a specific person's voice)
- Premium voice quality matters (hero narration)
- Privacy matters (no data leaves the device)
- The Voicebox app is running

## Setup

1. Install Voicebox from https://github.com/jamiepine/voicebox
2. Launch the app — MCP server starts automatically
3. Create voice profiles in Settings → Voice Profiles
4. The MCP server is available at `http://127.0.0.1:17493/mcp`

## Quality Notes

- Voice cloning quality depends on sample duration (30s+ recommended)
- Kokoro and Chatterbox produce natural-sounding speech
- Whisper transcription is competitive with cloud ASR
- Global hotkey dictation enables system-wide voice input
