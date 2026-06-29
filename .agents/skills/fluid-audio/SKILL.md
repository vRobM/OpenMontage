---
name: fluid-audio
description: >
  Local audio AI on Apple Silicon via FluidAudio — ASR (speech-to-text), TTS (text-to-speech),
  speaker diarization, and voice activity detection. Runs entirely on-device using CoreML
  and the Apple Neural Engine. No API keys needed.
triggers:
  - transcribe audio
  - speech to text
  - text to speech
  - speaker diarization
  - who spoke when
  - voice activity detection
  - audio segmentation
  - local TTS
  - offline transcription
  - meeting transcription
  - speaker identification
mcp_server: fluid-audio
---

# FluidAudio — Local Audio AI on Apple Silicon

FluidAudio is a Swift SDK for fully local, low-latency audio AI on Apple devices.
Inference runs on the Apple Neural Engine (ANE) — minimal CPU, no GPU, no cloud.

## Capabilities

| Feature | Model | Speed | Languages |
|---------|-------|-------|-----------|
| **ASR (batch)** | Parakeet TDT v3 (0.6B) | ~190x RTFx on M4 Pro | 25 European + Japanese + Mandarin |
| **ASR (streaming)** | Parakeet EOU (120M) | Real-time | English |
| **TTS** | Kokoro 82M (ANE) | 3-11x RTFx | EN, ES, FR, HI, IT, JA, PT, ZH |
| **TTS (cloning)** | PocketTTS | Streaming | EN, DE, ES, FR, IT, PT |
| **Speaker diarization** | LS-EEND / Sortformer / Pyannote | Real-time | Any |
| **VAD** | Silero | Real-time | Any |

## When to Use in OpenMontage Pipelines

### Transcription (replaces Whisper/cloud ASR)
Use FluidAudio Parakeet for:
- **Meeting transcription** in `podcast-repurpose` and `talking-head` pipelines
- **Narration transcription** for subtitle generation
- **Source media analysis** in `clip-factory` and `hybrid` pipelines

优势: ~190x faster than real-time, runs locally, no API cost, 25 languages.

### TTS (replaces Piper/ElevenLabs/OpenAI TTS)
Use FluidAudio Kokoro for:
- **Narration generation** in `animated-explainer` and `cinematic` pipelines
- **Localized voiceover** in `localization-dub` pipeline
- **Quick drafts** when you don't need premium voice quality

优势: Free, offline, 9 languages, SSML support.

### Speaker Diarization (new capability)
Use FluidAudio for:
- **Meeting analysis** — who said what in podcast/interview footage
- **Multi-speaker content** — separate speakers in `clip-factory` pipeline
- **Speaker identification** — match speakers across clips

### Voice Activity Detection (new capability)
Use FluidAudio VAD for:
- **Automatic segmentation** — split long audio into speech/silence chunks
- **Content detection** — find speech sections in raw footage
- **Pacing analysis** — measure speech patterns for subtitle timing

## MCP Server Usage

The `fluid-audio` MCP server provides these tools:

```
transcribe(audio_file, model_version, streaming, word_timestamps, metadata, output_json)
tts(text, output_file, backend, language, clone_voice)
diarize(audio_file, mode, threshold, output_json, chunk_seconds, overlap_seconds)
vad(audio_file, streaming, threshold, min_silence_ms)
audio_info(audio_file)
multi_transcribe(audio_files, model_version)
sortformer_diarize(audio_file)
list_models()
```

### Quick Examples

**Transcribe a meeting:**
```
transcribe("meeting.wav", model_version="v3", word_timestamps=True)
```

**Generate narration:**
```
tts("Welcome to our explainer about quantum computing.", output_file="narration.wav", backend="kokoro-ane")
```

**Identify speakers:**
```
diarize("podcast.wav", mode="streaming", threshold=0.7)
```

**Find speech segments:**
```
vad("raw_footage.wav", streaming=False, threshold=0.5)
```

## CLI Usage (direct)

```bash
# Transcribe
fluidaudiocli transcribe audio.wav --model-version v3 --word-timestamps

# TTS
fluidaudiocli tts "Hello world" --output out.wav --backend kokoro-ane

# Diarization
fluidaudiocli process meeting.wav --mode streaming --threshold 0.6

# VAD
fluidaudiocli vad-analyze audio.wav --streaming

# Multi-file ASR
fluidaudiocli multi-stream file1.wav file2.wav file3.wav
```

## Installation

1. Build from source:
   ```bash
   git clone https://github.com/FluidInference/FluidAudio.git
   cd FluidAudio
   swift build -c release --product fluidaudiocli
   cp .build/release/fluidaudiocli ~/bin/
   ```

2. Models auto-download on first use from HuggingFace.

3. For offline use, pre-download models or set `REGISTRY_URL` to a mirror.

## Integration with OpenMontage Tool Registry

FluidAudio tools register as:
- `capability: "transcription"` — ASR via Parakeet
- `capability: "tts"` — TTS via Kokoro/PocketTTS
- `capability: "speaker_diarization"` — speaker separation
- `capability: "voice_activity_detection"` — VAD

These can be used as alternatives to cloud ASR/TTS in any pipeline that supports them.
The agent should prefer FluidAudio when:
- The user wants free/offline processing
- Speed matters (190x RTFx)
- Privacy matters (no data leaves the device)
- Apple Silicon is available

## Quality Notes

- Parakeet TDT v3 is competitive with Whisper for accuracy
- Kokoro TTS quality is good but not premium (use ElevenLabs for hero voiceover)
- Speaker diarization works well for 2-4 speakers; degrades with many overlapping voices
- All processing is on-device — no network latency after model download
