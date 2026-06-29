#!/usr/bin/env python3
"""
FluidAudio MCP Server

Wraps the FluidAudio CLI (swift) for ASR, TTS, VAD, and speaker diarization
on Apple Silicon via the Apple Neural Engine.

Requires: fluidaudiocli binary in PATH or FLUIDAUDIO_CLI env var.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "fluid-audio",
    instructions="Local audio AI on Apple Silicon — ASR, TTS, VAD, speaker diarization via CoreML/ANE. No API keys needed.",
)

FLUIDAUDIO_CLI = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")


def _run(args: list[str], timeout: int = 300) -> dict:
    """Run a fluidaudiocli command and return parsed output."""
    cmd = [FLUIDAUDIO_CLI] + args
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }
    except FileNotFoundError:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"fluidaudiocli not found at {FLUIDAUDIO_CLI}. Install from https://github.com/FluidInference/FluidAudio",
            "returncode": -1,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Command timed out after {timeout}s",
            "returncode": -1,
        }


# ── ASR / Transcription ──────────────────────────────────────────────────────


@mcp.tool()
def transcribe(
    audio_file: str,
    model_version: str = "v3",
    streaming: bool = False,
    word_timestamps: bool = False,
    metadata: bool = False,
    output_json: str | None = None,
) -> str:
    """Transcribe an audio file using Parakeet TDT ASR (batch or streaming).

    Args:
        audio_file: Path to the audio file (WAV, MP3, etc.)
        model_version: ASR model — v3 (multilingual, 25 languages) or v2 (English-only, highest recall)
        streaming: Use streaming mode with chunk simulation
        word_timestamps: Include word-level timestamps
        metadata: Show confidence, start time, and end time
        output_json: Optional path to save full transcription as JSON
    """
    args = ["transcribe", audio_file]
    if streaming:
        args.append("--streaming")
    if word_timestamps:
        args.append("--word-timestamps")
    if metadata:
        args.append("--metadata")
    if model_version:
        args.extend(["--model-version", model_version])
    if output_json:
        args.extend(["--output-json", output_json])

    result = _run(args, timeout=600)
    if result["success"]:
        return result["stdout"]
    return f"ASR failed (exit {result['returncode']}):\n{result['stderr']}"


# ── Text-to-Speech ───────────────────────────────────────────────────────────


@mcp.tool()
def tts(
    text: str,
    output_file: str = "fluidaudio_tts.wav",
    backend: str = "kokoro-ane",
    language: str | None = None,
    clone_voice: str | None = None,
) -> str:
    """Generate speech from text using FluidAudio TTS.

    Args:
        text: Text to synthesize
        output_file: Output WAV file path
        backend: TTS backend — kokoro-ane (fast, ANE), pocket (streaming, voice cloning), or kokoro (CPU+GPU)
        language: Language pack for PocketTTS (english, spanish, german, italian, portuguese, french_24l)
        clone_voice: Path to audio sample for voice cloning (PocketTTS only)
    """
    args = ["tts", text, "--output", output_file, "--backend", backend]
    if language:
        args.extend(["--language", language])
    if clone_voice:
        args.extend(["--clone-voice", clone_voice])

    result = _run(args, timeout=300)
    if result["success"]:
        return f"TTS generated: {output_file}\n{result['stdout']}"
    return f"TTS failed (exit {result['returncode']}):\n{result['stderr']}"


# ── Speaker Diarization ──────────────────────────────────────────────────────


@mcp.tool()
def diarize(
    audio_file: str,
    mode: str = "streaming",
    threshold: float = 0.6,
    output_json: str | None = None,
    chunk_seconds: float | None = None,
    overlap_seconds: float | None = None,
) -> str:
    """Run speaker diarization on an audio file — identifies who spoke when.

    Args:
        audio_file: Path to the audio file
        mode: streaming (real-time, LS-EEND) or offline (batch, VBx clustering)
        threshold: Detection threshold (0.0-1.0). Higher = fewer false speaker splits
        output_json: Optional path to save results as JSON
        chunk_seconds: Chunk duration for streaming mode (default: auto)
        overlap_seconds: Overlap duration for streaming mode (default: auto)
    """
    args = ["process", audio_file, "--mode", mode, "--threshold", str(threshold)]
    if output_json:
        args.extend(["--output", output_json])
    if chunk_seconds is not None:
        args.extend(["--chunk-seconds", str(chunk_seconds)])
    if overlap_seconds is not None:
        args.extend(["--overlap-seconds", str(overlap_seconds)])

    result = _run(args, timeout=600)
    if result["success"]:
        return result["stdout"]
    return f"Diarization failed (exit {result['returncode']}):\n{result['stderr']}"


# ── Voice Activity Detection ─────────────────────────────────────────────────


@mcp.tool()
def vad(
    audio_file: str,
    streaming: bool = False,
    threshold: float = 0.5,
    min_silence_ms: int = 400,
) -> str:
    """Detect voice activity in audio — find speech segments and silences.

    Args:
        audio_file: Path to the audio file
        streaming: Use streaming mode simulation (real-time-like)
        threshold: Speech probability threshold (0.0-1.0)
        min_silence_ms: Minimum silence duration to split segments (ms)
    """
    args = ["vad-analyze", audio_file]
    if streaming:
        args.append("--streaming")
    args.extend(["--threshold", str(threshold)])
    args.extend(["--min-silence-ms", str(min_silence_ms)])

    result = _run(args, timeout=300)
    if result["success"]:
        return result["stdout"]
    return f"VAD failed (exit {result['returncode']}):\n{result['stderr']}"


# ── Audio Info ───────────────────────────────────────────────────────────────


@mcp.tool()
def audio_info(audio_file: str) -> str:
    """Get audio file metadata (duration, format, sample rate, channels).

    Args:
        audio_file: Path to the audio file
    """
    import shutil

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return "ffprobe not found. Install FFmpeg first."

    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        audio_file,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            data = json.loads(result.stdout)
            fmt = data.get("format", {})
            streams = data.get("streams", [])
            audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

            info = {
                "duration_seconds": float(fmt.get("duration", 0)),
                "format": fmt.get("format_name", "unknown"),
                "sample_rate": int(audio_stream.get("sample_rate", 0)),
                "channels": audio_stream.get("channels", 0),
                "codec": audio_stream.get("codec_name", "unknown"),
                "bitrate": int(fmt.get("bit_rate", 0)),
            }
            return json.dumps(info, indent=2)
        return f"ffprobe failed: {result.stderr}"
    except Exception as e:
        return f"Error: {e}"


# ── Multi-file Transcription ─────────────────────────────────────────────────


@mcp.tool()
def multi_transcribe(
    audio_files: list[str],
    model_version: str = "v3",
) -> str:
    """Transcribe multiple audio files in parallel.

    Args:
        audio_files: List of audio file paths
        model_version: ASR model version (v3 or v2)
    """
    args = ["multi-stream"] + audio_files + ["--model-version", model_version]
    result = _run(args, timeout=600)
    if result["success"]:
        return result["stdout"]
    return f"Multi-stream ASR failed (exit {result['returncode']}):\n{result['stderr']}"


# ── Sortformer Diarization ───────────────────────────────────────────────────


@mcp.tool()
def sortformer_diarize(audio_file: str) -> str:
    """Run Sortformer end-to-end neural diarization (4 speakers max, best identity stability).

    Args:
        audio_file: Path to the audio file
    """
    result = _run(["sortformer", audio_file], timeout=600)
    if result["success"]:
        return result["stdout"]
    return f"Sortformer failed (exit {result['returncode']}):\n{result['stderr']}"


# ── Check Available Models ───────────────────────────────────────────────────


@mcp.tool()
def list_models() -> str:
    """List available FluidAudio models and their status."""
    cache_dir = Path.home() / ".cache" / "fluidaudio" / "Models"
    if not cache_dir.exists():
        return "No models cached yet. Models download on first use."

    models = []
    for model_dir in sorted(cache_dir.rglob("*.mlmodelc")):
        models.append(str(model_dir.relative_to(cache_dir)))

    if not models:
        return "No CoreML models found in cache. Models download on first use."

    return "Cached CoreML models:\n" + "\n".join(f"  - {m}" for m in models)


if __name__ == "__main__":
    mcp.run()
