"""Voicebox — local AI voice studio with TTS, voice cloning, and transcription.

Uses the Voicebox desktop app's REST API for voice cloning TTS and Whisper transcription.
Requires Voicebox app running. No API keys needed.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import requests

from tools.base_tool import (
    BaseTool,
    DependencyError,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ResumeSupport,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)


VOICEBOX_BASE_URL = os.environ.get("VOICEBOX_URL", "http://127.0.0.1:17493")
VOICEBOX_CLIENT_ID = os.environ.get("VOICEBOX_CLIENT_ID", "openmontage")


def _voicebox_headers() -> dict[str, str]:
    return {
        "X-Voicebox-Client-Id": VOICEBOX_CLIENT_ID,
        "Content-Type": "application/json",
    }


def _voicebox_available() -> bool:
    """Check if Voicebox backend is reachable."""
    try:
        resp = requests.get(
            f"{VOICEBOX_BASE_URL}/health",
            headers=_voicebox_headers(),
            timeout=3,
        )
        return resp.status_code == 200
    except Exception:
        return False


class VoiceboxTTS(BaseTool):
    """Text-to-speech with voice cloning via Voicebox."""

    name = "voicebox_tts"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "tts"
    provider = "voicebox"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:voicebox-mcp"]
    install_instructions = (
        "Install Voicebox from https://github.com/jamiepine/voicebox. "
        "Launch the app — MCP server starts automatically at http://127.0.0.1:17493"
    )

    agent_skills = ["voicebox", "text-to-speech"]

    capabilities = [
        "tts",
        "voice_cloning",
        "voice_profiles",
        "multiple_engines",
    ]

    input_schema = {
        "type": "object",
        "required": ["text"],
        "properties": {
            "text": {"type": "string", "description": "Text to synthesize"},
            "output_path": {"type": "string", "description": "Output audio file path"},
            "profile": {
                "type": "string",
                "description": "Voice profile name (cloned or preset)",
            },
            "engine": {
                "type": "string",
                "enum": ["kokoro", "chatterbox", "chatterbox-turbo", "qwen3-tts", "lux", "tada"],
                "description": "TTS engine to use",
            },
            "personality": {"type": "string", "description": "Voice personality variant"},
            "language": {"type": "string", "description": "Language code"},
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "output_path": {"type": "string"},
            "generation_id": {"type": "string"},
            "profile": {"type": "string"},
            "engine": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=2048,
        vram_mb=0,
        disk_mb=500,
        network_required=False,
    )

    retry_policy = RetryPolicy(max_retries=2, retryable_errors=["ConnectionError"])
    resume_support = ResumeSupport.NONE
    idempotency_key_fields = ["text", "profile", "engine"]
    side_effects = ["writes audio file to output_path"]
    best_for = [
        "hero voiceover with cloned voice",
        "premium narration",
        "voice matching across video series",
        "character voices",
    ]
    not_good_for = [
        "batch TTS at scale (use FluidAudio/Piper)",
        "when Voicebox app is not running",
    ]
    user_visible_verification = [
        "Listen to output for naturalness and voice match",
        "Verify pronunciation of technical terms",
    ]

    def get_status(self) -> ToolStatus:
        # Check if Voicebox app is installed and backend is running
        app_path = "/Applications/Voicebox.app"
        if not os.path.exists(app_path):
            return ToolStatus.UNAVAILABLE
        if not _voicebox_available():
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0  # local, free

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 15.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        text = inputs["text"]
        output_path = inputs.get("output_path", "voicebox_tts.wav")
        profile = inputs.get("profile")
        engine = inputs.get("engine")
        personality = inputs.get("personality")
        language = inputs.get("language")

        if not _voicebox_available():
            return ToolResult(
                success=False,
                error="Voicebox backend not running. Launch Voicebox.app first.",
            )

        # Build speak request
        payload: dict[str, Any] = {"text": text}
        if profile:
            payload["profile"] = profile
        if engine:
            payload["engine"] = engine
        if personality:
            payload["personality"] = personality
        if language:
            payload["language"] = language

        start = time.time()
        try:
            # Start generation
            resp = requests.post(
                f"{VOICEBOX_BASE_URL}/speak",
                headers=_voicebox_headers(),
                json=payload,
                timeout=30,
            )
            resp.raise_for_status()
            gen_data = resp.json()
            gen_id = gen_data.get("generation_id")

            if not gen_id:
                return ToolResult(
                    success=False,
                    error=f"No generation_id returned: {gen_data}",
                )

            # Poll until complete (max 120s)
            for _ in range(240):
                time.sleep(0.5)
                poll_resp = requests.get(
                    f"{VOICEBOX_BASE_URL}/generations/{gen_id}",
                    headers=_voicebox_headers(),
                    timeout=10,
                )
                poll_resp.raise_for_status()
                status = poll_resp.json()

                if status.get("status") == "completed":
                    # Download the audio
                    audio_url = status.get("audio_url") or status.get("output_path")
                    if audio_url:
                        if audio_url.startswith("http"):
                            audio_resp = requests.get(audio_url, timeout=30)
                            Path(output_path).write_bytes(audio_resp.content)
                        else:
                            shutil.copy2(audio_url, output_path)

                    elapsed = time.time() - start
                    return ToolResult(
                        success=True,
                        data={
                            "output_path": output_path,
                            "generation_id": gen_id,
                            "profile": profile,
                            "engine": engine or "default",
                            "text": text,
                        },
                        artifacts=[output_path],
                        duration_seconds=round(elapsed, 2),
                    )

                if status.get("status") == "failed":
                    return ToolResult(
                        success=False,
                        error=f"Generation failed: {status.get('error', 'unknown')}",
                    )

            return ToolResult(
                success=False,
                error="Generation timed out after 120s",
            )

        except requests.RequestException as e:
            return ToolResult(success=False, error=f"Voicebox API error: {e}")
        except Exception as e:
            return ToolResult(success=False, error=str(e))


class VoiceboxTranscriber(BaseTool):
    """Transcription via Voicebox Whisper."""

    name = "voicebox_transcriber"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "transcription"
    provider = "voicebox"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:voicebox-mcp"]
    install_instructions = (
        "Install Voicebox from https://github.com/jamiepine/voicebox. "
        "Launch the app — MCP server starts automatically."
    )

    agent_skills = ["voicebox", "speech-to-text"]

    capabilities = ["transcribe", "whisper"]

    input_schema = {
        "type": "object",
        "required": ["input_path"],
        "properties": {
            "input_path": {"type": "string", "description": "Path to audio file"},
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "segments": {"type": "array"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=2048,
        vram_mb=0,
        disk_mb=500,
        network_required=False,
    )

    retry_policy = RetryPolicy(max_retries=1)
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["input_path"]
    side_effects = []
    best_for = [
        "quick transcription via local Whisper",
    ]

    def get_status(self) -> ToolStatus:
        if not os.path.exists("/Applications/Voicebox.app"):
            return ToolStatus.UNAVAILABLE
        if not _voicebox_available():
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 30.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        input_path = inputs["input_path"]

        if not Path(input_path).exists():
            return ToolResult(success=False, error=f"Input file not found: {input_path}")

        if not _voicebox_available():
            return ToolResult(
                success=False,
                error="Voicebox backend not running. Launch Voicebox.app first.",
            )

        import base64

        start = time.time()
        try:
            # Read audio as base64
            audio_bytes = Path(input_path).read_bytes()
            audio_b64 = base64.b64encode(audio_bytes).decode()

            resp = requests.post(
                f"{VOICEBOX_BASE_URL}/transcribe",
                headers=_voicebox_headers(),
                json={"audio": audio_b64},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed = time.time() - start

            return ToolResult(
                success=True,
                data={
                    "text": data.get("text", ""),
                    "segments": data.get("segments", []),
                    "input_path": input_path,
                },
                duration_seconds=round(elapsed, 2),
            )
        except requests.RequestException as e:
            return ToolResult(success=False, error=f"Voicebox API error: {e}")
        except Exception as e:
            return ToolResult(success=False, error=str(e))
