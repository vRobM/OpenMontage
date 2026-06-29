"""FluidAudio — local ASR, TTS, VAD, and speaker diarization on Apple Silicon.

Wraps the fluidaudiocli binary for on-device audio AI via CoreML/ANE.
No API keys needed. Models auto-download from HuggingFace on first use.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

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


class FluidAudioASR(BaseTool):
    """Automatic Speech Recognition via FluidAudio Parakeet TDT."""

    name = "fluid_audio_asr"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "transcription"
    provider = "fluidinference"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:fluidaudiocli"]
    install_instructions = (
        "Build from source: git clone https://github.com/FluidInference/FluidAudio.git && "
        "cd FluidAudio && swift build -c release --product fluidaudiocli && "
        "cp .build/release/fluidaudiocli ~/bin/"
    )

    agent_skills = ["fluid-audio", "speech-to-text"]

    capabilities = [
        "transcribe",
        "word_timestamps",
        "streaming",
        "multilingual",
        "batch_transcription",
    ]

    input_schema = {
        "type": "object",
        "required": ["input_path"],
        "properties": {
            "input_path": {"type": "string", "description": "Path to audio file"},
            "model_version": {
                "type": "string",
                "enum": ["v2", "v3"],
                "default": "v3",
                "description": "v3 = multilingual (25 languages), v2 = English-only (highest recall)",
            },
            "streaming": {"type": "boolean", "default": False},
            "word_timestamps": {"type": "boolean", "default": False},
            "metadata": {"type": "boolean", "default": False},
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "language": {"type": "string"},
            "duration_seconds": {"type": "number"},
            "segments": {"type": "array"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=2048,
        vram_mb=0,
        disk_mb=800,
        network_required=True,  # first run downloads models
    )

    retry_policy = RetryPolicy(max_retries=1)
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["input_path", "model_version"]
    side_effects = ["writes transcript JSON to output directory"]
    best_for = [
        "meeting transcription",
        "narration transcription",
        "multilingual ASR",
        "fast offline transcription",
    ]
    not_good_for = ["streaming real-time ASR in production", "very noisy audio"]
    user_visible_verification = [
        "Check transcript text against source audio",
        "Verify word timestamps align with speech",
    ]

    def get_status(self) -> ToolStatus:
        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        # Check PATH and common install locations
        if shutil.which(cli) or Path.home().joinpath("bin/fluidaudiocli").exists():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 30.0  # ~190x RTFx, conservative

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        input_path = inputs["input_path"]
        model_version = inputs.get("model_version", "v3")
        streaming = inputs.get("streaming", False)
        word_timestamps = inputs.get("word_timestamps", False)
        metadata = inputs.get("metadata", False)

        if not Path(input_path).exists():
            return ToolResult(success=False, error=f"Input file not found: {input_path}")

        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        if not shutil.which(cli):
            cli = str(Path.home() / "bin" / "fluidaudiocli")
        cmd = [cli, "transcribe", input_path, "--model-version", model_version]
        if streaming:
            cmd.append("--streaming")
        if word_timestamps:
            cmd.append("--word-timestamps")
        if metadata:
            cmd.append("--metadata")

        start = time.time()
        try:
            result = self.run_command(cmd, timeout=600)
            elapsed = time.time() - start

            # Parse output — fluidaudiocli prints text to stdout
            text = result.stdout.strip()

            return ToolResult(
                success=True,
                data={
                    "text": text,
                    "model_version": model_version,
                    "streaming": streaming,
                    "input_path": input_path,
                },
                duration_seconds=round(elapsed, 2),
            )
        except subprocess.CalledProcessError as e:
            return ToolResult(
                success=False,
                error=f"ASR failed: {e.stderr or e.stdout}",
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


class FluidAudioTTS(BaseTool):
    """Text-to-speech via FluidAudio Kokoro or PocketTTS."""

    name = "fluid_audio_tts"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "tts"
    provider = "fluidinference"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:fluidaudiocli"]
    install_instructions = (
        "Build from source: git clone https://github.com/FluidInference/FluidAudio.git && "
        "cd FluidAudio && swift build -c release --product fluidaudiocli && "
        "cp .build/release/fluidaudiocli ~/bin/"
    )

    agent_skills = ["fluid-audio", "text-to-speech"]

    capabilities = [
        "tts",
        "voice_cloning",
        "multilingual",
        "streaming",
        "ssml",
    ]

    input_schema = {
        "type": "object",
        "required": ["text"],
        "properties": {
            "text": {"type": "string", "description": "Text to synthesize"},
            "output_path": {"type": "string", "description": "Output WAV file path"},
            "backend": {
                "type": "string",
                "enum": ["kokoro-ane", "kokoro", "pocket"],
                "default": "kokoro-ane",
                "description": "kokoro-ane = fast ANE, pocket = streaming + voice cloning",
            },
            "language": {
                "type": "string",
                "description": "Language pack for PocketTTS (english, spanish, german, etc.)",
            },
            "clone_voice": {
                "type": "string",
                "description": "Path to audio sample for voice cloning (PocketTTS only)",
            },
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "output_path": {"type": "string"},
            "duration_seconds": {"type": "number"},
            "backend": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=1024,
        vram_mb=0,
        disk_mb=500,
        network_required=True,
    )

    retry_policy = RetryPolicy(max_retries=1)
    resume_support = ResumeSupport.NONE
    idempotency_key_fields = ["text", "backend", "language"]
    side_effects = ["writes WAV audio file"]
    best_for = [
        "narration generation",
        "voice cloning from samples",
        "free offline TTS",
        "multilingual voiceover",
    ]
    not_good_for = ["premium hero voiceover (use ElevenLabs)", "singing"]
    user_visible_verification = [
        "Listen to output WAV for naturalness",
        "Verify pronunciation of technical terms",
    ]

    def get_status(self) -> ToolStatus:
        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        # Check PATH and common install locations
        if shutil.which(cli) or Path.home().joinpath("bin/fluidaudiocli").exists():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0  # local, free

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 10.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        text = inputs["text"]
        output_path = inputs.get("output_path", "fluid_audio_tts.wav")
        backend = inputs.get("backend", "kokoro-ane")
        language = inputs.get("language")
        clone_voice = inputs.get("clone_voice")

        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        if not shutil.which(cli):
            cli = str(Path.home() / "bin" / "fluidaudiocli")
        cmd = [cli, "tts", text, "--output", output_path, "--backend", backend]
        if language:
            cmd.extend(["--language", language])
        if clone_voice:
            cmd.extend(["--clone-voice", clone_voice])

        start = time.time()
        try:
            result = self.run_command(cmd, timeout=300)
            elapsed = time.time() - start

            return ToolResult(
                success=True,
                data={
                    "output_path": output_path,
                    "backend": backend,
                    "text": text,
                    "language": language,
                    "voice_cloned": clone_voice is not None,
                },
                artifacts=[output_path],
                duration_seconds=round(elapsed, 2),
            )
        except subprocess.CalledProcessError as e:
            return ToolResult(
                success=False,
                error=f"TTS failed: {e.stderr or e.stdout}",
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


class FluidAudioDiarizer(BaseTool):
    """Speaker diarization via FluidAudio LS-EEND, Sortformer, or Pyannote."""

    name = "fluid_audio_diarizer"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "speaker_diarization"
    provider = "fluidinference"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.STOCHASTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:fluidaudiocli"]
    install_instructions = (
        "Build from source: git clone https://github.com/FluidInference/FluidAudio.git && "
        "cd FluidAudio && swift build -c release --product fluidaudiocli && "
        "cp .build/release/fluidaudiocli ~/bin/"
    )

    agent_skills = ["fluid-audio"]

    capabilities = [
        "diarize",
        "speaker_identification",
        "streaming_diarization",
        "offline_diarization",
    ]

    input_schema = {
        "type": "object",
        "required": ["input_path"],
        "properties": {
            "input_path": {"type": "string", "description": "Path to audio file"},
            "mode": {
                "type": "string",
                "enum": ["streaming", "offline"],
                "default": "streaming",
                "description": "streaming = LS-EEND real-time, offline = VBx clustering",
            },
            "threshold": {
                "type": "number",
                "default": 0.6,
                "description": "Detection threshold (0.0-1.0)",
            },
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "segments": {"type": "array"},
            "speaker_count": {"type": "integer"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=2048,
        vram_mb=0,
        disk_mb=800,
        network_required=True,
    )

    retry_policy = RetryPolicy(max_retries=1)
    resume_support = ResumeSupport.FROM_START
    idempotency_key_fields = ["input_path", "mode", "threshold"]
    side_effects = []
    best_for = [
        "meeting speaker separation",
        "multi-speaker content analysis",
        "podcast speaker identification",
    ]
    not_good_for = ["more than 10 speakers (LS-EEND)", "more than 4 speakers (Sortformer)"]

    def get_status(self) -> ToolStatus:
        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        # Check PATH and common install locations
        if shutil.which(cli) or Path.home().joinpath("bin/fluidaudiocli").exists():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 60.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        input_path = inputs["input_path"]
        mode = inputs.get("mode", "streaming")
        threshold = inputs.get("threshold", 0.6)

        if not Path(input_path).exists():
            return ToolResult(success=False, error=f"Input file not found: {input_path}")

        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        if not shutil.which(cli):
            cli = str(Path.home() / "bin" / "fluidaudiocli")
        cmd = [cli, "process", input_path, "--mode", mode, "--threshold", str(threshold)]

        start = time.time()
        try:
            result = self.run_command(cmd, timeout=600)
            elapsed = time.time() - start

            return ToolResult(
                success=True,
                data={
                    "output": result.stdout,
                    "mode": mode,
                    "threshold": threshold,
                    "input_path": input_path,
                },
                duration_seconds=round(elapsed, 2),
            )
        except subprocess.CalledProcessError as e:
            return ToolResult(
                success=False,
                error=f"Diarization failed: {e.stderr or e.stdout}",
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))


class FluidAudioVAD(BaseTool):
    """Voice Activity Detection via FluidAudio Silero VAD."""

    name = "fluid_audio_vad"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "voice_activity_detection"
    provider = "fluidinference"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["cmd:fluidaudiocli"]
    install_instructions = (
        "Build from source: git clone https://github.com/FluidInference/FluidAudio.git && "
        "cd FluidAudio && swift build -c release --product fluidaudiocli && "
        "cp .build/release/fluidaudiocli ~/bin/"
    )

    agent_skills = ["fluid-audio"]

    capabilities = [
        "voice_activity_detection",
        "speech_segmentation",
        "silence_detection",
    ]

    input_schema = {
        "type": "object",
        "required": ["input_path"],
        "properties": {
            "input_path": {"type": "string", "description": "Path to audio file"},
            "streaming": {"type": "boolean", "default": False},
            "threshold": {"type": "number", "default": 0.5},
            "min_silence_ms": {"type": "integer", "default": 400},
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "segments": {"type": "array"},
            "speech_ratio": {"type": "number"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1,
        ram_mb=512,
        vram_mb=0,
        disk_mb=200,
        network_required=True,
    )

    retry_policy = RetryPolicy(max_retries=1)
    resume_support = ResumeSupport.NONE
    idempotency_key_fields = ["input_path", "threshold"]
    side_effects = []
    best_for = [
        "automatic audio segmentation",
        "speech/silence detection",
        "content pacing analysis",
    ]

    def get_status(self) -> ToolStatus:
        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        # Check PATH and common install locations
        if shutil.which(cli) or Path.home().joinpath("bin/fluidaudiocli").exists():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 15.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        input_path = inputs["input_path"]
        streaming = inputs.get("streaming", False)
        threshold = inputs.get("threshold", 0.5)
        min_silence_ms = inputs.get("min_silence_ms", 400)

        if not Path(input_path).exists():
            return ToolResult(success=False, error=f"Input file not found: {input_path}")

        cli = os.environ.get("FLUIDAUDIO_CLI", "fluidaudiocli")
        if not shutil.which(cli):
            cli = str(Path.home() / "bin" / "fluidaudiocli")
        cmd = [cli, "vad-analyze", input_path]
        if streaming:
            cmd.append("--streaming")
        cmd.extend(["--threshold", str(threshold)])
        cmd.extend(["--min-silence-ms", str(min_silence_ms)])

        start = time.time()
        try:
            result = self.run_command(cmd, timeout=300)
            elapsed = time.time() - start

            return ToolResult(
                success=True,
                data={
                    "output": result.stdout,
                    "streaming": streaming,
                    "threshold": threshold,
                    "input_path": input_path,
                },
                duration_seconds=round(elapsed, 2),
            )
        except subprocess.CalledProcessError as e:
            return ToolResult(
                success=False,
                error=f"VAD failed: {e.stderr or e.stdout}",
            )
        except Exception as e:
            return ToolResult(success=False, error=str(e))
