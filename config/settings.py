# config/settings.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Project Root ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

# ── Model Registry ───────────────────────────────────────────────────────────
# Single source of truth for all models in the 4-model routing system.
# Keys align with the category labels returned by the phi3 intent classifier.
MODEL_REGISTRY = {
    "chitchat": {
        "name":           "phi3:mini",
        "role":           "Intent classification and simple chitchat. Always fast.",
        "context_window": 4096,
        "temperature":    0.6,
        "max_tokens":     256,
        "is_primary":     False,
    },
    "reasoning": {
        "name":           "qwen2.5:7b-instruct-q4_K_M",
        "role":           "Primary reasoning and full Jarvis personality.",
        "context_window": 4096,
        "temperature":    0.6,
        "max_tokens":     512,
        "is_primary":     True,
    },
    "coding": {
        "name":           "deepseek-coder-v2:16b",
        "role":           "All coding-related tasks only.",
        "context_window": 4096,
        "temperature":    0.2,
        "max_tokens":     1024,
        "is_primary":     False,
    },
    "summarization": {
        "name":           "llama3.1:8b",
        "role":           "Fallback model and memory summarization tasks.",
        "context_window": 4096,
        "temperature":    0.5,
        "max_tokens":     512,
        "is_primary":     False,
    },
}

# ── Ollama / LLM Settings ─────────────────────────────────────────────────────
# base_url and timeout apply globally to all models.
# `model` points at the primary reasoning model for any legacy callers.
LLM_CONFIG = {
    "model":          MODEL_REGISTRY["reasoning"]["name"],
    "base_url":       "http://localhost:11434",
    "temperature":    MODEL_REGISTRY["reasoning"]["temperature"],
    "max_tokens":     MODEL_REGISTRY["reasoning"]["max_tokens"],
    "timeout":        60,
    "context_window": MODEL_REGISTRY["reasoning"]["context_window"],
}

# ── STT Pipeline Settings (faster-whisper + silero-vad) ──────────────────────
# device / compute_type: listener.py auto-detects CUDA at runtime and
# falls back to "cpu" + "int8" gracefully if CUDA is unavailable.
STT_CONFIG = {
    "model_size":    "large-v3-turbo",  # faster-whisper model to load
    "device":        "cuda",            # "cuda" preferred; fallback → "cpu"
    "compute_type":  "float16",         # float16 on GPU; fallback → "int8"
    "language":      "en",
    "vad_threshold": 0.6,               # silero-vad speech confidence cutoff
    "vad_filter":    True,              # faster-whisper built-in VAD filter

    # ── Vocabulary Prompt ─────────────────────────────────────────────────
    # Whisper uses this as a conditioning prefix to bias the decoder toward
    # domain-specific vocabulary. Add any custom phrases Jarvis should
    # recognise perfectly. This is the #1 accuracy booster.
    "initial_prompt": (
        "Jarvis, activate full power mode. Activate protocol alpha. "
        "Hey Jarvis, play a song on YouTube. Search for Python tutorials. "
        "Open GitHub. Run the terminal command. What time is it? "
        "Navigate to google.com. Remember this. Set a reminder. "
        "Guest mode. Lock. Switch to full power. "
        "Hafeef. Protocol alpha. Protocol bravo. "
        "Summarize this. Read the file. Write a note. "
        "What can you see? Look around. Describe the environment. "
        "Open Notepad. Open Calculator. Open Spotify. "
    ),

    # ── Post-transcription Corrections ────────────────────────────────────
    # Maps known Whisper misrecognitions to correct phrases.
    # Applied after every transcription. Case-insensitive matching.
    "corrections": {
        "photo for alpha":   "protocol alpha",
        "photo call alpha":  "protocol alpha",
        "protocol offer":    "protocol alpha",
        "proto call alpha":  "protocol alpha",
        "photo for bravo":   "protocol bravo",
        "photo call bravo":  "protocol bravo",
        "full par mode":     "full power mode",
        "full par":          "full power",
        "half eef":          "Hafeef",
        "have eef":          "Hafeef",
        "have ief":          "Hafeef",
        "harvey":            "Jarvis",
        "jarves":            "Jarvis",
        "jervis":            "Jarvis",
    },
}

# ── TTS Settings (Kokoro) ─────────────────────────────────────────────────────
# Kokoro runs on GPU via PyTorch. Falls back to CPU gracefully.
# Requires espeak-ng installed on the system (checked at startup).
TTS_CONFIG = {
    "engine":       "kokoro",
    "voice":        "af_heart",   # American English female — warm, natural
    "speed":        1.1,          # Slightly faster than default — snappier feel
    "sample_rate":  24000,        # Kokoro's native output sample rate
    "device":       "cuda",       # "cuda" preferred; speaker.py falls back to "cpu"
}

# ── Voice / Audio Capture Settings ───────────────────────────────────────────
# STT is handled by STT_CONFIG. TTS is handled by TTS_CONFIG.
# This block covers mic capture and wake-word parameters only.
VOICE_CONFIG = {
    "sample_rate":    16000,
    "chunk_duration": 5,
    "wake_word":      "hey jarvis",
}

# ── Memory System Config (3-layer: working / episodic / semantic) ─────────────
MEMORY_CONFIG = {
    # Working memory — in-process deque, cleared on lock
    "working_memory_turns":        10,

    # Episodic memory — ChromaDB vector store
    "episodic_recall_count":       3,
    "chroma_db_path":              str(BASE_DIR / "memory" / "chroma_store"),
    "chroma_persist_dir":          str(BASE_DIR / "memory" / "chroma_store"),  # legacy compat
    "collection_name":             "episodes",

    # Semantic memory — SQLite facts / reminders / preferences
    "semantic_db_path":            str(BASE_DIR / "memory" / "jarvis_semantic.db"),

    # Consolidation — background compression of old episodes
    "consolidation_interval_hours": 6,
    "consolidation_age_days":        7,

    # Shared
    "embedding_model":             "all-MiniLM-L6-v2",
    "max_results":                 5,
    "similarity_threshold":        0.56,
}

# ── Orchestrator Settings ─────────────────────────────────────────────────────
ORCHESTRATOR_CONFIG = {
    "max_iterations": 5,
    "verbose": True,
    "intent_confidence_threshold": 0.6,
    "fallback_to_llm": True,
}

# ── Agent System Config ───────────────────────────────────────────────────────
# Controls the Plan → Act → Reflect → Retry loop.
# Model names must be values present in MODEL_REGISTRY.
AGENT_CONFIG = {
    "max_retries":        3,
    "timeout_sec":        30,
    "planner_model":      MODEL_REGISTRY["reasoning"]["name"],   # qwen2.5:14b-instruct-q4_K_M
    "executor_model":     MODEL_REGISTRY["reasoning"]["name"],   # qwen2.5:14b-instruct-q4_K_M
    "critic_model":       MODEL_REGISTRY["summarization"]["name"], # llama3.1:8b
    "classifier_model":   MODEL_REGISTRY["chitchat"]["name"],    # phi3:mini
}

# ── Vision Pipeline Config (YOLOv8 + LLaVA) ──────────────────────────────────
# LLaVA runs through existing Ollama — no extra pip install.
# Run: ollama pull llava:7b  before first use.
VISION_CONFIG = {
    "yolo_model":            "yolov8s.pt",   # ultralytics auto-downloads on first run
    "yolo_device":           "cuda",          # falls back to "cpu" in detector.py
    "confidence_threshold":  0.45,
    "llava_model":           "llava:7b",      # must be pulled via: ollama pull llava:7b
    "stream_fps":            2,               # frames per second for start_stream()
    "camera_index":          0,               # default webcam index
}

# ── Browser Automation Config (Playwright + Edge) ─────────────────────────
# Playwright launches Microsoft Edge in headful mode (user sees the browser).
# A persistent user data dir keeps cookies and sessions across Jarvis restarts.
BROWSER_CONFIG = {
    "browser":              "msedge",          # Microsoft Edge (Chromium)
    "headless":             False,             # User sees the browser window
    "timeout_ms":           15000,             # Max wait for page load (ms)
    "viewport_width":       1280,
    "viewport_height":      800,
    "user_data_dir":        str(BASE_DIR / "data" / "browser_profile"),
    "max_action_steps":     10,                # Safety: max actions per task
    "max_planning_rounds":  2,                 # Max LLM planning iterations
    "action_timeout_ms":    8000,              # Max wait per individual action (ms)
}

# ── Security / Speaker Verification Config ────────────────────────────────────
# pyannote.audio requires a HuggingFace token for first download.
# Set env var HF_TOKEN or place token text in security/.hf_token
# All biometric data is stored locally — no cloud calls are ever made.
SECURITY_CONFIG = {
    "pyannote_model":              "pyannote/embedding",
    "similarity_threshold":        0.56,   # cosine sim cutoff — tune here, never in code
    "profiles_dir":                str(BASE_DIR / "security" / "profiles"),
    "session_timeout_minutes":     10,
    "owner_profile_name":          "owner",
    # Enrollment quality settings.
    # Delete security/profiles/owner.npy to trigger re-enrollment on next startup.
    "enrollment_samples_required": 7,      # number of voice samples to record
    "enrollment_duration_sec":     7,      # seconds to record per sample
}

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_CONFIG = {
    "log_dir": str(BASE_DIR / "logs"),
    "log_level": "INFO",
    "max_bytes": 5_000_000,
    "backup_count": 3,
}

# ── Paths ─────────────────────────────────────────────────────────────────────
PATHS = {
    "data_dir":  BASE_DIR / "data",
    "logs_dir":  BASE_DIR / "logs",
    "audio_tmp": BASE_DIR / "data" / "audio_tmp",
    "chroma_db": BASE_DIR / "data" / "chroma_db",
}

# Keyboard key bindings
KEYS = {
    "push_to_talk": "f2",
    "toggle_voice":  "f3",
    "exit":          "esc",
}

# Data directory (created automatically)
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Speaker identification sensitivity
# Increase if strangers are getting owner access
# Decrease if your own voice isn't being recognized
SPEAKER_ID_THRESHOLD = 0.45

# Audio
SAMPLE_RATE = 16000   # Hz — used by listener, speaker_id, voice_profile

# ── Memory Boot Behaviour ─────────────────────────────────────────────────────
# Set True to wipe all memory (SQLite + ChromaDB) on every boot — useful for
# debugging and testing. Set False (default) to retain long-term memory across
# sessions so Jarvis actually remembers facts, preferences, and past episodes.
WIPE_MEMORY_ON_BOOT = False

OWNER_NAME = "Hafeef"

# Auto-create all directories
for path in PATHS.values():
    path.mkdir(parents=True, exist_ok=True)                                                                                                                                                                                                                                                                         