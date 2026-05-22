# JARVIS


A fully autonomous, offline, voice-controlled, multimodal AI assistant — running entirely on local hardware with zero cloud dependency. Inspired by the fictional JARVIS from Iron Man.

---

## 🧠 Architecture Overview

```
Jarvis/
├── agents/         # Cognitive nodes: Planner, Executor, Critic
├── config/         # System prompts, settings, model registry
├── core/           # Runtime loops, I/O, auth, intent routing
├── llm/            # Ollama client and 4-model router
├── memory/         # 3-layer memory: Working, Episodic, Semantic
├── orchestrator/   # LangGraph state machine (Plan → Act → Reflect)
├── security/       # Voice profiles and speaker identification
├── tools/          # Tool registry: Browser, File, System, Web
├── utils/          # Logger, event bus, helpers
├── vision/         # YOLOv8 + LLaVA vision pipeline
└── main.py         # Entry point
```

---

## 🤖 4-Model LLM Routing System

Every query is classified by `phi3:mini` and routed to a specialized model:

| Role | Model | Purpose |
|------|-------|---------|
| Classifier | `phi3:mini` | Intent classification, simple chitchat |
| Primary Brain | `qwen2.5:7b-instruct-q4_K_M` | Reasoning, planning, general responses |
| Engineering Mode | `deepseek-coder-v2:16b` | Code, debugging, technical tasks |
| Fallback / Critic | `llama3.1:8b` | Memory consolidation, result evaluation |

All models run locally via **Ollama** — no internet required.

---

## 🔑 Key Features

- **Push-to-Talk** — Hold `F2` to speak. Release to transcribe via `faster-whisper` (large-v3-turbo) on GPU.
- **Biometric Voice Auth** — `pyannote.audio` identifies the owner via voice fingerprint. Strangers are silently locked into a restricted Guest mode.
- **Multi-Agent Orchestration** — Complex tasks go through a LangGraph Plan → Execute → Critique loop.
- **Browser Automation** — Playwright controls Microsoft Edge. Say *"Play Barbaad on YouTube"* — Jarvis navigates, searches, picks the best result, and plays it.
- **3-Layer Memory** — Working (in-process) + Episodic (ChromaDB vector search) + Semantic (SQLite facts/preferences).
- **Streaming TTS** — Kokoro GPU-accelerated TTS begins speaking sentence 1 while the LLM is still generating sentence 2.
- **Instant Interrupt** — Press `F2` to cut Jarvis off mid-sentence.
- **Vision** — `YOLOv8s` + `LLaVA:7b` for real-time webcam scene understanding (lazy-loaded).
- **Smart Memory Filtering** — Trivial inputs (greetings, playback commands) are not stored. Meaningful facts and relationships are extracted and saved.

---

## 🔒 Security Modes

| Mode | Trigger | Access |
|------|---------|--------|
| `FULL_POWER` | Owner voice recognized | Tools, memory, OS access |
| `GUEST` | Unknown speaker | Restricted chatbot only |

---

## 🛠️ Setup & Installation

### 1. Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) installed and running
- `espeak-ng` installed at the OS level (required by Kokoro TTS)

Pull all required models:
```bash
ollama run phi3:mini
ollama run qwen2.5:7b-instruct-q4_K_M
ollama run deepseek-coder-v2:16b
ollama run llama3.1:8b
ollama pull llava:7b
```

### 2. Virtual Environment

```bash
python -m venv cortex
.\cortex\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 3. HuggingFace Token (for Biometric Auth)

Create the file `security/.hf_token` and paste your HuggingFace API token inside. Required for `pyannote.audio`.

> ⚠️ This file is in `.gitignore` and will never be committed.

### 4. Run

```bash
python main.py
```

> On first boot, Jarvis will prompt you to **enroll your voice** for biometric authentication.

---

## 🧰 Available Tools

| Tool | Description |
|------|-------------|
| `read_file` | Read files from disk |
| `write_file` | Write or create files |
| `run_shell` | Execute terminal commands |
| `browser_action` | Full Playwright browser automation (click, type, scroll, navigate) |
| `open_app` | Launch applications (Spotify, Notepad, etc.) |

---

## 📋 Requirements

See [`requirements.txt`](requirements.txt) for the full Python dependency list.

Key packages include: `faster-whisper`, `pyannote.audio`, `kokoro`, `langgraph`, `chromadb`, `playwright`, `ultralytics` (YOLOv8), `sounddevice`, `ollama`.

---

## ⚠️ Known Limitations

- **No true wake word** — Currently uses `F2` push-to-talk. Hands-free wake word (e.g., openWakeWord) is planned.
- **`run_shell` is unguarded** — Raw shell access without confirmation. Use with caution.
- **No UI** — Runs entirely in the terminal. A local web dashboard is planned.
- **VRAM pressure** — Running all models simultaneously may spill to system RAM. Dynamic VRAM unloading is in progress.

---

## 🗺️ Roadmap

- [ ] True wake word engine (openWakeWord / Porcupine)
- [ ] Local Web UI / PyQt status dashboard
- [ ] Tool confirmation prompts for destructive commands
- [ ] Streaming STT (transcribe while speaking, not after)
- [ ] Dynamic VRAM management
- [ ] LangGraph interrupt handling

---

## 📁 What's Not in This Repo

The following are excluded via `.gitignore` for security and size reasons:

- `cortex/` — Virtual environment
- `security/profiles/` — Biometric voice profiles
- `security/.hf_token` — HuggingFace API token
- `data/` — Runtime data
- `.chroma/` — ChromaDB vector store
- `logs/` — Runtime logs
- `.env` — Environment variables

---

> *"Sometimes you gotta run before you can walk."* — Tony Stark