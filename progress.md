# JARVIS PROJECT: COMPREHENSIVE STATUS & PROGRESS REPORT

**Date:** May 2026
**System Hardware:** Dell G16 7630 (Intel Core i9, NVIDIA RTX 4070 8GB VRAM, 1TB SSD)
**Core Engine:** Local Ollama Inference + Local ML Pipelines
**Purpose:** Fully autonomous, offline, voice-controlled, multimodal AI assistant ("Just A Rather Very Intelligent System")

---

## 1. PROJECT OVERVIEW
Jarvis is an advanced, production-hardened local AI assistant designed to run exclusively on local hardware with zero reliance on cloud APIs. It is not just a chatbot; it is a multi-agent orchestrated system capable of reasoning, planning, executing tasks, seeing via webcam, hearing via microphone, speaking via TTS, and identifying the user via biometric voice fingerprinting.

The system is designed to mimic the fictional JARVIS from Iron Man—featuring a calm, authoritative, concise personality, and an engineering/analysis mode that takes direct action rather than offering lengthy conversational fluff.

---

## 2. ARCHITECTURE & DIRECTORY STRUCTURE
The project is modularized into distinct domains to separate concerns.

```text
Jarvis/
├── agents/             # The cognitive nodes (Planner, Executor, Critic)
├── config/             # System prompts, configuration, settings, model registry
├── core/               # Main runtime loops, I/O, auth, intent routing
├── llm/                # Ollama client and 4-model router
├── memory/             # 3-layer memory system (Working, Episodic, Semantic)
├── orchestrator/       # LangGraph state machine (Plan -> Act -> Reflect loop)
├── security/           # Voice profiles and pyannote speaker identification
├── tools/              # Tool registry and implementations (Browser, File, System, Web)
├── utils/              # Helper functions, logger, event bus
├── vision/             # YOLOv8 + LLaVA vision pipeline
└── main.py             # Entry point
```

---

## 3. CORE SUBSYSTEMS DETAILED BREAKDOWN

### A. The 4-Model LLM Routing System (`llm/`, `config/prompts.py`)
Instead of one massive model, Jarvis uses a 4-tier model ensemble, orchestrated by `LLMRouter`:
1.  **Chitchat/Classifier (`phi3:mini`)**: Extremely fast, low-parameter model used for classifying intents and handling simple back-and-forth chatter.
2.  **Primary Brain/Reasoning (`qwen2.5:7b-instruct-q4_K_M`)**: The core personality and reasoning engine. Switched from the 14B model to the optimized 7B model to improve execution speed and reduce latency under local hardware constraints. Used for complex planning, tool selection, and standard responses.
3.  **Engineering Mode (`deepseek-coder-v2:16b`)**: Specialized exclusively for coding, debugging, and technical tasks.
4.  **Fallback/Summarization (`llama3.1:8b`)**: Used for background memory consolidation, evaluating results (Critic Agent), and acting as a fallback when primary models fail.

*Mechanics:* Every query hits `phi3` first to get classified into `chitchat`, `reasoning`, `coding`, or `summarization`, and is then routed to the specific model with a strictly customized System Prompt.

### B. Intent Routing & The Agent Crew (`core/intent_router.py`, `agents/`, `orchestrator/`)
The system classifies user input into three tiers:
*   **Direct:** Simple questions handled immediately by the LLM.
*   **Single Tool:** Tasks needing one action (e.g., "Search the web"). Handled by `ExecutorAgent`.
*   **Multi-Step:** Complex goals routed to the `WorkflowEngine` (LangGraph).
    *   **Planner Agent:** Breaks the goal into numbered subtasks.
    *   **Executor Agent:** Picks a tool from `TOOL_REGISTRY` and runs it.
    *   **Critic Agent:** Reviews the execution. Returns `pass`, `retry`, or `fail`.

### C. Voice Input & Authentication (`core/listener.py`, `core/auth_manager.py`)
*   **Speech-To-Text (STT):** Uses `faster-whisper` (large-v3-turbo) running on the RTX 4070.
*   **Voice Activity Detection (VAD):** `silero-vad` filters out silence at the chunk level to prevent hallucinated transcriptions.
*   **Biometric Auth:** Uses `pyannote.audio` cosine similarity to compare incoming audio against an enrolled `owner` profile.
*   **Modes:**
    *   `FULL_POWER`: Owner recognized. Tools, memory, and OS access unlocked.
    *   `GUEST`: Unknown speaker. Jarvis acts as a restricted chatbot. No tool access.

### D. Voice Output (`core/speaker.py`)
*   **TTS Engine:** `Kokoro` (GPU-accelerated).
*   **Streaming:** Implements a token-queue sentence streaming architecture. Jarvis starts speaking the first sentence while the LLM is still generating the second, eliminating perceived latency.
*   **Interrupts:** Pressing `F2` instantly cuts off Jarvis mid-sentence (drops sounddevice playback).

### E. Memory Pipeline (`memory/`)
*   **Working Memory:** In-process deque for the current conversation.
*   **Episodic Memory:** `ChromaDB` vector store for semantic search over past conversations.
*   **Semantic Memory:** `SQLite` database storing extracted facts, user preferences, relationships, and reminders.
*   **Memory Importance Classifier (New):** Built a microsecond-level heuristic classifier in `memory_manager.py` that checks user query/response content against defined trivial patterns (greetings, simple acknowledgments, playback controls, etc.) and importance signals. Only substantial information is stored long-term (ChromaDB + SQLite) to prevent memory pollution.
*   **Fact Pre-filter (New):** A fast `_has_extractable_content` filter skips background LLM-based fact extraction queries for trivial inputs, saving computation time and LLM call overhead.
*   **Configurable Memory Wipe:** Startup memory flush is now configurable via `WIPE_MEMORY_ON_BOOT` (default `False`), preserving persistent memory across runs.

### F. Vision System (`vision/`)
*   Uses a 3-stage pipeline: Capture Frame (OpenCV) -> Detect Objects (`YOLOv8s`) -> Describe Scene (`LLaVA:7b`).
*   Lazily loaded. Models only eat VRAM when the `look` tool is invoked.

### G. Tooling (`tools/`)
Tools are strictly registered in `tool_registry.py`. Current tools include:
*   `read_file`, `write_file`, `run_shell` (strictly terminal commands).
*   `browser_action` (Playwright-powered full browser automation — click, type, scroll, read, play videos), `open_app` (Spotify, Notepad, etc.).

### H. Browser Automation (`tools/browser_tools.py`)
*   **Engine:** Playwright controlling Microsoft Edge in headful mode (user sees the browser).
*   **Architecture:** LLM-driven action planning — qwen2.5 receives the task + current page state and outputs a JSON sequence of atomic actions (navigate, click, type, press, scroll, read_text, etc.).
*   **Singleton:** One Edge instance stays open across all commands. Persistent user data dir keeps cookies/sessions.
*   **Smart Selection:** For music/video queries, reads search results and asks the LLM to pick the best match by relevance and view count.
*   **Safety:** Max 15 actions per task, 10s timeout per action, 3 planning rounds max.

---

## 4. CURRENT FEATURES (WHAT YOU CAN DO)
*   **Push-to-Talk:** Hold `F2` to speak. Release to transcribe.
*   **Multi-model Routing:** Ask a code question, get DeepSeek. Ask a general question, get Qwen.
*   **Biometric Security:** Jarvis knows if it's you talking. Strangers are silently locked into a restricted guest mode.
*   **Tool Execution:** Say "Open notepad" or "Search the web for RTX 4070 specs".
*   **Browser Automation:** Say "Play barbaad song on YouTube" — Jarvis opens Edge, navigates to YouTube, searches, picks the best video, and plays it. Works with any website.
*   **Background Thinking:** Jarvis will break down complex tasks and verify its own work using the Critic Agent.
*   **Instant Cut-off:** Start talking over Jarvis, and he instantly shuts up.
*   **Intelligent Memory Archiving:** Jarvis filters out greeting messages and commands from being stored permanently, but extracts and logs relationships (e.g. "Sarang is my friend") and user interests/facts correctly.

---

## 5. SETUP & INSTALLATION INSTRUCTIONS
1.  **Prerequisites:**
    *   Python 3.11+
    *   Ollama installed locally (`ollama run phi3:mini`, `ollama run qwen2.5:7b-instruct-q4_K_M`, `ollama run deepseek-coder-v2:16b`, `ollama run llama3.1:8b`, `ollama pull llava:7b`).
    *   `espeak-ng` installed at the OS level (required by Kokoro TTS).
2.  **Environment:**
    *   Create a venv: `python -m venv cortex`
    *   Activate: `.\cortex\Scripts\activate`
    *   Install pip packages: `pip install -r requirements.txt`
3.  **Security Token:**
    *   To use `pyannote`, create `security/.hf_token` and paste a valid HuggingFace API token inside.
4.  **Running:**
    *   `python main.py`
    *   *First boot will prompt you to enroll your voice.*

---

## 6. THE "WASTES" & MISTAKES (TECHNICAL DEBT)

1.  **Dead Code / Over-engineering in `system_tools.py` & `api_tools.py`:** These files are currently empty or unused. The tool structure was built to be highly modular, but right now, everything is crammed into `tool_registry.py` lambdas/functions.
2.  ~~**Memory Wiping on Boot:**~~ ✅ **RESOLVED** — The startup memory wipe is now optional and controlled by the `WIPE_MEMORY_ON_BOOT` flag in `config/settings.py` (which is `False` by default).
3.  **LLM Router Overhead:** Hitting `phi3:mini` for every single query just to classify the intent adds latency. While `phi3` is fast, it's still a local LLM call. This could potentially be replaced by a faster regex/keyword heuristic or a tiny Scikit-learn text classifier.
4.  **`run_shell` Danger:** Giving an LLM raw `subprocess.run(shell=True)` access without human confirmation is extremely dangerous, even locally. A bad hallucination could result in `rm -rf` or formatting a drive.
5.  **Agent Loop Bloat:** The LangGraph `WorkflowEngine` is powerful but slow. For many tasks, the overhead of Plan -> Execute -> Critique takes longer than just doing the task.
6.  **Redundant Audio Resampling:** `audio_utils.py`, `listener.py`, and `auth_manager.py` all shuffle audio data around. Sometimes doing redundant numpy conversions and resampling.

---

## 7. THE "MISSINGS" (WHAT NEEDS TO BE BUILT)

1.  ~~**Browser Automation (Selenium/Playwright):**~~ ✅ **DONE** — Replaced `open_browser` with Playwright-powered `browser_action`. Jarvis can navigate, click, type, scroll, read pages, play YouTube videos, and interact with any website in Microsoft Edge.
2.  ~~**Persistent Memory Toggle:**~~ ✅ **DONE** — Configurable via `WIPE_MEMORY_ON_BOOT` settings flag.
3.  **True Wake Word:** Currently relies on `F2` push-to-talk. A true background wake word engine (like `openWakeWord` or `Porcupine`) is missing, meaning truly hands-free operation isn't fully there yet.
4.  **Contextual UI:** Everything happens in the terminal. A basic local Web UI or PyQt window showing Jarvis's "thoughts" and current state would make debugging and interacting much better.
5.  **Interrupt Handling in LangGraph:** If you interrupt Jarvis while he is deep in a 5-step LangGraph reasoning loop, there is no clean way to cancel the execution agents. Only the TTS is interrupted.
6.  **Tool Guardrails/Confirmation:** Missing a `SafeToAutoRun` flag. Destructive commands (file deletion, system config) should prompt the user (Y/N) before execution.

---

## 8. PERFECTION NEEDED (OPTIMIZATIONS)

1.  **Tool Prompt Weights:** The `ExecutorAgent` occasionally hallucinates tool names or picks the wrong tool. The descriptions in `tool_registry.py` need meticulous tuning.
2.  **Audio Latency:** Faster-whisper is fast, but VAD chunking could be optimized. Streaming STT (transcribing as the user speaks, rather than after they release F2) would shave off 1-2 seconds of perceived latency.
3.  **VRAM Management:** You have 8GB of VRAM (RTX 4070). Loading `qwen2.5:7b`, `faster-whisper`, `kokoro`, and `YOLO` all simultaneously might cause VRAM spillover to system RAM, drastically slowing down inference. We need a dynamic unloading manager that unloads YOLO/Kokoro from VRAM when not in use.
4.  **Speaker ID Tuning:** The pyannote threshold is set to `0.45`. If it's too high, you get locked out. Too low, strangers get access. Needs a calibration script to find the perfect threshold for the user's specific microphone acoustics.
5.  **Aggressive Output Sanitization:** LLMs still occasionally leak `[Known Facts]` or `no_tool` strings despite guards. Regex sanitization in `main.py` is a band-aid; the system prompts need perfection.

---

## 9. CONCLUSION
The Jarvis project has evolved from a simple script into a robust, secure, and multi-threaded agentic architecture. By migrating to a 4-model ensemble, implementing strict pyannote biometric security, and using LangGraph for complex reasoning, the foundation for an enterprise-grade personal assistant is fully laid out.

The immediate next goals should be focused on **capability expansion** (Playwright for deep browser control) and **safety** (disabling memory wipes and adding command confirmation).
