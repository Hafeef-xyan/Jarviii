"""
tools/tool_registry.py

PURPOSE:
  Single source of truth for all tools available to ExecutorAgent.
  Each tool is a plain callable: (subtask: str) -> str

  ExecutorAgent asks the LLM which tool name matches the subtask,
  then calls tools[tool_name](subtask).

HOW TO ADD A TOOL:
  1. Add the callable to this file (or import from tools/*.py)
  2. Register it in TOOL_REGISTRY with a descriptive snake_case key
  3. Add a one-line description in TOOL_DESCRIPTIONS (used in LLM prompt)

TOOLS AVAILABLE:
  web_search        — searches the web (stub: DuckDuckGo via requests)
  read_file         — reads a local file by path
  write_file        — writes content to a local file
  run_shell         — runs a shell command and returns stdout (terminal only)
  get_datetime      — returns current date/time string
  summarize_text    — summarizes long text via the LLM (handled internally)
  calendar_event    — creates a calendar reminder entry
  vision_look       — captures webcam frame, runs YOLOv8 + LLaVA, returns scene description
  browser_action    — full Playwright browser automation (navigate, click, type, play videos, etc.)
  open_app          — opens a named application (Notepad, Calculator, Spotify, etc.)
  no_tool           — used when no external tool is needed (LLM answers directly)
"""

import subprocess
import datetime
from pathlib import Path
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ── Tool implementations ──────────────────────────────────────────────────────

def _web_search(subtask: str) -> str:
    """
    Real web search using DuckDuckGo (snippet-only, no full page scrape).

    Pipeline:
      1. Strip command prefixes to extract the raw query
      2. Fetch top-5 snippets via DDGS (result['body'] only — never full page)
      3. Synthesize a natural spoken answer via LLM (direct_chat, no phi3)
      4. Sanitize output: strip URLs, markdown, brackets — max 3 sentences
    """
    import re

    # ── 1. Extract query using LLM ──────────────────────────────────────────
    query = subtask  # default: raw text

    if _browser_llm_router is not None:
        try:
            from config.settings import MODEL_REGISTRY
            model = MODEL_REGISTRY["reasoning"]["name"]

            extract_result = _browser_llm_router.direct_chat(
                user_input = (
                    "Extract ONLY the search topic from this text. "
                    "Remove ALL conversational filler. "
                    "Output ONLY the core topic, nothing else.\n\n"
                    "Examples:\n"
                    "  'i mean.. check about the stock market' → stock market\n"
                    "  'what is happening in the world today' → world news today\n"
                    "  'search about Allen Solly brand' → Allen Solly\n"
                    "  'who is michael jackson' → Michael Jackson\n\n"
                    f"Text: {subtask}\n"
                    "Topic:"
                ),
                system_prompt = "Output ONLY the topic. No quotes. No explanation.",
                model_name    = model,
            )
            extracted = extract_result.get("response", "").strip().strip("'\".")
            if extracted and len(extracted) > 1:
                query = extracted
                logger.info(f"[Tool:web_search] LLM extracted query: '{subtask[:40]}' → '{query}'")
        except Exception as e:
            logger.warning(f"[Tool:web_search] LLM query extraction failed: {e}")

    logger.info(f"[Tool:web_search] query={query!r}")

    # ── 2. Fetch snippets only ────────────────────────────────────────────────
    snippets_text = ""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))

        if results:
            lines = []
            for r in results:
                body = (r.get("body") or "").strip()
                title = (r.get("title") or "").strip()
                if body:
                    lines.append(f"- {title}: {body}" if title else f"- {body}")
            snippets_text = "\n".join(lines)
            logger.info(f"[Tool:web_search] {len(results)} snippets fetched")
        else:
            return f"I couldn't find any results for '{query}', sir."

    except ImportError:
        return "Web search unavailable — duckduckgo-search not installed, sir."
    except Exception as e:
        logger.error(f"[Tool:web_search] DDGS error: {e}")
        return f"Search failed: {e}"

    if not snippets_text:
        return f"I found results but couldn't extract useful content for '{query}', sir."

    # ── 3. LLM synthesis — spoken natural answer ──────────────────────────────
    if _browser_llm_router is not None:
        try:
            from config.settings import MODEL_REGISTRY
            model = MODEL_REGISTRY["reasoning"]["name"]

            # Detect if user wants depth
            depth_signals = [
                "go deep", "tell me more", "elaborate", "in detail",
                "give me more", "explain more", "deep dive", "thoroughly",
                "everything about", "all about",
            ]
            wants_depth = any(s in query.lower() for s in depth_signals)

            if wants_depth:
                depth_instruction = (
                    "Give a thorough, multi-paragraph spoken answer. "
                    "Cover background, key facts, significance, and interesting details. "
                    "No artificial length limit — be as complete as the topic deserves."
                )
                max_snip = 3000
            else:
                depth_instruction = (
                    "Answer in 3-5 natural spoken sentences. "
                    "Cover the most important facts. Include one detail the user probably didn't know. "
                    "Sound like you genuinely know the topic, not like you're reading search results."
                )
                max_snip = 2000

            system = (
                "You are Jarvis, a highly intelligent AI voice assistant. "
                f"{depth_instruction} "
                "No bullet points. No URLs. No markdown. No brackets. "
                "Speak in natural, connected English sentences. "
                "Address the user as 'sir' at most once, naturally."
            )
            user_prompt = (
                f"Question: {query}\n\n"
                f"Search snippets:\n{snippets_text[:max_snip]}\n\n"
                f"Answer:"
            )

            result = _browser_llm_router.direct_chat(
                user_input    = user_prompt,
                system_prompt = system,
                model_name    = model,
            )
            answer = result.get("response", "").strip()
        except Exception as e:
            logger.error(f"[Tool:web_search] LLM synthesis error: {e}")
            answer = ""
    else:
        logger.warning("[Tool:web_search] LLM router not available — returning raw snippets")
        answer = snippets_text

    if not answer:
        answer = snippets_text[:400]

    # ── 4. Sanitize for TTS ───────────────────────────────────────────────────
    answer = re.sub(r'https?://\S+', '', answer)          # strip URLs
    answer = re.sub(r'\[.*?\]', '', answer)               # strip [brackets]
    answer = re.sub(r'[*#`_~>]', '', answer)              # strip markdown
    answer = re.sub(r'\s{2,}', ' ', answer).strip()       # collapse whitespace

    logger.info(f"[Tool:web_search] final answer={answer[:80]!r}")
    return answer




def _read_file(subtask: str) -> str:
    """
    Reads the first file path found in the subtask string.
    Returns file contents or an error string.
    """
    import re
    paths = re.findall(r'[\w/\\:.\-]+\.\w+', subtask)
    if not paths:
        return "[read_file] No file path detected in subtask."
    target = Path(paths[0])
    logger.info(f"[Tool:read_file] path={target}")
    try:
        return target.read_text(encoding="utf-8")
    except Exception as e:
        return f"[read_file] Error reading {target}: {e}"


def _write_file(subtask: str) -> str:
    """
    Expects subtask format: 'write <path>: <content>'
    Writes content to the given path.
    """
    import re
    m = re.match(r'write\s+([\w/\\:.\-]+)\s*:\s*(.*)', subtask, re.DOTALL | re.IGNORECASE)
    if not m:
        return "[write_file] Cannot parse path and content from subtask."
    path_str, content = m.group(1), m.group(2)
    target = Path(path_str)
    logger.info(f"[Tool:write_file] path={target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"[write_file] Written {len(content)} chars to {target}."
    except Exception as e:
        return f"[write_file] Error: {e}"


def _run_shell(subtask: str) -> str:
    """
    Runs a shell command extracted from the subtask.
    Safety: only runs on systems where this is explicitly intended.
    """
    import re
    # Extract the command after common prefixes
    cmd = re.sub(r'^(run|execute|shell|command)[:\s]+', '', subtask, flags=re.IGNORECASE).strip()
    logger.info(f"[Tool:run_shell] cmd={cmd!r}")
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=15
        )
        output = result.stdout or result.stderr or "(no output)"
        return output[:2000]   # cap output length
    except subprocess.TimeoutExpired:
        return "[run_shell] Command timed out after 15s."
    except Exception as e:
        return f"[run_shell] Error: {e}"


def _get_datetime(_: str) -> str:
    now = datetime.datetime.now()
    result = now.strftime("Today is %A, %B %d, %Y. The time is %I:%M %p.")
    logger.info(f"[Tool:get_datetime] → {result}")
    return result


def _summarize_text(subtask: str) -> str:
    """
    Returns a placeholder — actual summarization is handled by the
    ExecutorAgent calling the LLM directly for this tool type.
    """
    return f"[summarize_text] Summarization delegated to LLM for: {subtask[:100]}"


def _calendar_event(subtask: str) -> str:
    """Stub: logs the event request."""
    logger.info(f"[Tool:calendar_event] request={subtask!r}")
    return (
        f"[calendar_event stub] Event noted: '{subtask}'. "
        f"Implement with Google Calendar or local ICS file as needed."
    )


def _no_tool(subtask: str) -> str:
    """
    Sentinel tool — used when the LLM determines no external tool is needed.
    Returns empty string so ExecutorAgent knows to answer via LLM directly.
    """
    return ""


def _vision_look(subtask: str) -> str:
    """
    Full 3-stage vision pipeline: capture → YOLOv8 detect → LLaVA describe.

    VisionPipeline is imported lazily inside this function so it never
    slows down Jarvis startup — cv2 and ultralytics only load on first call.

    Args:
        subtask : The user's question (not used directly — the camera answers).

    Returns:
        Natural language scene description, or graceful error string.
    """
    logger.info(f"[Tool:vision_look] invoked | subtask={subtask[:60]!r}")
    try:
        from vision import VisionPipeline
        pipeline = VisionPipeline()
        result   = pipeline.look()
        logger.info(f"[Tool:vision_look] result_len={len(result)}")
        return result
    except Exception as e:
        msg = f"Vision unavailable: {e}"
        logger.error(f"[Tool:vision_look] error: {e}")
        return msg


# ── Shared LLMRouter reference for browser_action tool ────────────────────────
# Set by _set_browser_llm_router() from main.py after the router is created.
_browser_llm_router = None

def _set_browser_llm_router(router):
    """Called from main.py to inject the LLMRouter into the tool module."""
    global _browser_llm_router
    _browser_llm_router = router


def _browser_action(subtask: str, tool_hint: str = "") -> str:
    """
    Full Playwright-powered browser automation.
    Launches Microsoft Edge (headful) and executes the user's request:
    navigate, click, type, scroll, read pages, play YouTube videos, etc.

    The BrowserController is a singleton — it keeps the browser open
    between calls so there is no cold-start lag after the first use.

    Args:
        subtask   : Natural language task description.
        tool_hint : Intent hint from router (e.g. "youtube_play") to trigger
                    fast paths that skip LLM planning entirely.
    """
    logger.info(f"[Tool:browser_action] subtask={subtask[:80]!r} | hint={tool_hint!r}")
    if _browser_llm_router is None:
        return "Browser automation unavailable — LLM router not initialised."
    try:
        from tools.browser_tools import BrowserController
        controller = BrowserController.get_instance()
        result = controller.execute_task(subtask, _browser_llm_router, tool_hint=tool_hint)
        logger.info(f"[Tool:browser_action] result_len={len(result)}")
        return result
    except Exception as e:
        msg = f"Browser automation error: {e}"
        logger.error(f"[Tool:browser_action] {msg}")
        return msg


def _open_app(subtask: str) -> str:
    """
    Opens a named application. Recognises common app aliases and falls back
    to using the raw name as the executable.
    """
    import subprocess
    apps = {
        "chrome":      "chrome",
        "notepad":     "notepad",
        "calculator":  "calc",
        "explorer":    "explorer",
        "spotify":     "spotify",
    }
    # Extract the app name from the subtask
    app_name = subtask.lower().strip()
    for key in apps:
        if key in app_name:
            app_name = key
            break
    cmd = apps.get(app_name, app_name)
    logger.info(f"[Tool:open_app] cmd={cmd!r}")
    try:
        subprocess.Popen(cmd, shell=True)
        return f"Opened {app_name}, sir."
    except Exception as e:
        return f"Could not open {app_name}: {e}"


# ── Registry ──────────────────────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, callable] = {
    "web_search":     _web_search,
    "read_file":      _read_file,
    "write_file":     _write_file,
    "run_shell":      _run_shell,
    "get_datetime":   _get_datetime,
    "summarize_text": _summarize_text,
    "calendar_event": _calendar_event,
    "vision_look":    _vision_look,
    "browser_action": _browser_action,
    "open_app":       _open_app,
    "no_tool":        _no_tool,
}

# One-line descriptions used in the ExecutorAgent tool-selection prompt.
TOOL_DESCRIPTIONS: dict[str, str] = {
    "web_search":     "Search the internet for information (returns raw text, no browser).",
    "read_file":      "Read the contents of a local file.",
    "write_file":     "Write text content to a local file.",
    "run_shell":      "Use ONLY for actual terminal/command-line system commands. NOT for opening apps or browsers.",
    "get_datetime":   "Get the current date and time.",
    "summarize_text": "Summarize a long piece of text.",
    "calendar_event": "Create a calendar reminder or event.",
    "vision_look":    "Use when asked what you can see, what's in front of you, or to describe the environment.",
    "browser_action": "Use for ANY browser task: open websites, search the web, play YouTube videos/songs, click buttons, fill forms, read web pages, shop online, check email — anything that involves a web browser or internet browsing.",
    "open_app":       "Use when asked to open a desktop application like Notepad, Calculator, Spotify, Explorer. NOT for websites.",
    "no_tool":        "No external tool needed; answer using LLM knowledge only.",
}


def get_tool_menu() -> str:
    """Returns a formatted string listing all tools for injection into LLM prompts."""
    lines = [
        f"  {name}: {desc}"
        for name, desc in TOOL_DESCRIPTIONS.items()
    ]
    return "\n".join(lines)
