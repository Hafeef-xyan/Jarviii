"""
tools/browser_tools.py

PURPOSE:
  Playwright-powered browser automation controller for Jarvis.
  Launches Microsoft Edge in headful mode. Singleton pattern.
  LLM-driven: receives a natural-language task, plans actions via qwen2.5,
  then executes them step-by-step on the real browser.

PUBLIC API:
  controller = BrowserController.get_instance()
  result     = controller.execute_task(task, llm_router)
  BrowserController.shutdown()
"""

import json
import time
import re
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any
from utils.logger import setup_logger

# Patch asyncio to allow Playwright Sync API when an event loop
# already exists (e.g. from duckduckgo-search / httpx).
try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass

logger = setup_logger(__name__)


# ── Fast path templates for common intents (no LLM needed) ─────────────────

_FAST_PATHS = {
    "youtube_play": [
        {"action": "navigate", "url": "https://www.youtube.com"},
        {"action": "click", "selector": "input[name=search_query]"},
        {"action": "type", "selector": "input[name=search_query]", "text": "{query}"},
        {"action": "press", "key": "Enter"},
        {"action": "wait", "seconds": 2},
        {"action": "click", "selector": "ytd-video-renderer a#video-title"},
    ],
    "search_and_read": [
        {"action": "navigate", "url": "https://www.google.com/search?q={query}"},
        {"action": "wait", "seconds": 2},
        {"action": "read_text", "selector": ".VwiC3b, .hgKElc, .s3v9rd, .st"},
    ],
    "navigate_browser": [
        {"action": "navigate", "url": "{query}"},
    ],
}

# ── Browser control: canonical action → keyboard shortcut ──────────────────
# The LLM resolves the user's intent into a canonical action name.
# This map converts that action into the actual keyboard shortcut.
# No keyword matching — the LLM is the brain.
_ACTION_TO_KEY = {
    "pause":       "k",           # YouTube: toggle play/pause
    "play":        "k",           # YouTube: toggle play/pause
    "stop":        "k",           # Alias for pause
    "next":        "Shift+n",     # YouTube: next video
    "previous":    "Shift+p",     # YouTube: previous video
    "mute":        "m",           # YouTube: toggle mute
    "unmute":      "m",
    "volume_up":   "ArrowUp",     # YouTube: volume up
    "volume_down": "ArrowDown",   # YouTube: volume down
    "fullscreen":  "f",           # YouTube: toggle fullscreen
    "rewind":      "j",           # YouTube: rewind 10s
    "forward":     "l",           # YouTube: forward 10s
}

# ── Human-readable responses for each canonical action ─────────────────────
_ACTION_RESPONSES = {
    "pause":       "Paused, sir.",
    "play":        "Resumed, sir.",
    "stop":        "Stopped, sir.",
    "next":        "Playing next, sir.",
    "previous":    "Going back to previous, sir.",
    "skip_ad":     "Ad skipped, sir.",
    "mute":        "Muted, sir.",
    "unmute":      "Unmuted, sir.",
    "volume_up":   "Volume up, sir.",
    "volume_down": "Volume down, sir.",
    "fullscreen":  "Toggled fullscreen, sir.",
    "rewind":      "Rewinding, sir.",
    "forward":     "Forwarding, sir.",
    "close":       "Browser closed, sir.",
    "now_playing": "Checking what's playing, sir.",
}


def _extract_query(task: str, hint: str = "", llm_router=None) -> str:
    """
    Extracts the core query from a natural language command using the LLM.
    No keyword matching — the LLM understands what the user actually wants.

    Examples:
      "i mean.. check about the stock market" → "stock market"
      "play barbaad song in youtube" → "barbaad song"
      "I want to listen to something chill" → "chill music"
    """
    text = task.strip()

    # Navigation: URL extraction (structural, not semantic)
    if hint == "navigate_browser":
        url_match = re.search(r'(https?://\S+|www\.\S+|[a-zA-Z0-9-]+\.[a-z]{2,}\S*)', text)
        if url_match:
            url = url_match.group(1)
            if not url.startswith('http'):
                url = 'https://' + url
            return url
        q = re.sub(r'(?i)^(open|launch|go\s+to|navigate\s+to|visit)\s+', '', text).strip()
        if not q.startswith('http'):
            q = 'https://' + q
        return q

    # ── LLM-powered extraction (the brain decides) ────────────────────────
    if llm_router and hint in ("youtube_play", "search_and_read"):
        try:
            from config.settings import MODEL_REGISTRY
            model = MODEL_REGISTRY["reasoning"]["name"]

            if hint == "youtube_play":
                extract_prompt = (
                    "Extract ONLY the song/video name from this command. "
                    "Remove all filler words, command words, and platform names. "
                    "Output ONLY the search query, nothing else.\n\n"
                    "Examples:\n"
                    "  'play barbaad song in youtube' → barbaad song\n"
                    "  'i want to listen to shape of you' → shape of you\n"
                    "  'put on some jazz music on youtube' → jazz music\n"
                    "  'play the latest drake song' → latest drake song\n"
                    "  'can you play something chill' → chill music\n\n"
                    f"Command: {text}\n"
                    "Query:"
                )
            else:
                extract_prompt = (
                    "Extract ONLY the search topic from this command. "
                    "Remove ALL conversational filler. "
                    "Output ONLY the core topic to search for, nothing else.\n\n"
                    "Examples:\n"
                    "  'i mean.. check about the stock market' → stock market\n"
                    "  'search about what is happening in tech' → what is happening in tech\n"
                    "  'can you find out about Allen Solly' → Allen Solly\n"
                    "  'look up the latest iPhone specs for me' → latest iPhone specs\n"
                    "  'what is happening in the world today' → world news today\n\n"
                    f"Command: {text}\n"
                    "Query:"
                )

            result = llm_router.direct_chat(
                user_input    = extract_prompt,
                system_prompt = "Output ONLY the extracted query. No quotes. No explanation.",
                model_name    = model,
            )
            extracted = result.get("response", "").strip().strip("'\".")
            if extracted and len(extracted) > 1:
                logger.info(f"[_extract_query] LLM: '{text[:40]}' → '{extracted}'")
                return extracted
        except Exception as e:
            logger.warning(f"[_extract_query] LLM extraction failed: {e}")

    # If LLM unavailable, return raw text (no regex guessing)
    return text


def _resolve_fast_path(hint: str, query: str) -> List[Dict[str, Any]]:
    """Substitutes {query} into a fast path template."""
    template = _FAST_PATHS.get(hint, [])
    actions = []
    for action in template:
        resolved = {}
        for k, v in action.items():
            if isinstance(v, str):
                resolved[k] = v.replace("{query}", query)
            else:
                resolved[k] = v
        actions.append(resolved)
    return actions


class BrowserController:
    _instance: Optional["BrowserController"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._initialized = False
        from config.settings import BROWSER_CONFIG, BASE_DIR
        self._config = BROWSER_CONFIG
        self._base_dir = BASE_DIR

    @classmethod
    def get_instance(cls) -> "BrowserController":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def shutdown(cls):
        if cls._instance is not None:
            try:
                cls._instance._close()
            except Exception as e:
                logger.error(f"[BrowserController] Shutdown error: {e}")
            cls._instance = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def ensure_browser(self):
        if self._initialized and self._page and not self._page.is_closed():
            return
        with self._lock:
            if self._initialized and self._page and not self._page.is_closed():
                return
            logger.info("[BrowserController] Launching Edge via Playwright...")
            # pyrefly: ignore [missing-import] 
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            user_data_dir = self._config.get(
                "user_data_dir",
                str(self._base_dir / "data" / "browser_profile")
            )
            Path(user_data_dir).mkdir(parents=True, exist_ok=True)
            self._context = self._playwright.chromium.launch_persistent_context(
                user_data_dir=user_data_dir,
                channel="msedge",
                headless=self._config.get("headless", False),
                viewport={
                    "width": self._config.get("viewport_width", 1280),
                    "height": self._config.get("viewport_height", 800),
                },
                args=["--disable-blink-features=AutomationControlled", "--start-maximized"],
                ignore_default_args=["--enable-automation"],
                no_viewport=False,
            )
            if self._context.pages:
                self._page = self._context.pages[0]
            else:
                self._page = self._context.new_page()
            self._page.set_default_timeout(self._config.get("timeout_ms", 30000))
            self._initialized = True
            logger.info("[BrowserController] Edge launched ✅")

    def _close(self):
        logger.info("[BrowserController] Closing browser...")
        try:
            if self._context:
                self._context.close()
        except Exception as e:
            logger.warning(f"Context close error: {e}")
        try:
            if self._playwright:
                self._playwright.stop()
        except Exception as e:
            logger.warning(f"Playwright stop error: {e}")
        self._initialized = False
        self._page = None
        self._context = None
        self._playwright = None

    # ── Main Entry ────────────────────────────────────────────────────────────

    def execute_task(self, task: str, llm_router, tool_hint: str = "") -> str:
        """
        Main entry point for browser automation.
        If tool_hint matches a fast path, skips LLM planning entirely.
        Otherwise falls back to LLM-driven planning.
        """
        t0 = time.perf_counter()
        logger.info(f"[BrowserController] execute_task: {task[:100]!r} | hint={tool_hint!r}")
        try:
            self.ensure_browser()
        except Exception as e:
            return f"Could not launch browser: {e}"

        # ── Browser close ─────────────────────────────────────────────────────
        if tool_hint == "browser_close":
            try:
                self._close()
                BrowserController._instance = None
                elapsed = time.perf_counter() - t0
                logger.info(f"[BrowserController] Browser closed in {elapsed:.2f}s")
                return "Browser closed, sir."
            except Exception as e:
                return f"Error closing browser: {e}"

        # ── Browser control: LLM-determined media/playback actions ──────────────
        # The LLM has already resolved the user's intent into a canonical action
        # name (e.g., "pause", "next", "skip_ad"). We just execute it.
        # No keyword matching — the LLM understood the meaning.
        if tool_hint.startswith("browser_control"):
            # Extract canonical action: "browser_control:pause" → "pause"
            action = tool_hint.split(":", 1)[1] if ":" in tool_hint else "pause"
            logger.info(f"[BrowserController] LLM-resolved action: {action!r}")

            # ── Special case: close browser/tab ───────────────────────────────
            if action == "close":
                try:
                    self._close()
                    BrowserController._instance = None
                    elapsed = time.perf_counter() - t0
                    logger.info(f"[BrowserController] Browser closed in {elapsed:.2f}s")
                    return _ACTION_RESPONSES.get("close", "Browser closed, sir.")
                except Exception as e:
                    return f"Error closing browser: {e}"

            # ── Special case: skip ad (needs DOM click, not keyboard) ─────────
            if action == "skip_ad":
                try:
                    result = self._skip_youtube_ad()
                    elapsed = time.perf_counter() - t0
                    logger.info(f"[BrowserController] Ad skip attempted in {elapsed:.2f}s")
                    return result
                except Exception as e:
                    logger.warning(f"[BrowserController] Ad skip error: {e}")
                    return f"Couldn't skip the ad: {e}"

            # ── Standard media control ─────────────────────────────────────
            # Use JavaScript API first (100% reliable, no focus needed),
            # fall back to keyboard shortcuts if JS fails.
            if action in ("pause", "play", "stop"):
                try:
                    is_paused = self._page.evaluate("() => document.querySelector('video')?.paused")
                    if action in ("pause", "stop") and is_paused == False:
                        self._page.evaluate("() => document.querySelector('video')?.pause()")
                    elif action == "play" and is_paused == True:
                        self._page.evaluate("() => document.querySelector('video')?.play()")
                    elapsed = time.perf_counter() - t0
                    logger.info(f"[BrowserController] JS control: {action} in {elapsed:.2f}s")
                    return _ACTION_RESPONSES.get(action, f"Done — {action}, sir.")
                except Exception as e:
                    logger.warning(f"[BrowserController] JS control failed, trying keyboard: {e}")

            if action in ("mute", "unmute"):
                try:
                    is_muted = self._page.evaluate("() => document.querySelector('video')?.muted")
                    if action == "mute" and not is_muted:
                        self._page.evaluate("() => { const v = document.querySelector('video'); if(v) v.muted = true; }")
                    elif action == "unmute" and is_muted:
                        self._page.evaluate("() => { const v = document.querySelector('video'); if(v) v.muted = false; }")
                    elapsed = time.perf_counter() - t0
                    return _ACTION_RESPONSES.get(action, f"Done — {action}, sir.")
                except Exception:
                    pass

            if action in ("volume_up", "volume_down"):
                try:
                    delta = 0.1 if action == "volume_up" else -0.1
                    self._page.evaluate(f"() => {{ const v = document.querySelector('video'); if(v) v.volume = Math.max(0, Math.min(1, v.volume + {delta})); }}")
                    return _ACTION_RESPONSES.get(action, f"Done — {action}, sir.")
                except Exception:
                    pass

            if action in ("rewind", "forward"):
                try:
                    delta = -10 if action == "rewind" else 10
                    self._page.evaluate(f"() => {{ const v = document.querySelector('video'); if(v) v.currentTime += {delta}; }}")
                    return _ACTION_RESPONSES.get(action, f"Done — {action}, sir.")
                except Exception:
                    pass

            # ── Now playing: read actual video metadata from DOM ───────────
            if action == "now_playing":
                try:
                    info = self._page.evaluate("""() => {
                        const v = document.querySelector('video');
                        if (!v) return null;
                        // Try structured data first (most accurate)
                        const ld = document.querySelector('script[type="application/ld+json"]');
                        let title = '';
                        if (ld) { try { title = JSON.parse(ld.textContent).name; } catch(e) {} }
                        if (!title) {
                            const og = document.querySelector('meta[property="og:title"]');
                            if (og) title = og.content;
                        }
                        if (!title) title = document.title.replace(/ - YouTube$/, '');
                        // Channel name
                        let channel = '';
                        const ch = document.querySelector('#owner #channel-name a, ytd-video-owner-renderer #channel-name a');
                        if (ch) channel = ch.textContent.trim();
                        return {
                            title: title,
                            channel: channel,
                            paused: v.paused,
                            currentTime: Math.round(v.currentTime),
                            duration: Math.round(v.duration) || 0,
                        };
                    }""")
                    if info and info.get("title"):
                        status = "paused" if info["paused"] else "playing"
                        channel = f" by {info['channel']}" if info.get('channel') else ""
                        # Format time
                        ct = info.get('currentTime', 0)
                        dur = info.get('duration', 0)
                        time_str = ""
                        if dur > 0:
                            ct_m, ct_s = divmod(ct, 60)
                            dur_m, dur_s = divmod(dur, 60)
                            time_str = f" — {ct_m}:{ct_s:02d} of {dur_m}:{dur_s:02d}"
                        return f"Currently {status}: '{info['title']}'{channel}{time_str}, sir."
                    else:
                        return "No video is playing right now, sir."
                except Exception as e:
                    logger.warning(f"[BrowserController] now_playing error: {e}")
                    return "Couldn't detect what's playing, sir."

            # Keyboard shortcut fallback for next/previous/fullscreen/etc.
            key_to_press = _ACTION_TO_KEY.get(action)
            if key_to_press:
                try:
                    self._focus_video_player()
                    self._page.keyboard.press(key_to_press)
                    elapsed = time.perf_counter() - t0
                    logger.info(f"[BrowserController] Key control: {action} → {key_to_press} in {elapsed:.2f}s")
                    return _ACTION_RESPONSES.get(action, f"Done — {action}, sir.")
                except Exception as e:
                    logger.warning(f"[BrowserController] Control error: {e}")
                    return f"Couldn't perform {action}: {e}"
            else:
                # Unknown action — fall through to LLM planning
                logger.info(f"[BrowserController] Unknown action '{action}' — falling through to LLM planning")

        # ── WhatsApp message: send via WhatsApp Web ──────────────────────────
        # Format: whatsapp_message:recipient_name:message_text
        if tool_hint.startswith("whatsapp_message"):
            parts = tool_hint.split(":", 2)  # whatsapp_message:name:message
            recipient = parts[1] if len(parts) > 1 else ""
            message = parts[2] if len(parts) > 2 else ""
            logger.info(f"[BrowserController] WhatsApp: to={recipient!r} msg={message!r}")

            if not recipient:
                return "I need to know who to send the message to, sir."

            try:
                result = self._send_whatsapp_message(recipient, message)
                elapsed = time.perf_counter() - t0
                logger.info(f"[BrowserController] WhatsApp done in {elapsed:.2f}s")
                return result
            except Exception as e:
                logger.error(f"[BrowserController] WhatsApp error: {e}")
                return f"Couldn't send the WhatsApp message: {e}"

        # ── Fast path: hardcoded action sequences for common intents ───────
        if tool_hint in _FAST_PATHS:
            query = _extract_query(task, tool_hint, llm_router=llm_router)
            actions = _resolve_fast_path(tool_hint, query)
            logger.info(f"[BrowserController] FAST PATH: {tool_hint} | query={query!r} | {len(actions)} actions")
            last_result = ""
            for action in actions:
                result = self._execute_action(action)
                last_result = result
                if result.startswith("[ERROR]"):
                    logger.warning(f"[BrowserController] Fast path action error: {result}")
                    break
                logger.info(f"[BrowserController] {action.get('action','?')} → {result[:80]}")
            elapsed = time.perf_counter() - t0
            logger.info(f"[BrowserController] Fast path done in {elapsed:.2f}s")
            return self._build_response(task, self._get_page_state(), last_result, llm_router)

        # ── Slow path: LLM-driven planning for complex/novel tasks ─────────
        max_rounds = self._config.get("max_planning_rounds", 2)
        max_actions = self._config.get("max_action_steps", 10)
        total_actions = 0
        last_result = ""

        for round_num in range(max_rounds):
            page_state = self._get_page_state()
            actions = self._plan_actions(task, page_state, llm_router, last_result)
            if not actions:
                if round_num == 0:
                    return "I couldn't determine what browser actions to take."
                break

            for action in actions:
                if total_actions >= max_actions:
                    break
                result = self._execute_action(action)
                total_actions += 1
                last_result = result
                if result.startswith("[ERROR]"):
                    break
                logger.info(f"[BrowserController] {action.get('action','?')} → {result[:80]}")

            if actions and actions[-1].get("action") == "done":
                break
            has_read = any(a.get("action") in ("read_text", "get_page_info") for a in actions)
            if not has_read and not last_result.startswith("[ERROR]"):
                break

        elapsed = time.perf_counter() - t0
        final_state = self._get_page_state()
        response = self._build_response(task, final_state, last_result, llm_router)
        logger.info(f"[BrowserController] Done in {elapsed:.2f}s | actions={total_actions}")
        return response

    # ── Page State ────────────────────────────────────────────────────────────

    def _get_page_state(self) -> Dict[str, Any]:
        if not self._page or self._page.is_closed():
            return {"url": "about:blank", "title": "", "text": "", "elements": [], "media": {}}
        try:
            url = self._page.url
            title = self._page.title()

            # ── Get actual media state from video element ──────────────────
            media = {}
            try:
                media = self._page.evaluate("""() => {
                    const v = document.querySelector('video');
                    if (!v) return {};
                    return {
                        paused: v.paused,
                        muted: v.muted,
                        volume: Math.round(v.volume * 100),
                        currentTime: Math.round(v.currentTime),
                        duration: Math.round(v.duration) || 0,
                        src: v.src?.substring(0, 100) || '',
                    };
                }""")
            except Exception:
                pass

            # ── For YouTube: get the actual video title from the page ──────
            if "youtube" in url.lower():
                try:
                    yt_title = self._page.evaluate("""() => {
                        // Primary: structured data
                        const ld = document.querySelector('script[type="application/ld+json"]');
                        if (ld) { try { return JSON.parse(ld.textContent).name; } catch(e) {} }
                        // Fallback: meta tag
                        const og = document.querySelector('meta[property="og:title"]');
                        if (og) return og.content;
                        // Fallback: title element (strip " - YouTube")
                        return document.title.replace(/ - YouTube$/, '');
                    }""")
                    if yt_title:
                        title = yt_title
                except Exception:
                    pass

            visible_text = self._page.evaluate("""() => {
                const walker = document.createTreeWalker(
                    document.body, NodeFilter.SHOW_TEXT,
                    { acceptNode: n => {
                        const s = window.getComputedStyle(n.parentElement);
                        if (s.display==='none'||s.visibility==='hidden') return NodeFilter.FILTER_REJECT;
                        return n.textContent.trim().length>1 ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
                    }}
                );
                let t='', c=0;
                while(walker.nextNode()&&c<200){t+=walker.currentNode.textContent.trim()+'\\n';c++;}
                return t;
            }""")
            elements = self._page.evaluate("""() => {
                const res=[], seen=new Set();
                for(const sel of ['a[href]','button','input','textarea','select','[role=button]','[role=link]','video']){
                    for(const el of document.querySelectorAll(sel)){
                        if(res.length>=40) break;
                        const r=el.getBoundingClientRect();
                        if(r.width===0||r.height===0) continue;
                        const text=(el.textContent||el.value||el.title||el.getAttribute('aria-label')||el.placeholder||'').trim().slice(0,80);
                        if(!text&&el.tagName!=='INPUT'&&el.tagName!=='TEXTAREA') continue;
                        const id=el.id?'#'+el.id:'';
                        const cls=el.className&&typeof el.className==='string'?'.'+el.className.trim().split(/\\s+/).slice(0,2).join('.'):'';
                        const key=el.tagName+id+text.slice(0,30);
                        if(seen.has(key)) continue; seen.add(key);
                        res.push({tag:el.tagName.toLowerCase(),id,class:cls,type:el.type||'',text,
                            href:(el.href||'').slice(0,120),name:el.name||'',placeholder:el.placeholder||''});
                    }
                }
                return res;
            }""")
            return {"url": url, "title": title, "text": (visible_text or "")[:3000], "elements": elements[:40], "media": media}
        except Exception as e:
            logger.warning(f"[BrowserController] Page state error: {e}")
            return {"url": "unknown", "title": "", "text": "", "elements": [], "media": {}}

    # ── Action Planning ───────────────────────────────────────────────────────

    def _plan_actions(self, task, page_state, llm_router, last_result=""):
        from config.prompts import BROWSER_ACTION_PLANNER_PROMPT
        max_steps = self._config.get("max_action_steps", 15)
        elements_str = ""
        if page_state.get("elements"):
            lines = []
            for i, el in enumerate(page_state["elements"][:30]):
                s = el.get("id") or el.get("class") or el.get("tag", "?")
                line = f"  [{i}] <{el.get('tag','?')}> {s} | text=\"{el.get('text','')[:50]}\""
                if el.get("href"):
                    line += f" | href=\"{el['href'][:60]}\""
                if el.get("name"):
                    line += f" | name=\"{el['name']}\""
                lines.append(line)
            elements_str = "\n".join(lines)

        sys_prompt = BROWSER_ACTION_PLANNER_PROMPT.format(max_steps=max_steps)
        user_prompt = (
            f"TASK: {task}\n\nCURRENT PAGE:\n  URL: {page_state.get('url','about:blank')}\n"
            f"  Title: {page_state.get('title','(none)')}\n\n"
            f"VISIBLE TEXT (truncated):\n{(page_state.get('text','') or '(empty)')[:1500]}\n\n"
            f"INTERACTIVE ELEMENTS:\n{elements_str or '(none)'}\n"
        )
        if last_result:
            user_prompt += f"\nLAST ACTION RESULT: {last_result[:500]}\n"
        user_prompt += (
            "\nOutput ONLY a JSON array of actions. No explanation. No markdown fences.\n"
            'Example: [{"action":"navigate","url":"https://youtube.com"},{"action":"click","selector":"input[name=search_query]"}]'
        )

        try:
            from config.settings import MODEL_REGISTRY
            model_name = MODEL_REGISTRY["reasoning"]["name"]
            raw = llm_router.direct_chat(
                user_input    = user_prompt,
                system_prompt = sys_prompt,
                model_name    = model_name,
            )["response"].strip()
            return self._parse_actions(raw)
        except Exception as e:
            logger.error(f"[BrowserController] Planning failed: {e}")
            return []

    def _parse_actions(self, raw: str) -> List[Dict[str, Any]]:
        if not raw:
            return []
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
        cleaned = re.sub(r",\s*\]", "]", cleaned)
        cleaned = re.sub(r",\s*}", "}", cleaned)
        try:
            actions = json.loads(cleaned)
            if isinstance(actions, list):
                return [a for a in actions if isinstance(a, dict) and "action" in a]
            if isinstance(actions, dict) and "action" in actions:
                return [actions]
            return []
        except json.JSONDecodeError as e:
            logger.warning(f"[BrowserController] JSON parse fail: {e} | raw={cleaned[:200]}")
            return []

    # ── Action Executor ───────────────────────────────────────────────────────

    def _execute_action(self, action: Dict[str, Any]) -> str:
        act = action.get("action", "").lower().strip()
        timeout = self._config.get("action_timeout_ms", 10000)
        try:
            if act == "navigate":
                url = action.get("url", "")
                if not url.startswith("http"):
                    url = "https://" + url
                self._page.goto(url, wait_until="domcontentloaded", timeout=timeout)
                self._page.wait_for_timeout(400)
                return f"Navigated to {self._page.url}"

            elif act == "click":
                return self._smart_click(action.get("selector", ""), action.get("text", ""), timeout)

            elif act == "type":
                selector = action.get("selector", "")
                text = action.get("text", "")
                if selector:
                    el = self._find_element(selector, timeout)
                    if el:
                        el.fill("")
                        el.fill(text)
                        return f"Typed '{text}' into {selector}"
                    return f"[ERROR] Element not found: {selector}"
                self._page.keyboard.type(text, delay=50)
                return f"Typed '{text}'"

            elif act == "press":
                key = action.get("key", "Enter")
                self._page.keyboard.press(key)
                self._page.wait_for_timeout(400)
                return f"Pressed {key}"

            elif act == "wait":
                seconds = min(action.get("seconds", 2), 10)
                self._page.wait_for_timeout(int(seconds * 1000))
                return f"Waited {seconds}s"

            elif act == "wait_for":
                sel = action.get("selector", "")
                wt = min(action.get("timeout", 10), 30) * 1000
                try:
                    self._page.wait_for_selector(sel, timeout=wt)
                    return f"Element {sel} appeared"
                except Exception:
                    return f"[ERROR] Timeout waiting for {sel}"

            elif act == "scroll":
                d = action.get("direction", "down")
                amt = action.get("amount", 500)
                self._page.mouse.wheel(0, amt if d == "down" else -amt)
                self._page.wait_for_timeout(300)
                return f"Scrolled {d} {amt}px"

            elif act == "read_text":
                sel = action.get("selector", "body")
                el = self._page.query_selector(sel)
                if el:
                    return f"PAGE CONTENT:\n{el.inner_text()[:3000]}"
                return f"[ERROR] Element {sel} not found"

            elif act == "screenshot":
                sdir = self._base_dir / "data" / "screenshots"
                sdir.mkdir(parents=True, exist_ok=True)
                fp = sdir / f"browser_{int(time.time())}.png"
                self._page.screenshot(path=str(fp))
                return f"Screenshot saved: {fp}"

            elif act == "go_back":
                self._page.go_back(wait_until="domcontentloaded", timeout=timeout)
                return f"Went back to {self._page.url}"

            elif act == "go_forward":
                self._page.go_forward(wait_until="domcontentloaded", timeout=timeout)
                return f"Went forward to {self._page.url}"

            elif act == "new_tab":
                url = action.get("url", "about:blank")
                self._page = self._context.new_page()
                if url != "about:blank":
                    self._page.goto(url, wait_until="domcontentloaded", timeout=timeout)
                return f"Opened new tab: {url}"

            elif act == "close_tab":
                if len(self._context.pages) > 1:
                    self._page.close()
                    self._page = self._context.pages[-1]
                    return f"Closed tab. Active: {self._page.url}"
                return "Cannot close the last tab."

            elif act == "get_page_info":
                s = self._get_page_state()
                return f"URL: {s['url']}\nTitle: {s['title']}\nText: {s['text'][:1000]}"

            elif act == "hover":
                el = self._find_element(action.get("selector", ""), timeout)
                if el:
                    el.hover()
                    return f"Hovered over element"
                return "[ERROR] Hover target not found"

            elif act == "select_option":
                el = self._find_element(action.get("selector", ""), timeout)
                if el:
                    el.select_option(action.get("value", ""))
                    return "Option selected"
                return "[ERROR] Select element not found"

            elif act == "done":
                return action.get("message", "Task completed.")

            else:
                return f"[ERROR] Unknown action: {act}"
        except Exception as e:
            logger.error(f"[BrowserController] '{act}' error: {e}")
            return f"[ERROR] {act} failed: {e}"

    # ── Smart Click ───────────────────────────────────────────────────────────

    def _smart_click(self, selector: str, text: str, timeout: int) -> str:
        if selector:
            el = self._find_element(selector, timeout)
            if el:
                try:
                    el.scroll_into_view_if_needed(timeout=3000)
                    el.click(timeout=timeout)
                    self._page.wait_for_timeout(400)
                    return f"Clicked: {selector}"
                except Exception:
                    pass
        if text:
            try:
                loc = self._page.get_by_text(text, exact=False).first
                loc.scroll_into_view_if_needed(timeout=3000)
                loc.click(timeout=timeout)
                self._page.wait_for_timeout(400)
                return f"Clicked by text: '{text}'"
            except Exception:
                pass
            for role in ["button", "link"]:
                try:
                    loc = self._page.get_by_role(role, name=text).first
                    loc.click(timeout=timeout)
                    self._page.wait_for_timeout(400)
                    return f"Clicked {role}: '{text}'"
                except Exception:
                    continue
        return f"[ERROR] Could not click. selector='{selector}', text='{text}'"

    def _find_element(self, selector: str, timeout: int = 5000):
        try:
            el = self._page.wait_for_selector(selector, timeout=timeout)
            if el:
                return el
        except Exception:
            pass
        fallbacks = []
        if selector.startswith("#"):
            fallbacks.append(f"[id='{selector[1:]}']")
        if "." in selector:
            parts = selector.split(".")
            if len(parts) >= 2:
                fallbacks.append(f"[class*='{parts[-1]}']")
        for fb in fallbacks:
            try:
                el = self._page.wait_for_selector(fb, timeout=2000)
                if el:
                    return el
            except Exception:
                continue
        return None

    # ── Video Player Focus ────────────────────────────────────────────────────

    def _focus_video_player(self) -> None:
        """
        Ensures keyboard shortcuts reach the YouTube video player.
        YouTube keyboard shortcuts only work when the player has focus.
        Tries multiple strategies:
          1. Click the video element directly
          2. Click the player container
          3. Fall back to clicking body
        """
        try:
            # Strategy 1: Click the HTML5 video element
            video = self._page.query_selector("video")
            if video:
                try:
                    video.click(timeout=1000)
                    self._page.wait_for_timeout(100)
                    return
                except Exception:
                    pass

            # Strategy 2: Click the YouTube player container
            for sel in ["#movie_player", ".html5-video-player", "#player"]:
                player = self._page.query_selector(sel)
                if player:
                    try:
                        player.click(timeout=1000)
                        self._page.wait_for_timeout(100)
                        return
                    except Exception:
                        continue

            # Strategy 3: Fallback — click body
            self._page.click("body", timeout=2000)
            self._page.wait_for_timeout(100)
        except Exception as e:
            logger.debug(f"[BrowserController] _focus_video_player: {e}")

    # ── YouTube Ad Skipper ────────────────────────────────────────────────────

    def _skip_youtube_ad(self) -> str:
        """
        Attempts to skip a YouTube ad using multiple strategies:
          1. Click the "Skip Ad" / "Skip Ads" button (most common)
          2. Click the "Skip" text button variant
          3. Wait briefly and retry if the skip button hasn't appeared yet

        Returns a human-readable status string.
        """
        # All known YouTube skip-ad button selectors (they change often)
        _SKIP_SELECTORS = [
            ".ytp-skip-ad-button",
            ".ytp-ad-skip-button",
            ".ytp-ad-skip-button-modern",
            "button.ytp-ad-skip-button",
            "button.ytp-ad-skip-button-modern",
            ".ytp-ad-skip-button-container button",
            "[id*='skip-button']",
            ".videoAdUiSkipButton",
        ]

        # Try each selector
        for attempt in range(2):  # Two rounds — second after a short wait
            for sel in _SKIP_SELECTORS:
                try:
                    btn = self._page.query_selector(sel)
                    if btn and btn.is_visible():
                        btn.click(timeout=2000)
                        self._page.wait_for_timeout(300)
                        logger.info(f"[BrowserController] Ad skipped via {sel}")
                        return "Ad skipped, sir."
                except Exception:
                    continue

            # Try text-based matching as fallback
            try:
                skip_loc = self._page.get_by_text("Skip Ad", exact=False).first
                if skip_loc:
                    skip_loc.click(timeout=2000)
                    self._page.wait_for_timeout(300)
                    logger.info("[BrowserController] Ad skipped via text match")
                    return "Ad skipped, sir."
            except Exception:
                pass

            try:
                skip_loc = self._page.get_by_text("Skip Ads", exact=False).first
                if skip_loc:
                    skip_loc.click(timeout=2000)
                    self._page.wait_for_timeout(300)
                    logger.info("[BrowserController] Ad skipped via 'Skip Ads' text")
                    return "Ad skipped, sir."
            except Exception:
                pass

            # If first attempt failed, wait for the skip button to appear
            if attempt == 0:
                logger.info("[BrowserController] Skip button not found yet, waiting 3s...")
                self._page.wait_for_timeout(3000)

        # Check if there's even an ad playing
        try:
            ad_showing = self._page.query_selector(".ytp-ad-player-overlay, .ad-showing, .ytp-ad-text")
            if ad_showing:
                return "The ad isn't skippable yet, sir. Please wait a few seconds."
        except Exception:
            pass

        return "No ad detected on the page, sir."

    def _send_whatsapp_message(self, recipient: str, message: str) -> str:
        """
        Sends a WhatsApp message via WhatsApp Web automation.
        Uses multiple fallback selectors — resilient to WhatsApp DOM changes.
        Opens in a new tab so it doesn't disrupt YouTube or other pages.
        """
        import time as _time

        logger.info(f"[BrowserController] WhatsApp: sending to {recipient!r}")

        try:
            original_page = self._page
            current_url = original_page.url

            # ── Step 1: Open WhatsApp Web in a NEW TAB ─────────────────────
            if "web.whatsapp.com" not in current_url:
                page = self._context.new_page()
                page.goto("https://web.whatsapp.com", timeout=30000)
                logger.info("[BrowserController] WhatsApp: opened in new tab")
            else:
                page = original_page

            # ── Step 2: Wait for WhatsApp to fully load ────────────────────
            # The #side panel ONLY appears when the user is authenticated.
            # If WhatsApp shows the login/QR page, #side won't exist.
            try:
                page.wait_for_load_state("networkidle", timeout=30000)
            except Exception:
                pass

            _time.sleep(1)  # Brief render wait

            # Check if we're on the LOGIN page (not authenticated)
            is_login_page = False
            try:
                body_text = page.inner_text("body")
                if any(phrase in body_text for phrase in [
                    "Log in with QR code", "Enter phone number",
                    "Scan this QR code", "Download WhatsApp",
                    "Use WhatsApp on your computer",
                ]):
                    is_login_page = True
            except Exception:
                pass

            if is_login_page:
                logger.info("[BrowserController] WhatsApp: login page — waiting for auth")
                try:
                    page.wait_for_selector(
                        '#side, #pane-side, [data-testid="chat-list"]',
                        timeout=120000,
                    )
                    logger.info("[BrowserController] WhatsApp: auth successful!")
                    _time.sleep(2)
                except Exception:
                    return (
                        "WhatsApp Web is not logged in, sir. "
                        "I opened it — please scan the QR code, then try again."
                    )
            else:
                # Wait for #side (chat list) — fast timeout since already loaded
                try:
                    page.wait_for_selector('#side, #pane-side', timeout=8000)
                    logger.info("[BrowserController] WhatsApp loaded")
                except Exception:
                    return "WhatsApp didn't fully load, sir. Please try again."

            _time.sleep(0.5)

            # ── Step 3: Find and click the search box ──────────────────────
            # WhatsApp uses <INPUT> elements (not contenteditable divs).
            # Prioritize INPUT-based selectors, then fall back to older formats.
            _SEARCH_SELECTORS = [
                # Current WhatsApp Web (2024+): native INPUT element
                'input[aria-label="Search or start a new chat"]',
                'input[data-tab="3"]',
                'input[role="textbox"]',
                'input[placeholder*="Search"]',
                '[data-testid="chat-list-search"] input',
                '#side input[type="text"]',
                # Older WhatsApp Web: contenteditable div
                '[aria-label="Search input textbox"]',
                '[aria-label="Search or start new chat"]',
                'div[contenteditable="true"][data-tab="3"]',
                '#side div[contenteditable="true"]',
            ]

            search_box = None
            for sel in _SEARCH_SELECTORS:
                try:
                    el = page.locator(sel).first
                    if el.is_visible(timeout=1500):
                        search_box = el
                        logger.info(f"[BrowserController] WhatsApp search box: {sel!r}")
                        break
                except Exception:
                    continue

            # Last resort: any visible input in #side
            if search_box is None:
                try:
                    el = page.locator('#side input, #pane-side input').first
                    if el.is_visible(timeout=3000):
                        search_box = el
                        logger.info("[BrowserController] WhatsApp search: generic #side input")
                except Exception:
                    pass

            if search_box is None:
                return "Couldn't find the WhatsApp search box, sir. The interface may have changed."

            # ── Step 4: Type the contact name ──────────────────────────────
            search_box.click()
            _time.sleep(0.3)
            # Use fill() for INPUT elements (clears + types in one call)
            try:
                search_box.fill(recipient)
            except Exception:
                # Fallback for contenteditable divs
                page.keyboard.press("Control+a")
                page.keyboard.press("Backspace")
                _time.sleep(0.3)
                page.keyboard.type(recipient, delay=50)
            logger.info(f"[BrowserController] WhatsApp: typed {recipient!r} in search")
            _time.sleep(1.5)

            # ── Step 5: Click on the matching contact ──────────────────────
            contact_found = False

            for strategy, sel in [
                ("exact title", f'span[title="{recipient}" i]'),
                ("partial title", f'span[title*="{recipient}" i]'),
                ("text content", f'span:has-text("{recipient}")'),
            ]:
                if contact_found:
                    break
                try:
                    el = page.locator(sel).first
                    if el.is_visible(timeout=2000):
                        el.click()
                        contact_found = True
                        logger.info(f"[BrowserController] WhatsApp contact: {strategy}")
                except Exception:
                    continue

            # Last resort: arrow down + enter
            if not contact_found:
                try:
                    page.keyboard.press("ArrowDown")
                    _time.sleep(0.3)
                    page.keyboard.press("Enter")
                    contact_found = True
                    logger.info("[BrowserController] WhatsApp contact: ArrowDown+Enter")
                except Exception:
                    pass

            if not contact_found:
                return f"Couldn't find '{recipient}' in your WhatsApp contacts, sir."

            _time.sleep(1)

            if not message:
                return f"I've opened the chat with {recipient}, sir. What would you like me to say?"

            # ── Step 7: Find the message input box ─────────────────────────
            # WhatsApp may use INPUT or contenteditable for message box.
            _MSG_SELECTORS = [
                # Current WhatsApp: may be INPUT or contenteditable
                'input[aria-label="Type a message"]',
                '[aria-label="Type a message"]',
                'input[data-tab="10"]',
                'input[data-tab="6"]',
                '#main input[type="text"]',
                '#main footer input',
                'footer input[type="text"]',
                '#main [role="textbox"]',
                # Older WhatsApp: contenteditable div
                'div[contenteditable="true"][data-tab="10"]',
                'div[contenteditable="true"][data-tab="6"]',
                'footer div[contenteditable="true"]',
                '#main div[contenteditable="true"]',
            ]

            msg_box = None
            for sel in _MSG_SELECTORS:
                try:
                    el = page.locator(sel).first
                    if el.is_visible(timeout=1500):
                        msg_box = el
                        logger.info(f"[BrowserController] WhatsApp msg input: {sel!r}")
                        break
                except Exception:
                    continue

            # Last resort: any visible input or contenteditable in #main
            if msg_box is None:
                try:
                    el = page.locator('#main input, #main [contenteditable="true"]').last
                    if el.is_visible(timeout=3000):
                        msg_box = el
                        logger.info("[BrowserController] WhatsApp msg input: generic #main")
                except Exception:
                    pass

            if msg_box is None:
                return f"Opened {recipient}'s chat but couldn't find the message input, sir."

            # ── Step 8: Type and send ──────────────────────────────────────
            msg_box.click()
            _time.sleep(0.3)
            # Use fill() for INPUT elements, keyboard.type for contenteditable
            try:
                msg_box.fill(message)
            except Exception:
                page.keyboard.type(message, delay=30)
            _time.sleep(0.3)
            page.keyboard.press("Enter")
            logger.info(f"[BrowserController] WhatsApp: sent to {recipient!r}")
            _time.sleep(0.5)

            if page != original_page:
                page.close()
                original_page.bring_to_front()
                self._page = original_page
                logger.info("[BrowserController] WhatsApp: back to original tab")

            return f"Message sent to {recipient}, sir."

        except Exception as e:
            logger.error(f"[BrowserController] WhatsApp error: {e}")
            return f"WhatsApp messaging failed: {e}"

    def _build_response(self, task, final_state, last_result, llm_router):
        """
        Generates a concise spoken response.
        - YouTube / simple nav → static templates (fast)
        - Search results / page content → ALWAYS LLM synthesized (never raw text)
        """
        import re
        title = final_state.get("title", "")
        url   = final_state.get("url", "")

        # ── YouTube: static template ──────────────────────────────────────────
        if "youtube" in url.lower():
            if title:
                return f"Playing '{title}' on YouTube now, sir."
            return "Playing on YouTube now, sir."

        # ── Search results or page content: LLM synthesis ─────────────────────
        content = ""
        if last_result and "PAGE CONTENT" in last_result:
            content = last_result.replace("PAGE CONTENT:\n", "").strip()
        elif last_result and len(last_result) > 50 and not last_result.startswith("[ERROR]"):
            content = last_result.strip()

        if content and llm_router:
            try:
                from config.settings import MODEL_REGISTRY
                model = MODEL_REGISTRY["reasoning"]["name"]

                # Detect depth signals in original task
                depth_signals = [
                    "go deep", "tell me more", "elaborate", "in detail",
                    "give me more", "explain more", "deep dive", "thoroughly",
                    "everything about", "all about",
                ]
                wants_depth = any(s in task.lower() for s in depth_signals)

                if wants_depth:
                    length_guide = (
                        "Give a thorough, detailed spoken answer. "
                        "Cover background, key facts, significance, and interesting details."
                    )
                else:
                    length_guide = (
                        "Answer in 3-5 natural spoken sentences. "
                        "Cover the most important facts. Include one interesting detail."
                    )

                system = (
                    "You are Jarvis, a highly intelligent voice AI assistant. "
                    f"{length_guide} "
                    "No bullet points. No URLs. No markdown. No brackets. "
                    "Speak in natural, connected English sentences. "
                    "Address the user as 'sir' at most once. "
                    "Sound like you genuinely know the answer."
                )
                user_prompt = (
                    f"Question: {task}\n\n"
                    f"Information found:\n{content[:2500]}\n\n"
                    f"Answer:"
                )

                result = llm_router.direct_chat(
                    user_input    = user_prompt,
                    system_prompt = system,
                    model_name    = model,
                )
                answer = result.get("response", "").strip()

                if answer:
                    # Sanitize for TTS
                    answer = re.sub(r'https?://\S+', '', answer)
                    answer = re.sub(r'\[.*?\]', '', answer)
                    answer = re.sub(r'[*#`_~>]', '', answer)
                    answer = re.sub(r'\s{2,}', ' ', answer).strip()
                    return answer

            except Exception as e:
                logger.error(f"[BrowserController] LLM synthesis error: {e}")

        # ── Simple navigation: static template ────────────────────────────────
        if title:
            return f"Done — currently on '{title}', sir."
        return "Browser task completed, sir."

