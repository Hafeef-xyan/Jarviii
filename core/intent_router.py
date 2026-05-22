"""
core/intent_router.py

PURPOSE:
  Classifies each user query into one of three routing tiers and dispatches
  to the appropriate handler — direct LLM, single-tool executor, or the
  full multi-step LangGraph agent workflow.

ROUTING TIERS:
  direct      → Simple chitchat / question. LLMRouter handles it directly.
                Returns {"type": "direct", "response": None}
  single_tool → One clear tool action (e.g. "what time is it?").
                ExecutorAgent runs the correct tool immediately.
                Returns {"type": "agent", "response": str}
  multi_step  → Complex goal needing planning + multiple steps.
                WorkflowEngine.run(goal) is invoked.
                Returns {"type": "agent", "response": str}

USAGE (from main.py):
  from core.intent_router import IntentRouter
  ir     = IntentRouter(router, agent_manager)
  result = ir.route(clean_text)
  if result["type"] == "agent":
      response = result["response"]
  else:
      # fall through to LLMRouter as before
      response = llm_router.route(clean_text)["response"]
"""

import re
import time
from utils.logger import setup_logger
from config.settings import AGENT_CONFIG

logger = setup_logger(__name__)

_NO_TOOL_RESPONSE = "I don't have the capability to do that currently, sir."

# ── Classification prompt ─────────────────────────────────────────────────────

_CLASSIFY_PROMPT = """Classify this user message into EXACTLY ONE category:

  direct      — Simple question, chitchat, or something answerable in one LLM response.
  single_tool — Needs exactly ONE tool action: web search, read/write file, run command,
                get date/time, calendar event. Clear, self-contained action.
  multi_step  — Complex goal requiring planning, multiple actions, or research + synthesis.

Rules:
- Output ONLY the single category word. Nothing else.
- When unsure between single_tool and multi_step, choose multi_step.
- When unsure between direct and single_tool, choose direct.

User message: {user_input}
Category:"""

_VALID_TIERS = {"direct", "single_tool", "multi_step"}

# ── Auth command short-circuit ────────────────────────────────────────────────
# These patterns must NEVER reach the agent system — they control auth state
# and must always be handled directly by the LLM / main.py auth logic.
_AUTH_PATTERNS = [
    "full power",
    "guest mode",
    "lock",
    "unlock",
    "switch mode",
]


class IntentRouter:
    """
    Three-tier intent classifier and dispatcher.

    Args:
        router        : LLMRouter instance (uses phi3:mini for fast classification)
        agent_manager : AgentManager instance (provides executor + workflow_engine)
    """

    def __init__(self, router, agent_manager, memory_manager=None):
        self._router = router
        self._am     = agent_manager
        self._memory = memory_manager
        logger.info("[IntentRouter] Initialised — 3-tier routing active.")

    def route(self, user_input: str, on_intent_detected=None) -> dict:
        """
        Main entry point. Call this from main.py before falling back to LLMRouter.

        Args:
            user_input : Cleaned user text (auth-processed).
            on_intent_detected: Optional callback(tier, tool_hint) called before execution.

        Returns:
            {
              "type":     "direct" | "agent",
              "response": str | None,   # None only when type == "direct"
              "tier":     "direct" | "single_tool" | "multi_step",
              "category": str,
              "tool_hint": str,
            }
        """
        if not user_input.strip():
            return {"type": "direct", "response": None, "tier": "direct", "category": "chitchat", "tool_hint": ""}

        # ── Auth command guard — bypass phi3 entirely ─────────────────────────
        lower = user_input.lower()
        if any(pat in lower for pat in _AUTH_PATTERNS):
            logger.info(
                f"[IntentRouter] auth command detected — short-circuiting to direct "
                f"| input={user_input[:60]!r}"
            )
            return {"type": "direct", "response": None, "tier": "direct", "category": "chitchat", "tool_hint": ""}

        t0   = time.perf_counter()
        tier, tool_hint, category = self._classify(user_input)

        logger.info(f"[IntentRouter] tier={tier!r} | input={user_input[:60]!r}")

        if tier == "direct":
            return {"type": "direct", "response": None, "tier": "direct", "category": category, "tool_hint": ""}

        elif tier == "single_tool":
            if on_intent_detected:
                on_intent_detected(tier, tool_hint)
            response = self._handle_single_tool(user_input, tool_hint)
            return {"type": "agent", "response": response, "tier": tier, "tool_hint": tool_hint}

        else:   # multi_step
            if on_intent_detected:
                on_intent_detected(tier, "")
            response = self._handle_multi_step(user_input)
            return {"type": "agent", "response": response, "tier": tier, "tool_hint": ""}

    # ── Private handlers ──────────────────────────────────────────────────────

    def _classify(self, user_input: str) -> tuple[str, str, str]:
        """
        Fully semantic intent classification — the LLM is the ONLY brain.

        NO keyword matching. NO regex. The LLM understands what the user
        MEANS, regardless of how they phrase it — just like ChatGPT.

        The LLM classifies into categories including browser_control,
        then a second fast LLM call resolves the specific action
        (pause/next/skip_ad/etc.).

        Returns (tier, tool_hint, category)
        """
        # ══════════════════════════════════════════════════════════════════════
        # SINGLE TIER: LLM SEMANTIC CLASSIFICATION
        # The LLM understands what the user MEANS, not what words they used.
        # "enough of this", "shut it", "I don't want to hear this anymore"
        # → all understood as "pause the playback"
        # ══════════════════════════════════════════════════════════════════════
        llm_result = self._llm_classify(user_input)
        if llm_result:
            return llm_result

        # Fallback: if LLM classify fails entirely, treat as chitchat
        return "direct", "", "chitchat"

    def _llm_classify(self, user_input: str) -> tuple[str, str, str] | None:
        """
        Primary LLM-based semantic classifier — the ONLY intent detection layer.

        The LLM understands ALL intents purely from meaning, including:
        - Browser media controls (pause, skip, next, volume, etc.)
        - Music playback requests
        - Web searches
        - Navigation
        - Everything else

        No keywords. No regex. Pure semantic understanding.
        """
        try:
            from config.settings import MODEL_REGISTRY
            model = MODEL_REGISTRY["reasoning"]["name"]

            prompt = (
                "You are Jarvis's intent classifier. Classify the user's input into exactly ONE category.\n\n"
                "CATEGORIES:\n"
                "  chitchat — ANY question, conversation, opinion, personal query, greeting, or request for knowledge.\n"
                "             Jarvis should answer from his own intelligence, NOT from the web.\n"
                "  youtube_play — User wants to PLAY music, a song, or a video. Must be a NEW play request.\n"
                "  browser_control — User wants to CONTROL something already playing or showing in the browser.\n"
                "                    This includes: pause, stop, resume, next, previous, skip ad, mute, unmute,\n"
                "                    volume up/down, fullscreen, rewind, forward, or closing the browser/tab.\n"
                "                    The user may express this in ANY way — they don't need to use specific words.\n"
                "  whatsapp_message — User wants to SEND A MESSAGE via WhatsApp to someone.\n"
                "                     This includes: send message, text someone, WhatsApp someone, tell someone.\n"
                "                     The user may also mention a relationship (friend, mother, brother, etc.)\n"
                "  search_and_read — User EXPLICITLY wants to search the web for information.\n"
                "  navigate_browser — User wants to OPEN a specific website or URL.\n"
                "  run_shell — User wants to RUN a system command or terminal command.\n"
                "  memory_store — User is telling Jarvis to REMEMBER something about them.\n\n"
                "CRITICAL RULES:\n"
                "- If the user is asking a QUESTION → chitchat\n"
                "- If the user wants to CONTROL what's currently playing (stop, pause, skip, next, etc.) → browser_control\n"
                "- If the user wants to SEND A MESSAGE to someone → whatsapp_message\n"
                "- 'send a message to X', 'text X', 'tell X that', 'WhatsApp X' → whatsapp_message\n"
                "- 'enough', 'shut it', 'I don't want to hear this', 'that's enough' → browser_control (stop/pause)\n"
                "- 'skip this', 'next one', 'change it', 'something else' → browser_control (skip/next)\n"
                "- 'get rid of the ad', 'I hate this ad', 'skip this garbage' → browser_control (skip ad)\n"
                "- 'make it louder', 'I can't hear it', 'too loud' → browser_control (volume)\n"
                "- 'close the browser', 'close this', 'shut the browser' → browser_control (close)\n"
                "- 'what song is playing', 'which song is this', 'what's this song' → browser_control (now_playing)\n"
                "- ONLY use youtube_play for NEW play requests ('play X', 'put on Y', 'I want to listen to Z')\n"
                "- ONLY use search_and_read if user EXPLICITLY wants to search the web\n"
                "- When in doubt between chitchat and browser_control → chitchat\n\n"
                "EXAMPLES:\n"
                "  'hello' → chitchat\n"
                "  'how are you doing?' → chitchat\n"
                "  'who is Michael Jackson?' → chitchat\n"
                "  'what is quantum computing?' → chitchat\n"
                "  'I had a bad day' → chitchat\n"
                "  'play some relaxing music' → youtube_play\n"
                "  'I want to listen to Eminem' → youtube_play\n"
                "  'put on some jazz' → youtube_play\n"
                "  'stop the song' → browser_control\n"
                "  'pause it' → browser_control\n"
                "  'enough' → browser_control\n"
                "  'shut it' → browser_control\n"
                "  'I don't want to hear this anymore' → browser_control\n"
                "  'next song' → browser_control\n"
                "  'play next' → browser_control\n"
                "  'change this song' → browser_control\n"
                "  'skip the ad' → browser_control\n"
                "  'get rid of this ad' → browser_control\n"
                "  'make it louder' → browser_control\n"
                "  'too loud' → browser_control\n"
                "  'mute' → browser_control\n"
                "  'resume' → browser_control\n"
                "  'continue playing' → browser_control\n"
                "  'go back to the previous song' → browser_control\n"
                "  'rewind a bit' → browser_control\n"
                "  'close the browser' → browser_control\n"
                "  'close that tab' → browser_control\n"
                "  'what song is this' → browser_control\n"
                "  'which song is playing' → browser_control\n"
                "  'what's playing right now' → browser_control\n"
                "  'send a message to sarang' → whatsapp_message\n"
                "  'text my mother hello' → whatsapp_message\n"
                "  'send hai to immachi' → whatsapp_message\n"
                "  'tell ravi that I will be late' → whatsapp_message\n"
                "  'WhatsApp my friend' → whatsapp_message\n"
                "  'message my brother saying good morning' → whatsapp_message\n"
                "  'search about Allen Solly' → search_and_read\n"
                "  'google the latest iPhone specs' → search_and_read\n"
                "  'open youtube' → navigate_browser\n"
                "  'go to github.com' → navigate_browser\n"
                "  'remember that I like rose color' → memory_store\n"
                "  'my birthday is March 15th' → memory_store\n"
                "  'run pip install flask' → run_shell\n\n"
                f"Input: {user_input}\n"
                "Category:"
            )

            result = self._router.direct_chat(
                user_input    = prompt,
                system_prompt = "Output ONE word only. No explanation. No punctuation.",
                model_name    = model,
            )
            raw = result.get("response", "").strip().lower().replace(".", "").replace(",", "")
            # Take only the first word (the category)
            raw = raw.split()[0] if raw.split() else ""

            logger.info(f"[IntentRouter] LLM semantic classify: '{user_input[:50]}' → {raw!r}")

            # ── browser_control: resolve the specific action via a second LLM call ──
            if raw == "browser_control":
                action = self._resolve_browser_action(user_input)
                tool_hint = f"browser_control:{action}"
                logger.info(f"[IntentRouter] Browser action resolved: '{user_input[:50]}' → {action!r}")
                return "single_tool", tool_hint, ""

            # ── whatsapp_message: resolve recipient + message via second LLM call ──
            if raw == "whatsapp_message":
                params = self._resolve_whatsapp_params(user_input)
                # Store relationship info to memory if present
                if params.get("relationship") and params.get("recipient_raw") and self._memory:
                    self._memory.store_contact(
                        name=params["recipient_raw"],
                        relationship=params["relationship"]
                    )
                    logger.info(
                        f"[IntentRouter] Stored contact: {params['recipient_raw']!r} "
                        f"= {params['relationship']!r}"
                    )
                # Resolve the recipient (e.g., "my mother" → "immachi")
                recipient_raw = params.get("recipient_raw", "")
                if self._memory:
                    resolved = self._memory.resolve_contact(
                        recipient_raw, llm_router=self._router
                    )
                else:
                    resolved = recipient_raw
                message = params.get("message", "")
                tool_hint = f"whatsapp_message:{resolved}:{message}"
                logger.info(
                    f"[IntentRouter] WhatsApp resolved: recipient={resolved!r} "
                    f"message={message!r}"
                )
                return "single_tool", tool_hint, ""

            _TOOL_HINTS = {
                "youtube_play":      ("single_tool", "youtube_play", ""),
                "search_and_read":   ("single_tool", "search_and_read", ""),
                "navigate_browser":  ("single_tool", "navigate_browser", ""),
                "run_shell":         ("single_tool", "run_shell", ""),
                "memory_store":      ("single_tool", "memory", ""),
            }
            if raw in _TOOL_HINTS:
                return _TOOL_HINTS[raw]

            # chitchat or anything else → direct
            if raw == "chitchat" or raw not in _TOOL_HINTS:
                return "direct", "", "chitchat"

            return None

        except Exception as e:
            logger.warning(f"[IntentRouter] LLM classify error: {e}")
            return None

    def _resolve_browser_action(self, user_input: str) -> str:
        """
        Second-stage LLM call: determines the SPECIFIC browser action
        from the user's natural language.

        The LLM understands meaning, not keywords:
          "enough of this"          → pause
          "I hate this ad"          → skip_ad
          "something else please"   → next
          "I can't hear anything"   → volume_up
          "close that"              → close

        Returns one of the canonical action names.
        """
        try:
            from config.settings import MODEL_REGISTRY
            model = MODEL_REGISTRY["reasoning"]["name"]

            prompt = (
                "The user wants to control their browser/media. "
                "Determine the SPECIFIC action they want.\n\n"
                "ACTIONS (output EXACTLY one of these words):\n"
                "  pause     — stop/pause/halt what's playing\n"
                "  play      — resume/unpause/continue playback\n"
                "  next      — skip to next song/video\n"
                "  previous  — go back to previous song/video\n"
                "  skip_ad   — skip the advertisement\n"
                "  mute      — mute the audio\n"
                "  unmute    — unmute the audio\n"
                "  volume_up — increase the volume / make it louder\n"
                "  volume_down — decrease the volume / make it quieter\n"
                "  fullscreen — toggle fullscreen mode\n"
                "  rewind    — go back / rewind a few seconds\n"
                "  forward   — skip ahead / fast forward a few seconds\n"
                "  close     — close the browser or tab\n"
                "  now_playing — tell me what song/video is currently playing\n\n"
                "EXAMPLES:\n"
                "  'stop the song' → pause\n"
                "  'enough' → pause\n"
                "  'shut it' → pause\n"
                "  'I don't want to hear this' → pause\n"
                "  'that's enough' → pause\n"
                "  'continue playing' → play\n"
                "  'resume' → play\n"
                "  'unpause' → play\n"
                "  'next song' → next\n"
                "  'play next' → next\n"
                "  'change this' → next\n"
                "  'something else' → next\n"
                "  'I don't like this song' → next\n"
                "  'go back' → previous\n"
                "  'previous one' → previous\n"
                "  'skip the ad' → skip_ad\n"
                "  'get rid of this ad' → skip_ad\n"
                "  'I hate this ad' → skip_ad\n"
                "  'make it louder' → volume_up\n"
                "  'I can't hear it' → volume_up\n"
                "  'turn it up' → volume_up\n"
                "  'too loud' → volume_down\n"
                "  'lower the volume' → volume_down\n"
                "  'mute it' → mute\n"
                "  'silence' → mute\n"
                "  'unmute' → unmute\n"
                "  'full screen' → fullscreen\n"
                "  'rewind a bit' → rewind\n"
                "  'go back 10 seconds' → rewind\n"
                "  'skip ahead' → forward\n"
                "  'close the browser' → close\n"
                "  'close this tab' → close\n"
                "  'shut the browser' → close\n"
                "  'what song is playing' → now_playing\n"
                "  'what's this song' → now_playing\n"
                "  'which song is this' → now_playing\n"
                "  'what am I listening to' → now_playing\n"
                "  'what's playing' → now_playing\n\n"
                f"User said: {user_input}\n"
                "Action:"
            )

            result = self._router.direct_chat(
                user_input    = prompt,
                system_prompt = "Output EXACTLY ONE action word. Nothing else.",
                model_name    = model,
            )
            raw = result.get("response", "").strip().lower().replace(".", "").replace(",", "")
            action = raw.split()[0] if raw.split() else "pause"

            # Validate against known actions
            _VALID_ACTIONS = {
                "pause", "play", "next", "previous", "skip_ad",
                "mute", "unmute", "volume_up", "volume_down",
                "fullscreen", "rewind", "forward", "close", "now_playing",
            }
            if action not in _VALID_ACTIONS:
                # Try to find a valid action in the response
                for word in raw.split():
                    if word in _VALID_ACTIONS:
                        action = word
                        break
                else:
                    # Default to pause for unknown actions
                    logger.warning(f"[IntentRouter] Unknown browser action: {raw!r}, defaulting to 'pause'")
                    action = "pause"

            return action

        except Exception as e:
            logger.warning(f"[IntentRouter] _resolve_browser_action error: {e}")
            return "pause"  # Safe default

    def _resolve_whatsapp_params(self, user_input: str) -> dict:
        """
        Second-stage LLM call: extracts WhatsApp message parameters from
        the user's natural language request.

        Extracts:
          - recipient_raw  : The person's name or relationship reference
          - message        : The actual message to send
          - relationship   : If mentioned, the relationship (friend, mother, etc.)

        Examples:
          "send hai to immachi she is my mother"
            → {recipient_raw: "immachi", message: "hai", relationship: "mother"}
          "text my friend sarang saying hello"
            → {recipient_raw: "sarang", message: "hello", relationship: "friend"}
          "send hello to my mother"
            → {recipient_raw: "my mother", message: "hello", relationship: ""}
        """
        try:
            from config.settings import MODEL_REGISTRY
            model = MODEL_REGISTRY["reasoning"]["name"]

            prompt = (
                "The user wants to send a WhatsApp message. "
                "Extract the recipient, message, and relationship (if mentioned).\n\n"
                "Output EXACTLY this JSON format (nothing else):\n"
                '{"recipient": "name_or_reference", "message": "the message text", "relationship": "relationship_or_empty"}\n\n'
                "RULES:\n"
                "- recipient = the person's NAME if given, or the relationship reference (e.g., 'my mother')\n"
                "- If the user says BOTH a name AND a relationship, use the NAME as recipient\n"
                "  Example: 'send hai to immachi she is my mother' → recipient='immachi', relationship='mother'\n"
                "- If the user only says a relationship, use it as recipient\n"
                "  Example: 'send hello to my mother' → recipient='my mother', relationship=''\n"
                "- message = the actual text content to send\n"
                "- relationship = friend/mother/father/brother/sister/etc. ONLY if explicitly stated\n"
                "- If no relationship is mentioned, set relationship to empty string\n\n"
                "EXAMPLES:\n"
                '  "send a message to sarang" → {"recipient": "sarang", "message": "", "relationship": ""}\n'
                '  "send hai to immachi she is my mother" → {"recipient": "immachi", "message": "hai", "relationship": "mother"}\n'
                '  "text my friend sarang hello" → {"recipient": "sarang", "message": "hello", "relationship": "friend"}\n'
                '  "send hello to my mother" → {"recipient": "my mother", "message": "hello", "relationship": ""}\n'
                '  "tell ravi I will be late he is my colleague" → {"recipient": "ravi", "message": "I will be late", "relationship": "colleague"}\n'
                '  "message my brother saying good morning" → {"recipient": "my brother", "message": "good morning", "relationship": ""}\n'
                '  "whatsapp sarang and say hi bro" → {"recipient": "sarang", "message": "hi bro", "relationship": ""}\n\n'
                f'User said: {user_input}\n'
                'JSON:'
            )

            result = self._router.direct_chat(
                user_input    = prompt,
                system_prompt = "Output ONLY valid JSON. Nothing else. No explanation.",
                model_name    = model,
            )
            raw = result.get("response", "").strip()
            logger.info(f"[IntentRouter] WhatsApp params raw: {raw!r}")

            # Parse JSON
            import json, re
            # Extract JSON from response (in case LLM adds surrounding text)
            m = re.search(r'\{.*\}', raw, re.DOTALL)
            if m:
                params = json.loads(m.group())
                return {
                    "recipient_raw": str(params.get("recipient", "")).strip(),
                    "message":       str(params.get("message", "")).strip(),
                    "relationship":  str(params.get("relationship", "")).strip(),
                }
            else:
                logger.warning(f"[IntentRouter] No JSON found in WhatsApp params: {raw!r}")
                return {"recipient_raw": "", "message": "", "relationship": ""}

        except Exception as e:
            logger.warning(f"[IntentRouter] _resolve_whatsapp_params error: {e}")
            return {"recipient_raw": "", "message": "", "relationship": ""}

    def _handle_single_tool(self, user_input: str, tool_hint: str) -> str:
        """
        Dispatches to ExecutorAgent directly for a single-tool task.
        No planning or critique — just execute and return.
        """
        logger.info(f"[IntentRouter] single_tool path for: {user_input[:60]!r}")
        try:
            result = self._am.executor.execute(
                subtask = user_input,
                tools   = self._am.tools,
                tool_hint = tool_hint,
            )
            response = result.get("result", "I could not complete that task.")
            if response.strip().lower() == "no_tool":
                response = _NO_TOOL_RESPONSE
            return response
        except Exception as e:
            logger.error(f"[IntentRouter] single_tool error: {e}")
            return f"I encountered an error with that task: {e}"

    def _handle_multi_step(self, user_input: str) -> str:
        """
        Dispatches to WorkflowEngine for full Plan → Act → Reflect → Retry.
        """
        logger.info(f"[IntentRouter] multi_step path for: {user_input[:60]!r}")
        try:
            response = self._am.workflow_engine.run(goal=user_input)
            if response.strip().lower() == "no_tool":
                response = _NO_TOOL_RESPONSE
            return response
        except Exception as e:
            logger.error(f"[IntentRouter] multi_step error: {e}")
            return f"I encountered an error during the agent workflow: {e}"
