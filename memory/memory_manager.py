"""
memory/memory_manager.py

PURPOSE:
  Unified facade for Jarvis's 3-layer memory system.

LAYERS:
  1. WorkingMemory   — in-process deque, last N conversation turns
  2. EpisodicMemory  — ChromaDB semantic vector store of all episodes
  3. SemanticMemory  — SQLite facts / reminders / preferences

PUBLIC API (used by main.py and agents):
  mm = MemoryManager()
  mm.remember(user_input, response)         — store to all persistent layers
  mm.recall(query) -> str                   — assemble unified context string
  mm.extract_and_store_facts(text, llm_fn)  — LLM-driven fact extraction (non-blocking)
  mm.run_consolidation(llm_fn)              — compress old episodes
  mm.start_consolidation_loop(llm_fn)       — background hourly compression
  mm.clear_working_memory()                 — called on lock command

BACKWARD COMPAT (used by agents/base_agent.py):
  mm.store(text, doc_id)  → delegates to episodic store_episode
  mm.recall(query)        → same as unified recall (backward compat)
"""

import json
import threading
import time
from datetime import datetime, timezone

from config.settings import MEMORY_CONFIG
from memory.working_memory  import WorkingMemory
from memory.episodic_memory import EpisodicMemory
from memory.semantic_memory import SemanticMemory
from utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Fact extraction prompt ────────────────────────────────────────────────────
# Sent to the reasoning model for extracting user facts from conversation.
_FACT_EXTRACTION_PROMPT = """Extract facts, preferences, relationships, and reminders from this text. Output ONLY a JSON array.

Each item must have these fields:
  {{"type": "fact"|"preference"|"reminder"|"contact", "key": "short_key", "value": "the value", "trigger_time": null, "confidence": 0.9}}

For CONTACTS / RELATIONSHIPS, use type "contact" with:
  {{"type": "contact", "key": "contact_name", "value": "relationship", "trigger_time": null, "confidence": 1.0}}
  - key = the person's name (EXACTLY as stated)
  - value = their relationship to the user (friend, mother, father, brother, sister, colleague, etc.)

EXAMPLES of what to extract:
- "I like rose color" → {{"type":"preference","key":"favorite_color","value":"rose","trigger_time":null,"confidence":0.95}}
- "My name is Faraz" → {{"type":"fact","key":"user_name","value":"Faraz","trigger_time":null,"confidence":1.0}}
- "sarang is my friend" → {{"type":"contact","key":"sarang","value":"friend","trigger_time":null,"confidence":1.0}}
- "she is my mother" (when talking about immachi) → {{"type":"contact","key":"immachi","value":"mother","trigger_time":null,"confidence":1.0}}
- "send message to ravi.. he is my brother" → {{"type":"contact","key":"ravi","value":"brother","trigger_time":null,"confidence":1.0}}
- "I prefer dark mode" → {{"type":"preference","key":"ui_preference","value":"dark mode","trigger_time":null,"confidence":0.9}}
- "Remind me to call mom at 5pm" → {{"type":"reminder","key":"call_mom","value":"call mom","trigger_time":"17:00","confidence":0.95}}
- "My birthday is March 15" → {{"type":"fact","key":"user_birthday","value":"March 15","trigger_time":null,"confidence":1.0}}

Rules:
- Extract EVERY preference, fact, relationship, or reminder. Don't miss any.
- "preference" = likes, dislikes, favorites, styles, habits
- "fact" = names, dates, places, personal info
- "contact" = when someone is identified as friend, family, colleague, etc.
- "reminder" = anything to do later; trigger_time in ISO 8601 or null
- Copy names and values EXACTLY as they appear
- If nothing extractable, output: []

Text:
{text}

JSON array:"""


# ── Memory Importance Classifier ──────────────────────────────────────────────
# Fast heuristic — NO LLM call. Runs in microseconds.
# Decides whether a conversation turn is worth storing in long-term memory
# (episodic ChromaDB + semantic SQLite), or should live only in short-term
# working memory.
#
# This prevents pollution of long-term storage with greetings, acknowledgments,
# playback commands, and trivial exchanges — exactly like the original Jarvis
# would filter what's worth remembering about its owner.

_TRIVIAL_INPUTS = frozenset({
    # ── Greetings ──
    "hi", "hello", "hey", "hey jarvis", "hi jarvis", "hello jarvis",
    "good morning", "good evening", "good night", "good afternoon",
    "morning", "evening", "night", "sup", "yo",
    # ── Acknowledgments ──
    "ok", "okay", "thanks", "thank you", "got it", "sure", "yes", "no",
    "yep", "nope", "alright", "cool", "fine", "great", "nice", "perfect",
    "understood", "roger", "copy", "right", "yeah", "yea", "nah",
    # ── Status queries ──
    "how are you", "what's up", "how's it going", "how do you do",
    "are you there", "you there", "are you awake", "you awake",
    "what's good", "how are you doing",
    # ── System / auth commands ──
    "lock", "guest mode", "full power", "full power mode",
    "activate protocol alpha", "activate protocol bravo",
    "exit", "quit", "shutdown", "shut down",
    "switch to guest", "lock mode",
    # ── Playback commands ──
    "pause", "play", "stop", "next", "previous", "skip",
    "mute", "unmute", "volume up", "volume down",
    "resume", "continue", "enough", "shut it",
    "next song", "previous song", "skip ad", "skip the ad",
    "pause it", "stop it", "play it", "resume it",
    "close the browser", "close browser",
    # ── Simple time/date queries ──
    "what time is it", "what's the time", "what day is it",
    "what's the date", "what is the time", "what is the date",
    "what day is today",
})

# Substrings in the LLM response that indicate a trivial exchange
_TRIVIAL_RESPONSE_MARKERS = (
    "good morning", "good evening", "good afternoon", "good night",
    "hello sir", "hi sir", "hey sir", "greetings",
    "how can i help", "how may i help", "at your service",
    "goodbye", "shutting down", "see you",
    "i'm doing well", "i'm fine", "all systems operational",
)

# Keywords / phrases that signal the user is sharing important personal info.
# If ANY of these appear, the turn is ALWAYS stored long-term.
_IMPORTANCE_SIGNALS = (
    # Identity & personal facts
    "my name", "i am ", "i'm ", "my birthday", "i was born",
    "my age", "years old", "i'm from", "i live in", "i moved",
    # Preferences
    "i like", "i love", "i hate", "i dislike", "i prefer",
    "favorite", "favourite", "i enjoy", "i don't like",
    # Relationships & contacts
    "my mother", "my father", "my brother", "my sister",
    "my friend", "my wife", "my husband", "my girlfriend",
    "my boyfriend", "my boss", "my colleague", "my teacher",
    "is my friend", "is my mother", "is my father", "is my brother",
    "is my sister", "she is my", "he is my", "they are my",
    # Work & education
    "i work", "my job", "my company", "i study", "my school",
    "my college", "my university", "my project",
    # Memory commands
    "remember", "don't forget", "keep in mind", "note that",
    "remind me", "save this",
    # Contact info
    "my phone", "my email", "my address", "my number",
    # Lifestyle
    "my hobby", "my routine", "i usually", "i always",
    "every morning", "every day", "every night",
    # Decisions & plans
    "i decided", "i'm planning", "i'm going to", "my plan",
    "i bought", "i'm working on", "i started", "i finished",
)

# First words that indicate a command (doing something, not sharing info)
_COMMAND_STARTS = frozenset({
    "play", "pause", "stop", "open", "close", "search", "find",
    "run", "execute", "navigate", "go", "launch", "start",
    "lock", "activate", "skip", "mute", "unmute", "toggle",
    "show", "hide", "send", "click", "type", "scroll",
    "google", "youtube",
})

# First words that indicate a question (asking, not telling)
_QUESTION_STARTS = frozenset({
    "what", "who", "where", "when", "why", "how",
    "is", "are", "can", "could", "do", "does", "did",
    "will", "would", "should", "shall", "have", "has",
    "tell", "explain", "describe",
})


def _classify_importance(user_input: str, response: str) -> tuple:
    """
    Fast heuristic classifier for memory importance.
    Runs in microseconds — no LLM call.

    Returns:
        (should_store_longterm: bool, reason: str)
    """
    clean = user_input.strip().lower()
    clean_resp = response.strip().lower() if response else ""
    words = clean.split()
    word_count = len(words)

    # ── Rule 1: Exact-match trivial inputs — NEVER store long-term ────────
    if clean in _TRIVIAL_INPUTS:
        return False, "trivial_input"

    # ── Rule 2: Contains importance signals — ALWAYS store ────────────────
    if any(signal in clean for signal in _IMPORTANCE_SIGNALS):
        return True, "importance_signal"

    # ── Rule 3: Very short (≤3 words) without signals — skip ─────────────
    if word_count <= 3:
        return False, "too_short"

    # ── Rule 4: Trivial response markers + short input — skip ─────────────
    if word_count <= 6 and any(m in clean_resp for m in _TRIVIAL_RESPONSE_MARKERS):
        return False, "trivial_exchange"

    # ── Rule 5: Pure playback/browser commands — skip ─────────────────────
    if word_count <= 8 and words and words[0] in _COMMAND_STARTS:
        # Exception: commands that also contain personal info
        # e.g. "send message to ravi he is my friend"
        if any(signal in clean for signal in _IMPORTANCE_SIGNALS):
            return True, "command_with_fact"
        return False, "command"

    # ── Rule 6: Substantial content (>10 words) — likely worth storing ────
    if word_count > 10:
        return True, "substantial_content"

    # ── Rule 7: Medium-length informational queries (5-10 words) ──────────
    if words and words[0] in _QUESTION_STARTS and word_count >= 5:
        # Specific knowledge questions are worth remembering so Jarvis
        # knows what topics the user cares about
        return True, "specific_query"

    # ── Rule 8: Medium casual (4-10 words, no signals) — skip ─────────────
    if word_count <= 7:
        return False, "casual_medium"

    # ── Default: store it (safer to over-remember than forget) ────────────
    return True, "default_store"


def _has_extractable_content(text: str) -> bool:
    """
    Quick pre-filter for fact extraction.
    Returns True only if the text POTENTIALLY contains user facts,
    preferences, or relationships worth extracting.

    Filters out questions, commands, greetings, and short inputs
    to avoid wasting LLM calls on text that will yield [].
    """
    clean = text.strip().lower()
    words = clean.split()

    # Too short — nothing to extract
    if len(words) <= 2:
        return False

    # Trivial input — no facts here
    if clean in _TRIVIAL_INPUTS:
        return False

    # Has explicit importance signals — definitely worth extracting
    if any(signal in clean for signal in _IMPORTANCE_SIGNALS):
        return True

    # Pure questions — asking for info, not providing personal facts
    if words and words[0] in _QUESTION_STARTS:
        return False

    # Commands — performing actions, not sharing facts
    if words and words[0] in _COMMAND_STARTS:
        # Exception: commands containing personal info
        if any(signal in clean for signal in _IMPORTANCE_SIGNALS):
            return True
        return False

    # Medium+ length declarative statements — might contain facts
    if len(words) >= 6:
        return True

    # Short statements without signals — probably not facts
    return False


class MemoryManager:
    """
    Unified memory facade — composes all 3 memory layers.

    Agents and main.py only import MemoryManager; they never touch the
    individual layer classes directly.
    """

    def __init__(self):
        self.working        = WorkingMemory()
        self.episodic       = EpisodicMemory()
        self.semantic       = SemanticMemory()
        self.semantic_memory = self.semantic   # alias — used by main.py clear_all()
        logger.info("[MemoryManager] 3-layer memory system initialised.")

    # ── Core pipeline hooks ───────────────────────────────────────────────────

    def remember(self, user_input: str, response: str) -> None:
        """
        Stores a completed conversation turn to all persistent layers.
        Called by main.py after every successful response.

        Args:
            user_input : The user's cleaned input.
            response   : Jarvis's full response.
        """
        t0 = time.perf_counter()
        try:
            # ── ALWAYS store in working memory (short-term) ───────────────
            # Working memory is the current conversation context — every
            # turn matters here, including greetings and small talk.
            self.working.add_turn(user_input, response)

            # ── Intelligent long-term filter ──────────────────────────────
            # Only store to episodic memory (ChromaDB) if the turn contains
            # meaningful content. Prevents pollution with "hello", "ok",
            # playback commands, and trivial exchanges.
            worth_it, reason = _classify_importance(user_input, response)

            if worth_it:
                self.episodic.store_episode(user_input, response)
                elapsed = time.perf_counter() - t0
                logger.info(
                    f"[MemoryManager] remember(): stored to ALL layers "
                    f"in {elapsed:.3f}s | reason={reason}"
                )
            else:
                elapsed = time.perf_counter() - t0
                logger.info(
                    f"[MemoryManager] remember(): working memory ONLY "
                    f"in {elapsed:.3f}s | skipped long-term: {reason}"
                )
        except Exception as e:
            logger.error(f"[MemoryManager] remember() error: {e}")

    def recall(self, query: str) -> str:
        """
        Assembles a unified context string from all 3 memory layers.
        Called by main.py before building the LLM prompt.

        Returns a clearly-sectioned string with 3 sections:
          [Recent Conversation] — last N turns from working memory
          [Past Episodes]       — semantically relevant previous conversations
          [Known Facts]         — stored facts + preferences from semantic DB

        Returns "" if all layers are empty.
        """
        t0 = time.perf_counter()
        sections = []

        try:
            # ── Layer 1: Working memory ───────────────────────────────────────
            wm_ctx = self.working.get_context_window()
            if wm_ctx:
                sections.append(f"[Recent Conversation]\n{wm_ctx}")

            # ── Layer 2: Episodic memory ──────────────────────────────────────
            n = MEMORY_CONFIG.get("episodic_recall_count", 3)
            episodes = self.episodic.recall_episodes(query, n=n)
            if episodes:
                ep_lines = "\n".join(
                    f"  [{ep.get('timestamp', '')[:19]}] {ep['text']}"
                    for ep in episodes
                )
                sections.append(f"[Past Episodes]\n{ep_lines}")

            # ── Layer 3: Semantic memory ──────────────────────────────────────
            facts = self.semantic.get_all_facts()
            prefs = self.semantic.get_all_preferences()
            contacts = self.semantic.get_all_contacts()
            known = "\n".join(filter(None, [facts, prefs]))
            if known:
                sections.append(f"[Known Facts & Preferences]\n{known}")
            if contacts:
                sections.append(f"[Known Contacts & Relationships]\n{contacts}")

            result  = "\n\n".join(sections)

            # ── Safety cap: never inject more than 2000 chars into the prompt ──
            _MAX_RECALL_CHARS = 2000
            if len(result) > _MAX_RECALL_CHARS:
                result = result[:_MAX_RECALL_CHARS]

            # ── Sanitize recalled memory: strip non-English instruction patterns ──
            # Prevents stored junk or bad LLM outputs from overriding language/tone.
            import re
            result = re.sub(
                r'(?i)(translate|French|German|formal tone|elderly|salutation).*',
                '',
                result,
            ).strip()

            elapsed = time.perf_counter() - t0
            logger.info(
                f"[MemoryManager] recall(): assembled {len(sections)} section(s) "
                f"in {elapsed:.3f}s | chars={len(result)}"
            )
            return result

        except Exception as e:
            logger.error(f"[MemoryManager] recall() error: {e}")
            return ""

    def extract_and_store_facts(self, text: str, llm_fn=None) -> None:
        """
        Sends text to the primary reasoning model (via OllamaClient.chat() directly)
        to extract facts/preferences/reminders as a JSON array, then stores each
        item to SemanticMemory.

        Designed to be called in a background daemon thread — never blocks
        the main loop. All errors are logged and swallowed.

        Args:
            text   : User input or Jarvis response to analyse.
            llm_fn : Unused — kept for backward-compatible call signatures.
        """
        # ── Fast filter: skip trivial inputs that won't contain facts ─────
        if not _has_extractable_content(text):
            logger.debug(
                f"[MemoryManager] Skipping fact extraction — no extractable "
                f"content: {text[:50]!r}"
            )
            return

        _FACT_SYSTEM_PROMPT = (
            "Extract facts from the text. Return JSON array only.\n"
            "Copy names EXACTLY as they appear. Never guess spelling.\n"
            "If no facts exist return []."
        )

        def _run():
            try:
                from config.settings import MODEL_REGISTRY
                _MODEL = MODEL_REGISTRY["reasoning"]["name"]
                from llm.ollama_client import OllamaClient
                client = OllamaClient()
                prompt = _FACT_EXTRACTION_PROMPT.format(text=text[:1000])
                raw = client.chat(
                    system_prompt = _FACT_SYSTEM_PROMPT,
                    user_input    = prompt,
                    model_name    = _MODEL,
                )
                self._parse_and_store_facts(raw)
            except Exception as e:
                logger.error(f"[MemoryManager] extract_and_store_facts background error: {e}")

        threading.Thread(target=_run, daemon=True, name="FactExtractor").start()

    def _parse_and_store_facts(self, raw: str) -> None:
        """
        Parses LLM JSON output and stores each extracted item.
        Handles malformed JSON gracefully — logs and skips, never raises.
        """
        if not raw or not raw.strip():
            return
        try:
            import re
            # Extract the first [...] block in case the LLM added surrounding text
            m = re.search(r'\[.*\]', raw, re.DOTALL)
            if not m:
                logger.debug(
                    f"[MemoryManager] _parse_and_store_facts: no JSON array found "
                    f"in raw={raw[:80]!r}"
                )
                return

            items = json.loads(m.group())
            if not isinstance(items, list):
                return

            stored = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                item_type   = str(item.get("type", "")).lower()
                key         = str(item.get("key", "")).strip()
                value       = str(item.get("value", "")).strip()
                confidence  = float(item.get("confidence", 1.0))
                trigger     = item.get("trigger_time")

                if not key or not value:
                    continue

                if item_type == "fact":
                    self.semantic.store_fact(key, value, confidence)
                    stored += 1
                elif item_type == "preference":
                    self.semantic.store_preference(key, value)
                    stored += 1
                elif item_type == "contact":
                    # key = person's name, value = relationship
                    self.semantic.store_contact(
                        name=key, relationship=value
                    )
                    stored += 1
                    logger.info(
                        f"[MemoryManager] Relationship stored: "
                        f"{key!r} is user's {value!r}"
                    )
                elif item_type == "reminder" and trigger:
                    self.semantic.store_reminder(value, str(trigger))
                    stored += 1

            if stored:
                logger.info(
                    f"[MemoryManager] _parse_and_store_facts: stored {stored} item(s)."
                )
        except json.JSONDecodeError as e:
            logger.warning(
                f"[MemoryManager] _parse_and_store_facts: JSON parse error: {e} "
                f"| raw={raw[:120]!r}"
            )
        except Exception as e:
            logger.error(f"[MemoryManager] _parse_and_store_facts unexpected error: {e}")

    # ── Consolidation ─────────────────────────────────────────────────────────

    def run_consolidation(self, llm_fn) -> None:
        """
        Triggers episodic memory consolidation using llama3.1:8b.
        The summarizer calls LLMRouter with a condensation prompt.

        Args:
            llm_fn : LLMRouter.route(user_input, system_prompt) callable.
        """
        age_days = MEMORY_CONFIG.get("consolidation_age_days", 7)
        logger.info(
            f"[MemoryManager] run_consolidation: compressing episodes "
            f"older than {age_days} day(s)."
        )

        def summarizer(text: str) -> str:
            try:
                result = llm_fn(
                    user_input    = (
                        f"Summarize the following conversation episodes into a "
                        f"concise memory summary. Preserve key facts, decisions, "
                        f"and user preferences. Be brief but complete.\n\n{text[:3000]}"
                    ),
                    system_prompt = (
                        "You are a memory consolidation engine. Output a concise "
                        "paragraph summarizing the provided conversation history."
                    ),
                )
                return result.get("response", "") if isinstance(result, dict) else str(result)
            except Exception as e:
                logger.error(f"[MemoryManager] summarizer error: {e}")
                return ""

        try:
            t0 = time.perf_counter()
            self.episodic.consolidate(age_days=age_days, summarizer_fn=summarizer)
            elapsed = time.perf_counter() - t0
            logger.info(
                f"[MemoryManager] run_consolidation: complete in {elapsed:.2f}s."
            )
        except Exception as e:
            logger.error(f"[MemoryManager] run_consolidation error: {e}")

    def start_consolidation_loop(self, llm_fn) -> None:
        """
        Launches a daemon thread that calls run_consolidation() every
        MEMORY_CONFIG["consolidation_interval_hours"] hours.

        Called once at startup. Never blocks main.py.

        Args:
            llm_fn : LLMRouter.route callable.
        """
        interval_hours = MEMORY_CONFIG.get("consolidation_interval_hours", 6)
        interval_secs  = interval_hours * 3600

        def _loop():
            logger.info(
                f"[MemoryManager] Consolidation loop started — "
                f"interval={interval_hours}h."
            )
            while True:
                time.sleep(interval_secs)
                logger.info("[MemoryManager] Consolidation loop: running scheduled consolidation.")
                self.run_consolidation(llm_fn)

        threading.Thread(
            target = _loop,
            daemon = True,
            name   = "ConsolidationLoop",
        ).start()

    # ── Session management ────────────────────────────────────────────────────

    def clear_working_memory(self) -> None:
        """
        Clears working memory. Called on lock command so conversation
        context doesn't bleed across mode switches.
        """
        self.working.clear()
        logger.info("[MemoryManager] Working memory cleared (lock command).")

    # ── Backward compat (used by agents/base_agent.py) ────────────────────────

    def store(self, text: str, doc_id: str = None) -> None:
        """
        Backward-compatible store() — wraps episodic store_episode().
        Agents that call memory_manager.store() continue to work unchanged.
        """
        self.episodic.store_episode(text, "")   # response="" for agent-side stores

    def get_pending_reminders(self) -> list[dict]:
        """Convenience proxy — delegates to SemanticMemory."""
        return self.semantic.get_pending_reminders()

    def mark_reminder_done(self, reminder_id: int) -> None:
        """Convenience proxy — delegates to SemanticMemory."""
        self.semantic.mark_reminder_done(reminder_id)

    # ── Contact / Relationship Memory ───────────────────────────────────────

    def store_contact(self, name: str, relationship: str = "",
                      phone: str = "", notes: str = "") -> None:
        """Convenience proxy — stores a contact to semantic memory."""
        self.semantic.store_contact(name, relationship, phone, notes)

    def resolve_contact(self, reference: str, llm_router=None) -> str:
        """
        Resolves a contact reference to an actual name.

        Handles:
          - Direct name: "sarang" → "sarang"
          - Relationship: "my mother" → looks up contacts table → "immachi"
          - LLM fallback: if DB lookup fails, asks the LLM to resolve

        Args:
            reference  : The raw recipient reference (e.g., "my mother", "sarang")
            llm_router : Optional LLMRouter for semantic resolution

        Returns:
            The resolved contact name, or the original reference if unresolved.
        """
        ref = reference.strip().lower()

        # ── Step 1: Direct name lookup ──────────────────────────────────────
        contact = self.semantic.get_contact_by_name(ref)
        if contact:
            logger.info(f"[MemoryManager] resolve_contact: direct match '{ref}'")
            return contact["name"]

        # ── Step 2: Relationship lookup ─────────────────────────────────────
        # Extract the relationship word: "my mother" → "mother"
        import re
        rel_match = re.sub(r'^(my|our|the)\s+', '', ref).strip()
        if rel_match:
            contact = self.semantic.get_contact_by_relationship(rel_match)
            if contact:
                logger.info(
                    f"[MemoryManager] resolve_contact: relationship '{rel_match}' "
                    f"→ '{contact['name']}'"
                )
                return contact["name"]

        # ── Step 3: LLM-powered resolution ─────────────────────────────────
        if llm_router:
            try:
                contacts_str = self.semantic.get_all_contacts()
                if contacts_str:
                    from config.settings import MODEL_REGISTRY
                    model = MODEL_REGISTRY["reasoning"]["name"]
                    result = llm_router.direct_chat(
                        user_input=(
                            f"The user referred to '{reference}'. "
                            f"Here are the known contacts:\n{contacts_str}\n\n"
                            f"Which contact name matches '{reference}'? "
                            f"Output ONLY the contact name. Nothing else."
                        ),
                        system_prompt="Output ONLY a name. No explanation.",
                        model_name=model,
                    )
                    resolved = result.get("response", "").strip().lower()
                    if resolved and resolved != "none" and len(resolved) < 50:
                        logger.info(
                            f"[MemoryManager] resolve_contact: LLM resolved "
                            f"'{reference}' → '{resolved}'"
                        )
                        return resolved
            except Exception as e:
                logger.warning(f"[MemoryManager] resolve_contact LLM error: {e}")

        # ── Step 4: Return original reference as-is ──────────────────────
        logger.info(f"[MemoryManager] resolve_contact: unresolved '{reference}'")
        return reference
