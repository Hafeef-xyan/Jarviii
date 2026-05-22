"""
memory/working_memory.py

PURPOSE:
  In-process short-term memory — a bounded deque of recent conversation turns.
  Lives entirely in RAM; cleared on lock command and on process restart.
  No I/O, no dependencies beyond stdlib — always available and always fast.

PUBLIC API:
  wm = WorkingMemory()
  wm.add_turn(user_input, response)
  context = wm.get_context_window()   → str, ready for prompt injection
  wm.clear()
  wm.is_empty()                        → bool
"""

import threading
from collections import deque
from datetime import datetime

from config.settings import MEMORY_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)


class WorkingMemory:
    """
    Bounded in-process conversation buffer.

    Backed by a collections.deque with maxlen = MEMORY_CONFIG["working_memory_turns"].
    Thread-safe — all mutations go through a lock so the main loop and
    background fact-extraction threads can't race.

    Each turn is stored as:
        {
          "role_user":   str,
          "role_jarvis": str,
          "timestamp":   ISO-8601 string,
        }
    """

    def __init__(self):
        maxlen = MEMORY_CONFIG.get("working_memory_turns", 10)
        self._deque = deque(maxlen=maxlen)
        self._lock  = threading.Lock()
        logger.info(f"[WorkingMemory] Initialised — maxlen={maxlen}")

    # ── Public API ────────────────────────────────────────────────────────────

    def add_turn(self, user_input: str, response: str) -> None:
        """
        Appends a conversation turn to the working memory buffer.

        Args:
            user_input : The user's cleaned input text.
            response   : Jarvis's full response text.
        """
        turn = {
            "role_user":   user_input.strip(),
            "role_jarvis": response.strip(),
            "timestamp":   datetime.utcnow().isoformat() + "Z",
        }
        with self._lock:
            self._deque.append(turn)
        logger.debug(
            f"[WorkingMemory] add_turn: buffer={len(self._deque)}/{self._deque.maxlen}"
        )

    def get_context_window(self) -> str:
        """
        Formats all stored turns into a readable multi-line block for
        prompt injection.  Turns are ordered oldest → newest (most recent last).

        Returns:
            Formatted string like:
              User: ...
              Jarvis: ...
              User: ...
              Jarvis: ...
            or "" if buffer is empty.
        """
        with self._lock:
            turns = list(self._deque)

        if not turns:
            return ""

        lines = []
        for turn in turns:
            lines.append(f"User: {turn['role_user']}")
            lines.append(f"Jarvis: {turn['role_jarvis']}")

        return "\n".join(lines)

    def get_history_list(self) -> list:
        """
        Returns history as a list of dicts for the LLM history parameter.
        Format: [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]
        """
        with self._lock:
            turns = list(self._deque)
        
        history = []
        for turn in turns:
            history.append({"role": "user", "content": turn['role_user']})
            history.append({"role": "assistant", "content": turn['role_jarvis']})
        return history

    def clear(self) -> None:
        """Empties the deque — called on lock command."""
        with self._lock:
            self._deque.clear()
        logger.info("[WorkingMemory] Cleared.")

    def is_empty(self) -> bool:
        """Returns True if no turns are stored."""
        with self._lock:
            return len(self._deque) == 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._deque)
