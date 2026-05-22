"""
core/text_input.py

PURPOSE:
  Keyboard input thread — always running parallel to voice listener.
  Reads typed messages → auth check → drops into shared input queue.

  Uses the EXACT same result dict format as listener.py so main.py
  handles both sources identically without any special casing.

CONTROLS:
  Type anything + Enter  → processed and queued
  'exit' or ESC          → signals shutdown via queue

USED BY:
  main.py — started alongside VoiceListener
"""

import sys
import queue
import threading
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Sentinel object to signal shutdown ───────────────────────────────────────
SHUTDOWN_SIGNAL = {"source": "system", "action": "shutdown"}


# ── TextInput Class ───────────────────────────────────────────────────────────

class TextInput:
    """
    Runs as a background thread.
    Blocks on input() waiting for user to type.
    Every typed message goes through auth then into input_queue.

    Result dict format (identical to VoiceListener output):
    {
        "source"      : "text",
        "raw_text"    : str,       # original typed text
        "clean_text"  : str,       # secret phrase stripped
        "identity"    : str,       # always "text_input"
        "confidence"  : float,     # always 1.0 (typed = certain)
        "mode"        : Mode,      # current auth mode
        "action"      : str        # "upgraded" | "none" | "blocked" | "shutdown"
    }
    """

    def __init__(self, input_queue: queue.Queue, auth_manager):
        self.input_queue = input_queue
        self.auth        = auth_manager
        self._stop_flag  = threading.Event()
        self._thread     = None

    def start(self):
        """Starts the text input loop in a daemon thread."""
        self._thread = threading.Thread(
            target=self._input_loop,
            name="TextInput",
            daemon=True
        )
        self._thread.start()
        logger.info("TextInput thread started.")

    def stop(self):
        """Signals the input loop to exit."""
        self._stop_flag.set()
        logger.info("TextInput thread stopped.")

    def _input_loop(self):
        """
        Blocking input loop.
        Runs forever until 'exit' is typed or stop() is called.
        """
        while not self._stop_flag.is_set():
            try:
                raw = input()  # Blocks here — waiting for Enter
            except EOFError:
                # Happens when stdin is closed (e.g. piped input ends)
                break
            except KeyboardInterrupt:
                break

            raw = raw.strip()

            # Empty input — ignore
            if not raw:
                continue

            # Exit commands
            if raw.lower() in ("exit", "quit", "q"):
                logger.info("Exit command received via text input.")
                self.input_queue.put(SHUTDOWN_SIGNAL)
                break

            # Pass through auth manager
            auth_result = self.auth.process_text_input(raw)

            # Build result dict
            result = {
                "source"    : "text",
                "raw_text"  : raw,
                "clean_text": auth_result["clean_text"],
                "identity"  : "text_input",
                "confidence": 1.0,
                "mode"      : auth_result["mode"],
                "action"    : auth_result["action"]
            }

            # Inform user of mode changes
            if auth_result["action"] == "upgraded":
                print("  ✅ Full power mode activated.")
            elif auth_result["action"] == "blocked":
                print("  🔒 Auth locked — too many failed attempts.")
                continue
            elif auth_result["action"] == "locked":
                print("  🚨 Too many failed attempts. Input locked temporarily.")
                continue

            logger.info(
                f"Text input queued | mode={auth_result['mode'].value} "
                f"| action={auth_result['action']}"
            )

            self.input_queue.put(result)


# ── Standalone Test Block ─────────────────────────────────────────────────────

if __name__ == "__main__":
    from core.auth_manager import AuthManager, Mode

    print("\n" + "="*55)
    print("  🤖 JARVIS — TextInput Test")
    print("="*55)
    print("\n  Type anything and press Enter.")
    print("  Try: 'activate protocol alpha'")
    print("  Type 'exit' to quit.\n")

    test_queue = queue.Queue()
    auth       = AuthManager()
    text_input = TextInput(test_queue, auth)
    text_input.start()

    try:
        while True:
            try:
                result = test_queue.get(timeout=0.5)

                # Handle shutdown
                if result.get("action") == "shutdown":
                    print("\n  Shutdown signal received. Exiting.")
                    break

                print("\n  ── Result from queue ──────────────────")
                print(f"  Source     : {result['source']}")
                print(f"  Raw text   : {result['raw_text']}")
                print(f"  Clean text : {result['clean_text']}")
                print(f"  Mode       : {result['mode'].value}")
                print(f"  Action     : {result['action']}")
                print("  ───────────────────────────────────────\n")

            except queue.Empty:
                continue

    except KeyboardInterrupt:
        print("\n  Stopping...")
        text_input.stop()
        print("  ✅ Done.\n")