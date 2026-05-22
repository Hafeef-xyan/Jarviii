"""
core/auth_manager.py

PURPOSE:
  Central authority for Jarvis access control.
  Every input — voice or text — passes through this before reaching
  the LLM or any tool.

MODES:
  FULL_POWER  → owner voice verified via pyannote cosine similarity
                All tools, memory, system control unlocked.
  GUEST       → unknown speaker or no profile
                Basic conversation only. No tools. No memory.
                No indication given to user that they're restricted.

KEY ADDITIONS over old version:
  - verify_and_set_mode(audio)  — calls SpeakerVerifier.identify(), sets mode
  - session timeout daemon thread — auto-locks after SESSION_TIMEOUT_MINUTES
  - event_bus emissions on every mode change / session expiry
  - enroll_owner() convenience method for first-run setup
  - get_current_speaker() → str | None

BACKWARD COMPAT:
  mode, is_full_power, is_guest, can_use_tools, can_use_memory,
  get_system_prompt_addition, process_voice_input, process_text_input,
  force_guest_mode — all signatures preserved identically.
"""

import threading
import time
from enum import Enum
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from config.settings import SECURITY_CONFIG
from utils.logger import setup_logger
from utils.event_bus import event_bus

logger = setup_logger(__name__)


# ── Mode Definition ───────────────────────────────────────────────────────────

class Mode(Enum):
    FULL_POWER = "full_power"
    GUEST      = "guest"


# ── Constants ─────────────────────────────────────────────────────────────────

SECRET_PHRASE         = "activate protocol alpha"
MAX_SECRET_ATTEMPTS   = 5
LOCKOUT_DURATION_MINS = 10


# ── AuthManager ───────────────────────────────────────────────────────────────

class AuthManager:
    """
    Singleton-style auth controller.
    Instantiate once in main.py and pass around.

    New voice verification usage:
        auth = AuthManager()
        auth.verify_and_set_mode(audio_np)   # called by listener.py

    Legacy usage still works:
        result = auth.process_voice_input(identity, score, transcript)
        result = auth.process_text_input(text)
    """

    def __init__(self):
        self._mode                  = Mode.GUEST
        self._lock                  = threading.Lock()
        self._last_voice_activity   = datetime.now()
        self._last_active           = datetime.now()
        self._failed_attempts       = 0
        self._locked_until          = None
        self._owner_voice_confirmed = False
        self._reenroll_authorized   = False
        self._current_speaker       : Optional[str] = None

        # Compose security layer (lazy — imported here, not at module top)
        from core.speaker_id   import SpeakerVerifier
        from core.voice_profile import VoiceProfileManager

        self._verifier        = SpeakerVerifier()
        self._profile_manager = VoiceProfileManager()

        # Session timeout daemon
        self._timeout_mins = SECURITY_CONFIG.get("session_timeout_minutes", 10)
        threading.Thread(
            target = self._session_timeout_loop,
            daemon = True,
            name   = "SessionTimeoutWatcher",
        ).start()

        logger.info(
            "AuthManager initialised — GUEST mode. "
            f"Session timeout={self._timeout_mins}min. "
            "pyannote verification active."
        )

    # ── Public Query Properties ───────────────────────────────────────────────

    @property
    def mode(self) -> Mode:
        """Current mode. Thread-safe read."""
        with self._lock:
            return self._mode

    @property
    def is_full_power(self) -> bool:
        return self.mode == Mode.FULL_POWER

    @property
    def is_guest(self) -> bool:
        return self.mode == Mode.GUEST

    def can_use_tools(self) -> bool:
        return self.is_full_power

    def can_use_memory(self) -> bool:
        return self.is_full_power

    def can_access_personal_data(self) -> bool:
        return self.is_full_power

    def can_reenroll_voice(self) -> bool:
        return self._reenroll_authorized

    def get_current_speaker(self) -> Optional[str]:
        """Returns the verified speaker name, or None in Guest mode."""
        with self._lock:
            return self._current_speaker if self._mode == Mode.FULL_POWER else None

    def get_system_prompt_addition(self) -> str:
        """Mode-aware instruction injected into every LLM prompt."""
        if self.is_full_power:
            speaker = self.get_current_speaker() or "owner"
            return (
                f"You are in FULL POWER mode. Speaker verified: {speaker}. "
                "All tools, memory, and system controls are available. "
                "Respond with full capability."
            )
        return (
            "You are in GUEST mode. "
            "Respond helpfully to general questions and conversation only. "
            "Do NOT access files, memory, browser, calendar, or system controls. "
            "Do NOT reveal that you are in a restricted mode or mention security. "
            "Simply respond as a helpful assistant with no special capabilities."
        )

    @property
    def profile_manager(self):
        """Exposes the VoiceProfileManager for first-run enrollment in main.py."""
        return self._profile_manager

    # ── pyannote-based verification ───────────────────────────────────────────

    def verify_and_set_mode(self, audio: np.ndarray) -> str:
        """
        Runs pyannote speaker identification on the given audio and
        sets mode accordingly.

        Called by listener.py in a background thread after every recording.
        Updates _last_voice_activity timestamp every time.

        Args:
            audio : Raw float32 numpy array at 16kHz.

        Returns:
            Speaker name string if verified, "unknown" otherwise.
        """
        with self._lock:
            self._last_voice_activity = datetime.now()
            self._last_active         = datetime.now()

        result = self._verifier.identify(audio, self._profile_manager)

        with self._lock:
            prev_mode = self._mode

            if result["verified"]:
                speaker = result["speaker"]
                self._current_speaker       = speaker
                self._owner_voice_confirmed = True
                if prev_mode != Mode.FULL_POWER:
                    logger.info(
                        f"[AuthManager] 🔓 FULL POWER activated — "
                        f"speaker='{speaker}' "
                        f"similarity={result['similarity']:.4f}"
                    )
                    # We will let process_voice_input handle the "upgraded" action 
                    # so we don't need to do anything else here, but we shouldn't
                    # change the mode here if we want process_voice_input to detect it.
                    # Wait, if we change mode here, process_voice_input's prev_mode will be FULL_POWER.
                    # Let's NOT set self._mode here, and let process_voice_input do it.
                    # Actually, better yet, we just set a flag.
                    self._just_upgraded = True
                
                self._mode                  = Mode.FULL_POWER
                self._update_reenroll_auth()

                if prev_mode != Mode.FULL_POWER:
                    event_bus.emit("auth.mode_changed", {
                        "mode"      : "full_power",
                        "speaker"   : speaker,
                        "similarity": result["similarity"],
                    })
                return speaker

            else:
                # Unverified — stay in or revert to GUEST
                if self._mode != Mode.GUEST:
                    self._mode            = Mode.GUEST
                    self._current_speaker = None
                    logger.info(
                        f"[AuthManager] 🔒 Reverted to GUEST — "
                        f"unverified speaker similarity={result['similarity']:.4f}"
                    )
                    event_bus.emit("auth.mode_changed", {
                        "mode"      : "guest",
                        "speaker"   : None,
                        "similarity": result["similarity"],
                    })
                return "unknown"

    def enroll_owner(self, audio_samples: list[np.ndarray]) -> bool:
        """
        Convenience method: enrolls the owner profile.
        Uses SECURITY_CONFIG["owner_profile_name"] as the profile key.

        Args:
            audio_samples : List of float32 audio arrays (16kHz), one per sample.

        Returns:
            True on success.
        """
        owner_name = SECURITY_CONFIG.get("owner_profile_name", "owner")
        ok = self._profile_manager.enroll(
            name          = owner_name,
            audio_samples = audio_samples,
            embedding_fn  = self._verifier._extract_embedding,
        )
        if ok:
            logger.info(f"[AuthManager] Owner enrollment successful ({owner_name}).")
            event_bus.emit("auth.enrolled", {"name": owner_name})
        else:
            logger.error("[AuthManager] Owner enrollment failed.")
        return ok

    def lock(self) -> None:
        """Explicitly locks to GUEST mode. Alias for force_guest_mode('lock')."""
        self.force_guest_mode("lock")

    # ── Legacy API (fully backward compatible) ────────────────────────────────

    def process_voice_input(
        self,
        identity  : str,
        confidence: float,
        transcript: str,
    ) -> dict:
        """
        Legacy interface — used by listener.py for queue-format compatibility.
        Now honours the pyannote mode set by verify_and_set_mode().
        """
        with self._lock:
            self._refresh_activity()
            result = {
                "clean_text"  : transcript,
                "mode"        : self._mode,
                "secret_seen" : False,
                "action"      : "none",
            }
            
            if getattr(self, "_just_upgraded", False):
                result["action"] = "upgraded"
                self._just_upgraded = False

            if self._is_locked_out():
                result["action"] = "blocked"
                return result

            # Secret phrase fallback (text-based bypass)
            secret_in_voice = self._contains_secret(transcript)
            if secret_in_voice:
                result["clean_text"]  = self._strip_secret(transcript)
                result["secret_seen"] = True

            # Mode upgrade: either pyannote already set FULL_POWER
            # or legacy "owner" identity string was passed
            prev_mode = self._mode
            if identity != "unknown" or secret_in_voice:
                self._mode = Mode.FULL_POWER
                
            if self._mode == Mode.FULL_POWER and prev_mode != Mode.FULL_POWER:
                result["action"] = "upgraded"

            self._update_reenroll_auth()
            result["mode"] = self._mode
            return result

    def process_text_input(self, text: str) -> dict:
        """Text input processing — unchanged from original."""
        with self._lock:
            self._refresh_activity()
            result = {
                "clean_text"  : text,
                "mode"        : self._mode,
                "secret_seen" : False,
                "action"      : "none",
            }

            if self._is_locked_out():
                result["action"] = "blocked"
                return result

            if self._contains_secret(text):
                result["clean_text"]  = self._strip_secret(text)
                result["secret_seen"] = True
                self._failed_attempts = 0
                if self._mode != Mode.FULL_POWER:
                    self._mode = Mode.FULL_POWER
                    result["action"] = "upgraded"
                    logger.info("✅ FULL POWER activated via secret phrase (text).")
                    event_bus.emit("auth.mode_changed", {
                        "mode": "full_power", "speaker": "text_auth",
                    })
            else:
                if self._looks_like_secret_attempt(text):
                    self._failed_attempts += 1
                    logger.warning(f"Failed secret attempt #{self._failed_attempts}")
                    if self._failed_attempts >= MAX_SECRET_ATTEMPTS:
                        self._trigger_lockout()
                        result["action"] = "locked"

            self._update_reenroll_auth()
            result["mode"] = self._mode
            return result

    def force_guest_mode(self, reason: str = "manual") -> None:
        """Explicitly drops to GUEST mode. Called on ESC, lock command, timeout."""
        with self._lock:
            prev = self._mode
            self._mode                  = Mode.GUEST
            self._current_speaker       = None
            self._owner_voice_confirmed = False
            self._reenroll_authorized   = False
        if prev != Mode.GUEST:
            logger.info(f"🔒 Dropped to GUEST mode. Reason: {reason}")
            event_bus.emit("auth.mode_changed", {
                "mode": "guest", "speaker": None, "reason": reason,
            })

    # ── Session timeout daemon ────────────────────────────────────────────────

    def _session_timeout_loop(self) -> None:
        """
        Daemon thread: checks _last_voice_activity every 60 seconds.
        Locks to GUEST and emits auth.session_expired if timeout exceeded.
        """
        timeout = timedelta(minutes=self._timeout_mins)
        logger.info(
            f"[AuthManager] Session timeout watcher started "
            f"(timeout={self._timeout_mins}min, check interval=60s)."
        )
        while True:
            time.sleep(60)
            with self._lock:
                if self._mode == Mode.FULL_POWER:
                    elapsed = datetime.now() - self._last_voice_activity
                    if elapsed > timeout:
                        self._mode            = Mode.GUEST
                        self._current_speaker = None
                        self._owner_voice_confirmed = False
                        self._reenroll_authorized   = False
                        logger.info(
                            f"[AuthManager] 🔒 Session expired after "
                            f"{self._timeout_mins} min inactivity — GUEST mode."
                        )
                        event_bus.emit("auth.session_expired", {
                            "elapsed_minutes": elapsed.seconds // 60,
                        })

    # ── Private helpers ───────────────────────────────────────────────────────

    def _contains_secret(self, text: str) -> bool:
        return SECRET_PHRASE in text.strip().lower()

    def _strip_secret(self, text: str) -> str:
        cleaned = text.lower().replace(SECRET_PHRASE, "").strip()
        return cleaned if cleaned else ""

    def _looks_like_secret_attempt(self, text: str) -> bool:
        lowered = text.lower()
        return "activate" in lowered or "protocol" in lowered

    def _refresh_activity(self) -> None:
        self._last_active = datetime.now()

    def _is_locked_out(self) -> bool:
        if self._locked_until and datetime.now() < self._locked_until:
            remaining = (self._locked_until - datetime.now()).seconds // 60
            logger.warning(f"Auth locked. {remaining}min remaining.")
            return True
        if self._locked_until and datetime.now() >= self._locked_until:
            self._locked_until    = None
            self._failed_attempts = 0
            logger.info("Auth lockout expired.")
        return False

    def _trigger_lockout(self) -> None:
        self._locked_until = datetime.now() + timedelta(minutes=LOCKOUT_DURATION_MINS)
        self._mode         = Mode.GUEST
        logger.warning(f"🚨 Auth lockout triggered for {LOCKOUT_DURATION_MINS}min.")

    def _update_reenroll_auth(self) -> None:
        if self._owner_voice_confirmed and self._mode == Mode.FULL_POWER:
            self._reenroll_authorized = True