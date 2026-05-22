"""
core/speaker_id.py

PURPOSE:
  pyannote.audio-based speaker embedding verification.
  Replaces the legacy resemblyzer-based system with a purpose-built
  biometric model — faster, more accurate, GPU-accelerated.

  MODEL LOADING:
    pyannote/embedding is loaded in a background daemon thread on init
    so Jarvis startup is never blocked. All verify/identify calls wait
    for the model with a short timeout before failing gracefully.

  HF TOKEN REQUIREMENT:
    pyannote.audio requires a HuggingFace token for first download.
    Reads from:  HF_TOKEN env var  OR  security/.hf_token file
    Logs a clear error if neither is found.

  PRIVACY:
    All inference runs locally. No audio or embeddings are ever sent
    to any external service. Confirmed on startup.

PUBLIC API:
  sv = SpeakerVerifier()
  result = sv.verify(audio, claimed_name, profile_manager)
    → {"verified": bool, "similarity": float, "speaker": str, "threshold": float}

  result = sv.identify(audio, profile_manager)
    → {"verified": bool, "speaker": str | None, "similarity": float, "threshold": float}

NEVER RAISES — all errors logged and return safe unverified dicts.
"""

import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import SECURITY_CONFIG, BASE_DIR
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ── HF Token resolution ───────────────────────────────────────────────────────

def _resolve_hf_token() -> Optional[str]:
    """
    Resolves HuggingFace token from:
      1. HF_TOKEN environment variable
      2. security/.hf_token file

    Returns token string or None if not found.
    """
    # Try env var first
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        logger.info("[SpeakerVerifier] HF token found in environment variable.")
        return token

    # Try file
    token_file = Path(BASE_DIR) / "security" / ".hf_token"
    if token_file.exists():
        try:
            token = token_file.read_text().strip()
            if token:
                logger.info("[SpeakerVerifier] HF token loaded from security/.hf_token.")
                return token
        except Exception as e:
            logger.error(f"[SpeakerVerifier] Could not read .hf_token file: {e}")

    logger.error(
        "[SpeakerVerifier] ⚠️  No HuggingFace token found! "
        "pyannote/embedding requires a token for first download.\n"
        "  Option 1: export HF_TOKEN=hf_xxxx\n"
        "  Option 2: echo 'hf_xxxx' > security/.hf_token\n"
        "  Get your token at: https://huggingface.co/settings/tokens"
    )
    return None


# ── Model store (lazy background loading) ─────────────────────────────────────

class _ModelStore:
    """Holds the pyannote inference pipeline, loaded in a background thread."""
    inference = None
    ready     = threading.Event()
    device    = "cpu"


def _load_pyannote() -> None:
    """
    Background thread: loads pyannote/embedding and wraps in Inference.
    Sets _ModelStore.ready on completion (even on failure) so callers
    don't block forever.
    """
    logger.info("[SpeakerVerifier] Loading pyannote/embedding in background...")
    logger.info(
        "[SpeakerVerifier] 🔒 PRIVACY: All speaker verification runs locally. "
        "No audio or embeddings are sent to any external server."
    )

    token = _resolve_hf_token()
    if token is None:
        logger.error(
            "[SpeakerVerifier] Cannot load model without HF token. "
            "Speaker verification will be disabled."
        )
        _ModelStore.ready.set()
        return

    try:
        import torch

        preferred = SECURITY_CONFIG.get("yolo_device", "cuda")   # reuse cuda flag
        # Use dedicated check
        if torch.cuda.is_available():
            _ModelStore.device = "cuda"
            logger.info("[SpeakerVerifier] CUDA available — loading model on GPU.")
        else:
            _ModelStore.device = "cpu"
            logger.info("[SpeakerVerifier] CUDA not available — using CPU.")

    except ImportError:
        _ModelStore.device = "cpu"

    try:
        from pyannote.audio import Model, Inference

        model = Model.from_pretrained(
            "pyannote/embedding",
            use_auth_token = token,
        )
        model = model.to(_ModelStore.device)

        inference = Inference(model, window="whole")
        _ModelStore.inference = inference
        logger.info(
            f"[SpeakerVerifier] pyannote/embedding loaded ✅ "
            f"device={_ModelStore.device}"
        )
    except ImportError:
        logger.error(
            "[SpeakerVerifier] pyannote.audio not installed. "
            "Run: pip install pyannote.audio>=3.1.0"
        )
    except Exception as e:
        logger.error(f"[SpeakerVerifier] Model load error: {e}")
    finally:
        _ModelStore.ready.set()


# ── SpeakerVerifier ───────────────────────────────────────────────────────────

class SpeakerVerifier:
    """
    pyannote.audio-based cosine-similarity speaker verifier.

    Loads model in a daemon thread on init. All public methods wait up to
    5 seconds for the model before failing gracefully.
    """

    def __init__(self):
        # Start model loading in background — never block __init__
        if not _ModelStore.ready.is_set():
            threading.Thread(
                target = _load_pyannote,
                daemon = True,
                name   = "PyannoteLoader",
            ).start()
        self._threshold = SECURITY_CONFIG["similarity_threshold"]

    def _wait_for_model(self, timeout: float = 5.0) -> bool:
        """Returns True if model is ready, False if timed out."""
        if _ModelStore.ready.wait(timeout=timeout):
            return _ModelStore.inference is not None
        logger.warning("[SpeakerVerifier] Model not ready within timeout.")
        return False

    # ── Core internals ────────────────────────────────────────────────────────

    def _extract_embedding(
        self,
        audio       : np.ndarray,
        sample_rate : int = 16000,
    ) -> Optional[np.ndarray]:
        """
        Converts raw float32 audio to a pyannote speaker embedding.

        Args:
            audio       : float32 numpy array at sample_rate Hz.
            sample_rate : Audio sample rate (pyannote expects 16kHz).

        Returns:
            1-D numpy array (embedding) or None on failure.
        """
        if not self._wait_for_model():
            return None

        if audio is None or len(audio) == 0:
            logger.warning("[SpeakerVerifier] _extract_embedding: empty audio.")
            return None

        # pyannote needs at least 0.5 seconds of audio
        min_samples = int(sample_rate * 0.5)
        if len(audio) < min_samples:
            logger.warning(
                f"[SpeakerVerifier] Audio too short "
                f"({len(audio)/sample_rate:.2f}s < 0.5s required)."
            )
            return None

        try:
            import torch

            # Build AudioFile dict that pyannote Inference accepts
            waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
            audio_file = {
                "waveform"   : waveform,
                "sample_rate": sample_rate,
            }

            t0        = time.perf_counter()
            embedding = _ModelStore.inference(audio_file)
            elapsed   = time.perf_counter() - t0

            if hasattr(embedding, "data"):
                emb_array = np.array(embedding.data).flatten()
            else:
                emb_array = np.array(embedding).flatten()

            logger.debug(
                f"[SpeakerVerifier] Embedding extracted in {elapsed*1000:.1f}ms "
                f"shape={emb_array.shape}"
            )
            return emb_array

        except Exception as e:
            logger.error(f"[SpeakerVerifier] _extract_embedding error: {e}")
            return None

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity between two embedding vectors.

        Returns:
            Float in range [-1.0, 1.0]. 1.0 = identical direction = same voice.
        """
        try:
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return float(np.dot(a, b) / (norm_a * norm_b))
        except Exception as e:
            logger.error(f"[SpeakerVerifier] _cosine_similarity error: {e}")
            return 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def verify(
        self,
        audio           : np.ndarray,
        claimed_name    : str,
        profile_manager,
    ) -> dict:
        """
        Verifies whether audio matches the claimed speaker profile.

        Args:
            audio           : Raw float32 audio array (16kHz).
            claimed_name    : Profile name to compare against.
            profile_manager : VoiceProfileManager instance.

        Returns:
            {
              "verified":   bool,
              "similarity": float,
              "speaker":    str   (claimed_name or "unknown"),
              "threshold":  float,
            }
        """
        _unverified = {
            "verified"  : False,
            "similarity": 0.0,
            "speaker"   : "unknown",
            "threshold" : self._threshold,
        }

        live_emb = self._extract_embedding(audio)
        if live_emb is None:
            return _unverified

        stored_emb = profile_manager.load_profile(claimed_name)
        if stored_emb is None:
            logger.warning(
                f"[SpeakerVerifier] verify: no profile for '{claimed_name}'."
            )
            return _unverified

        similarity = self._cosine_similarity(live_emb, stored_emb)
        verified   = similarity >= self._threshold

        if verified:
            logger.info(
                f"[SpeakerVerifier] ✅ VERIFIED '{claimed_name}' "
                f"similarity={similarity:.4f} >= threshold={self._threshold}"
            )
        else:
            logger.info(
                f"[SpeakerVerifier] 🔒 REJECTED '{claimed_name}' "
                f"similarity={similarity:.4f} < threshold={self._threshold}"
            )

        return {
            "verified"  : verified,
            "similarity": round(similarity, 4),
            "speaker"   : claimed_name if verified else "unknown",
            "threshold" : self._threshold,
        }

    def identify(
        self,
        audio           : np.ndarray,
        profile_manager,
    ) -> dict:
        """
        Identifies who is speaking by comparing against ALL enrolled profiles.
        Returns the best matching profile above threshold.

        Args:
            audio           : Raw float32 audio array (16kHz).
            profile_manager : VoiceProfileManager instance.

        Returns:
            {
              "verified":   bool,
              "speaker":    str | None,
              "similarity": float,
              "threshold":  float,
            }
        """
        _no_match = {
            "verified"  : False,
            "speaker"   : None,
            "similarity": 0.0,
            "threshold" : self._threshold,
        }

        profiles = profile_manager.list_profiles()
        if not profiles:
            logger.debug("[SpeakerVerifier] identify: no profiles enrolled.")
            return _no_match

        live_emb = self._extract_embedding(audio)
        if live_emb is None:
            return _no_match

        best_name  = None
        best_score = -1.0

        for name in profiles:
            stored_emb = profile_manager.load_profile(name)
            if stored_emb is None:
                continue
            score = self._cosine_similarity(live_emb, stored_emb)
            logger.debug(
                f"[SpeakerVerifier] identify: '{name}' similarity={score:.4f}"
            )
            if score > best_score:
                best_score = score
                best_name  = name

        verified = best_score >= self._threshold

        if verified:
            logger.info(
                f"[SpeakerVerifier] ✅ IDENTIFIED '{best_name}' "
                f"similarity={best_score:.4f} >= threshold={self._threshold}"
            )
        else:
            logger.info(
                f"[SpeakerVerifier] 🔒 UNIDENTIFIED — best='{best_name}' "
                f"similarity={best_score:.4f} < threshold={self._threshold}"
            )

        return {
            "verified"  : verified,
            "speaker"   : best_name if verified else None,
            "similarity": round(best_score, 4),
            "threshold" : self._threshold,
        }