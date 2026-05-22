"""
core/voice_profile.py

PURPOSE:
  Manages on-disk voice profile embeddings (.npy files) for the
  pyannote.audio speaker verification system.

  Each profile is a single mean numpy array stored as:
    {SECURITY_CONFIG["profiles_dir"]}/{name}.npy

PUBLIC API:
  pm = VoiceProfileManager()
  ok = pm.enroll(name, audio_samples, embedding_fn)  → bool
  v  = pm.load_profile(name)                          → np.ndarray | None
  pm.list_profiles()                                  → list[str]
  pm.delete_profile(name)                             → bool
  pm.profile_exists(name)                             → bool

NEVER RAISES — all file I/O errors are logged and return safe defaults.
Profile arrays are NEVER logged in full — only name and shape are logged.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Callable

from config.settings import SECURITY_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)


class VoiceProfileManager:
    """
    On-disk voice embedding store.
    Profiles are plain .npy files — no encryption, no cloud.
    All biometric data stays local.
    """

    def __init__(self):
        self._profiles_dir = Path(SECURITY_CONFIG["profiles_dir"])
        self._profiles_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"[VoiceProfileManager] Profiles directory: {self._profiles_dir} "
            f"| existing profiles: {self.list_profiles()}"
        )

    def _profile_path(self, name: str) -> Path:
        return self._profiles_dir / f"{name}.npy"

    # ── Public API ────────────────────────────────────────────────────────────

    def enroll(
        self,
        name          : str,
        audio_samples : list[np.ndarray],
        embedding_fn  : Callable[[np.ndarray], Optional[np.ndarray]],
    ) -> bool:
        """
        Enrolls a speaker by averaging embeddings from multiple audio samples.

        Args:
            name          : Profile name (e.g. "owner").
            audio_samples : List of raw float32 numpy audio arrays (16kHz).
            embedding_fn  : Callable that maps np.ndarray → np.ndarray | None.
                            Should be SpeakerVerifier._extract_embedding.

        Returns:
            True on success, False if any step fails.
        """
        if not audio_samples:
            logger.error(f"[VoiceProfileManager] enroll: no audio samples provided.")
            return False

        required = SECURITY_CONFIG.get("enrollment_samples_required", 3)
        if len(audio_samples) < required:
            logger.warning(
                f"[VoiceProfileManager] enroll: got {len(audio_samples)} sample(s), "
                f"need {required}. Proceeding with available samples."
            )

        embeddings = []
        for i, audio in enumerate(audio_samples):
            try:
                emb = embedding_fn(audio)
                if emb is not None:
                    embeddings.append(emb)
                    logger.debug(
                        f"[VoiceProfileManager] enroll: sample {i+1} embedded "
                        f"shape={emb.shape}"
                    )
                else:
                    logger.warning(
                        f"[VoiceProfileManager] enroll: sample {i+1} returned None."
                    )
            except Exception as e:
                logger.error(
                    f"[VoiceProfileManager] enroll: sample {i+1} error: {e}"
                )

        if not embeddings:
            logger.error(
                f"[VoiceProfileManager] enroll: all samples failed — "
                f"profile not saved."
            )
            return False

        mean_embedding = np.mean(embeddings, axis=0)

        # Variance quality check — informational only, does not block enrollment.
        if len(embeddings) > 1:
            std_per_dim = np.std(np.stack(embeddings, axis=0), axis=0)
            mean_std    = float(np.mean(std_per_dim))
            logger.debug(
                f"[VoiceProfileManager] enroll: mean embedding std={mean_std:.4f} "
                f"across {len(embeddings)} sample(s)."
            )
            if mean_std > 0.3:
                logger.warning(
                    "[VoiceProfileManager] High variance in enrollment samples — "
                    "consider re-enrolling in a quieter environment."
                )

        return self._save_profile(name, mean_embedding)

    def load_profile(self, name: str) -> Optional[np.ndarray]:
        """
        Loads a profile embedding from disk.

        Args:
            name : Profile name without extension.

        Returns:
            numpy array of shape (embedding_dim,) or None if not found.
        """
        path = self._profile_path(name)
        if not path.exists():
            logger.debug(
                f"[VoiceProfileManager] load_profile: '{name}' not found."
            )
            return None
        try:
            embedding = np.load(str(path))
            logger.debug(
                f"[VoiceProfileManager] load_profile: '{name}' loaded "
                f"shape={embedding.shape}"
            )
            return embedding
        except Exception as e:
            logger.error(
                f"[VoiceProfileManager] load_profile: '{name}' error: {e}"
            )
            return None

    def list_profiles(self) -> list[str]:
        """
        Returns all profile names (without .npy extension) in profiles_dir.
        """
        try:
            return [p.stem for p in self._profiles_dir.glob("*.npy")]
        except Exception as e:
            logger.error(f"[VoiceProfileManager] list_profiles error: {e}")
            return []

    def delete_profile(self, name: str) -> bool:
        """
        Deletes a profile file.

        Args:
            name : Profile name without extension.

        Returns:
            True if deleted, False if not found or error.
        """
        path = self._profile_path(name)
        if not path.exists():
            logger.warning(
                f"[VoiceProfileManager] delete_profile: '{name}' not found."
            )
            return False
        try:
            path.unlink()
            logger.info(f"[VoiceProfileManager] delete_profile: '{name}' removed.")
            return True
        except Exception as e:
            logger.error(
                f"[VoiceProfileManager] delete_profile: '{name}' error: {e}"
            )
            return False

    def profile_exists(self, name: str) -> bool:
        """Returns True if a profile .npy file exists for name."""
        return self._profile_path(name).exists()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _save_profile(self, name: str, embedding: np.ndarray) -> bool:
        """Saves embedding to disk. Never logs the array values."""
        path = self._profile_path(name)
        try:
            np.save(str(path), embedding)
            logger.info(
                f"[VoiceProfileManager] Profile '{name}' saved "
                f"(shape={embedding.shape}, bytes={path.stat().st_size})."
            )
            return True
        except Exception as e:
            logger.error(
                f"[VoiceProfileManager] _save_profile: '{name}' error: {e}"
            )
            return False