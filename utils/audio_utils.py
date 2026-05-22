"""
utils/audio_utils.py

PURPOSE:
  Shared audio preprocessing helpers used by core/listener.py.
  Keeps all numpy/scipy audio manipulation out of the listener itself.

FUNCTIONS:
  normalize_audio(audio_np)                       → float32 in [-1, 1]
  resample_audio(audio_np, orig_sr, target_sr)    → resampled to target Hz
  pad_audio(audio_np, min_duration_sec, sr)       → pads short clips

All functions accept and return 1-D float32 numpy arrays.
"""

import numpy as np
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Whisper always expects 16 kHz mono float32
WHISPER_SR = 16_000


def normalize_audio(audio_np: np.ndarray) -> np.ndarray:
    """
    Normalizes a raw audio array to float32 values in the range [-1.0, 1.0].

    - Converts to float32 if not already.
    - Handles int16 PCM (from PyAudio raw reads) by dividing by 32768.
    - For float arrays already in range, clips safely instead of rescaling,
      which avoids inflating noise from very quiet recordings.

    Args:
        audio_np : 1-D numpy array (any dtype).

    Returns:
        float32 numpy array with values in [-1.0, 1.0].
    """
    audio = np.array(audio_np, dtype=np.float32)

    # int16 raw PCM — scale to [-1, 1]
    if audio_np.dtype == np.int16:
        audio = audio / 32768.0
        logger.debug("normalize_audio: int16 → float32 scale applied.")
        return audio

    # Already float — just clip in case of minor out-of-range values
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
        logger.debug(f"normalize_audio: peak={peak:.4f} > 1.0 — rescaled.")
    elif peak < 1e-6:
        logger.debug("normalize_audio: near-silent audio detected.")

    return np.clip(audio, -1.0, 1.0)


def resample_audio(
    audio_np  : np.ndarray,
    orig_sr   : int,
    target_sr : int = WHISPER_SR,
) -> np.ndarray:
    """
    Resamples a 1-D audio array from orig_sr to target_sr using scipy.

    faster-whisper and openai-whisper both require exactly 16 kHz input.
    silero-vad also expects 16 kHz. Always pass audio through this before
    sending to any model.

    Args:
        audio_np  : 1-D float32 numpy array.
        orig_sr   : Original sample rate (Hz).
        target_sr : Target sample rate. Defaults to 16000.

    Returns:
        Resampled float32 numpy array at target_sr.
    """
    if orig_sr == target_sr:
        return audio_np.astype(np.float32)

    try:
        from scipy.signal import resample_poly
        from math import gcd
        g          = gcd(orig_sr, target_sr)
        up, down   = target_sr // g, orig_sr // g
        resampled  = resample_poly(audio_np, up, down).astype(np.float32)
        logger.debug(
            f"resample_audio: {orig_sr} Hz → {target_sr} Hz "
            f"(ratio {up}/{down}, samples {len(audio_np)} → {len(resampled)})"
        )
        return resampled
    except ImportError:
        # scipy not available — use numpy linear interpolation as last resort
        logger.warning("scipy not available — falling back to numpy resample.")
        duration   = len(audio_np) / orig_sr
        n_samples  = int(duration * target_sr)
        resampled  = np.interp(
            np.linspace(0, len(audio_np) - 1, n_samples),
            np.arange(len(audio_np)),
            audio_np,
        ).astype(np.float32)
        return resampled


def pad_audio(
    audio_np        : np.ndarray,
    min_duration_sec: float = 1.0,
    sr              : int   = WHISPER_SR,
) -> np.ndarray:
    """
    Pads a short audio clip with trailing silence to reach min_duration_sec.

    Whisper and faster-whisper can silently fail or produce garbage on clips
    shorter than ~0.5–1.0 seconds. This guard ensures a minimum length.

    Args:
        audio_np         : 1-D float32 numpy array.
        min_duration_sec : Minimum required duration in seconds. Default 1.0.
        sr               : Sample rate of the array. Default 16000.

    Returns:
        float32 numpy array of length >= min_duration_sec * sr.
    """
    min_samples = int(min_duration_sec * sr)
    if len(audio_np) >= min_samples:
        return audio_np

    pad_length = min_samples - len(audio_np)
    padded     = np.concatenate(
        [audio_np, np.zeros(pad_length, dtype=np.float32)]
    )
    logger.debug(
        f"pad_audio: padded {len(audio_np)} → {len(padded)} samples "
        f"(added {pad_length} zeros for {min_duration_sec}s minimum)."
    )
    return padded


# ── TTS playback helpers ──────────────────────────────────────────────────────

def play_audio_chunk(audio_np: np.ndarray, sample_rate: int) -> None:
    """
    Plays a numpy audio array through the default output device via sounddevice.

    Blocks until the chunk has finished playing so sentence-level streaming
    stays in order. Caller is responsible for running this in a thread if
    non-blocking behaviour is needed end-to-end.

    Args:
        audio_np    : 1-D float32 numpy array (Kokoro output is already float32).
        sample_rate : Playback sample rate in Hz (Kokoro outputs at 24 000 Hz).
    """
    if audio_np is None or len(audio_np) == 0:
        logger.debug("play_audio_chunk: empty array — skipping.")
        return
    try:
        import sounddevice as sd
        audio = np.asarray(audio_np, dtype=np.float32)
        sd.play(audio, samplerate=sample_rate)
        sd.wait()   # block until this chunk finishes
        logger.debug(
            f"play_audio_chunk: played {len(audio)/sample_rate:.2f}s "
            f"at {sample_rate} Hz."
        )
    except Exception as e:
        logger.error(f"play_audio_chunk error: {e}")


import re as _re

_SPLIT_RE = _re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
_ABBREV_RE = _re.compile(
    r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Lt|Sgt|Cpl|Pvt|Rev|Gov|Pres|Atty|Supt|'
    r'etc|vs|viz|e\.g|i\.e|approx|dept|est|ext|fig|govt|incl|misc|no|\d+)[.!?]$',
    _re.IGNORECASE
)

def split_into_sentences(text: str) -> list[str]:
    """
    Splits text into individual sentences for sentence-level TTS streaming.

    Correctly handles:
    - Abbreviations (Mr., Dr., etc., e.g.) — NOT split here
    - Decimal numbers (3.14, $9.99) — NOT split
    - Ellipses (...) — treated as a single boundary
    - !, ? as sentence terminators
    - Consecutive whitespace / leading/trailing whitespace stripped

    Args:
        text : The full response string from the LLM.

    Returns:
        List of non-empty sentence strings, each stripped of whitespace.
    """
    if not text or not text.strip():
        return []

    # Collapse ellipses to a single period so they don't generate empty splits
    cleaned = _re.sub(r'\.{2,}', '.', text.strip())

    # Split by the general rule (.!? followed by space and uppercase)
    raw_parts = _SPLIT_RE.split(cleaned)
    
    # Re-join false splits caused by abbreviations
    sentences = []
    for part in raw_parts:
        if not sentences:
            sentences.append(part)
        else:
            # If the previous sentence ends with an abbreviation, it wasn't a real split
            if _ABBREV_RE.search(sentences[-1]):
                sentences[-1] = sentences[-1] + " " + part
            else:
                sentences.append(part)

    sentences = [s.strip() for s in sentences if s.strip()]

    logger.debug(
        f"split_into_sentences: {len(sentences)} sentence(s) from "
        f"{len(text)} chars."
    )
    return sentences
