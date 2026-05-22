"""
core/speaker.py

PURPOSE:
  Kokoro TTS engine wrapper for Jarvis.
  Provides sentence-level streaming synthesis + interrupt support.

PUBLIC API:
  speaker = KokoroSpeaker()
  speaker.speak(text)                  — full-text, sentence-streamed TTS (backward compatible)
  speaker.speak_stream(token_queue)    — reads LLM token queue, synthesizes as sentences arrive
  speaker.interrupt()                  — cuts off mid-sentence playback immediately
  speaker.is_speaking                  — bool property for VoiceListener / main.py to poll

DEPENDS ON:
  kokoro              — TTS synthesis (pip install kokoro)
  sounddevice         — audio playback (pip install sounddevice)
  utils/audio_utils   — play_audio_chunk(), split_into_sentences()
  config/settings     — TTS_CONFIG
"""

import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from config.settings import TTS_CONFIG
from utils.audio_utils import play_audio_chunk, split_into_sentences
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ── CUDA auto-detection ───────────────────────────────────────────────────────

def _resolve_tts_device() -> str:
    """
    Returns 'cuda' if available, 'cpu' otherwise.
    Logs a clear warning on fallback so the user knows why GPU wasn't used.
    """
    preferred = TTS_CONFIG["device"]
    if preferred == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
                logger.info(f"[Speaker] CUDA available — Kokoro on GPU: {gpu}")
                return "cuda"
            logger.warning(
                "[Speaker] CUDA requested but torch.cuda.is_available() = False. "
                "Kokoro falling back to CPU."
            )
        except ImportError:
            logger.warning(
                "[Speaker] torch not importable — cannot use CUDA. "
                "Kokoro falling back to CPU."
            )
    else:
        logger.info(f"[Speaker] Device override: '{preferred}' from TTS_CONFIG.")
        return preferred
    return "cpu"


# ── espeak-ng system check ────────────────────────────────────────────────────

def _check_espeak() -> None:
    """
    Warns at startup if espeak-ng is not found in PATH.
    Kokoro requires it for phoneme generation; synthesis will fail without it.
    """
    if shutil.which("espeak-ng") is None:
        logger.warning(
            "[Speaker] espeak-ng not found in PATH. "
            "Kokoro TTS will fail. "
            "Install it: https://github.com/espeak-ng/espeak-ng/releases"
        )
    else:
        logger.info("[Speaker] espeak-ng found ✅")


# ── Model store (loaded once, reused forever) ─────────────────────────────────

class _TTSModelStore:
    pipeline = None
    device   = None
    lock     = threading.Lock()
    ready    = threading.Event()   # set when pipeline is loaded


def _load_kokoro() -> None:
    """
    Loads the Kokoro KPipeline into _TTSModelStore.
    Runs in a daemon thread at start() so it doesn't block the main loop.
    """
    with _TTSModelStore.lock:
        if _TTSModelStore.pipeline is not None:
            return

    _check_espeak()

    try:
        from kokoro import KPipeline
        device = _resolve_tts_device()
        logger.info(
            f"[Speaker] Loading Kokoro pipeline "
            f"(voice={TTS_CONFIG['voice']}, device={device})..."
        )
        pipeline = KPipeline(lang_code="a", device=device)
        with _TTSModelStore.lock:
            _TTSModelStore.pipeline = pipeline
            _TTSModelStore.device   = device
        _TTSModelStore.ready.set()
        logger.info(f"[Speaker] Kokoro loaded on {device} ✅")
    except ImportError:
        logger.error(
            "[Speaker] kokoro not installed. Run: pip install kokoro sounddevice"
        )
    except Exception as e:
        logger.error(f"[Speaker] Kokoro load failed: {e}")


# ── Core synthesis helper ─────────────────────────────────────────────────────

def _synthesize(sentence: str) -> np.ndarray | None:
    """
    Synthesizes a single sentence string using Kokoro.
    Returns a 1-D float32 numpy array at TTS_CONFIG['sample_rate'],
    or None on failure / empty input.

    Kokoro's __call__ returns a generator of (graphemes, phonemes, audio)
    tuples. We concatenate all audio chunks for a single sentence call.
    """
    if not sentence.strip():
        return None

    pipeline = _TTSModelStore.pipeline
    if pipeline is None:
        logger.warning("[Speaker] Kokoro not loaded yet — skipping synthesis.")
        return None

    try:
        t0     = time.perf_counter()
        chunks = []

        generator = pipeline(
            sentence,
            voice  = TTS_CONFIG["voice"],
            speed  = TTS_CONFIG["speed"],
            split_pattern = None,   # we do our own sentence splitting
        )

        for _, _, audio in generator:
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))

        if not chunks:
            return None

        result  = np.concatenate(chunks)
        elapsed = time.perf_counter() - t0
        duration = len(result) / TTS_CONFIG["sample_rate"]
        logger.info(
            f"[Speaker] Synthesized {duration:.2f}s audio in {elapsed:.2f}s "
            f"| sentence={sentence[:60]!r}"
        )
        return result

    except Exception as e:
        logger.error(f"[Speaker] Synthesis error: {e}")
        return None


# ── Speaker class ─────────────────────────────────────────────────────────────

class KokoroSpeaker:
    """
    Sentence-level streaming TTS using Kokoro on GPU.

    Design principles:
    - speak() remains the same call signature as the old pyttsx3 _speak()
      so main.py needs only minimal changes.
    - speak_stream() consumes an LLM token queue and starts speaking as soon
      as the first sentence boundary is detected — not after full generation.
    - interrupt() stops playback between sentences; sounddevice.stop() cuts
      any audio currently playing immediately.
    - All synthesis + playback happens in the calling thread (speak/speak_stream
      are already called from main.py's non-blocking background threads).
    """

    def __init__(self):
        self._interrupt_flag = threading.Event()
        self._speaking_lock  = threading.Lock()
        self._is_speaking    = False

        # Start Kokoro loading immediately in background
        threading.Thread(
            target = _load_kokoro,
            name   = "KokoroLoader",
            daemon = True,
        ).start()
        logger.info("[Speaker] KokoroSpeaker initialised — model loading in background.")

    # ── Public properties ─────────────────────────────────────────────────────

    @property
    def is_speaking(self) -> bool:
        """True while speak() or speak_stream() is actively producing audio."""
        return self._is_speaking

    # ── Public methods ────────────────────────────────────────────────────────

    def interrupt(self) -> None:
        """
        Interrupts ongoing speech immediately.
        - Sets the interrupt flag so speak() / speak_stream() stop after
          the current synthesis call returns.
        - Calls sounddevice.stop() to cut the currently playing audio chunk.
        """
        if not self._is_speaking:
            return
        logger.info("[Speaker] interrupt() called — stopping playback.")
        self._interrupt_flag.set()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception as e:
            logger.debug(f"[Speaker] interrupt: sd.stop() error: {e}")

    def speak(self, text: str) -> None:
        """
        Synthesizes and plays text, sentence by sentence.

        Fully backward compatible — can be called exactly like the old
        _speak(engine, text) from main.py (just without the engine arg).

        Waits up to 10 s for Kokoro to load if called before init finishes.

        Args:
            text : Full response string from the LLM.
        """
        if not text or not text.strip():
            return

        if not _TTSModelStore.ready.wait(timeout=10):
            logger.warning("[Speaker] speak() called before Kokoro loaded. Skipping.")
            return

        self._interrupt_flag.clear()
        self._set_speaking(True)

        try:
            sentences   = split_into_sentences(text)
            total_start = time.perf_counter()

            for sentence in sentences:
                if self._interrupt_flag.is_set():
                    logger.info("[Speaker] Interrupted — stopping speak().")
                    break

                audio = _synthesize(sentence)
                if audio is None:
                    continue

                if self._interrupt_flag.is_set():
                    break

                play_audio_chunk(audio, TTS_CONFIG["sample_rate"])

            total = time.perf_counter() - total_start
            logger.info(
                f"[Speaker] speak() complete — "
                f"{len(sentences)} sentence(s) in {total:.2f}s total."
            )
        finally:
            self._set_speaking(False)

    def speak_stream(self, token_queue: queue.Queue) -> None:
        """
        Reads LLM tokens from token_queue, detects sentence boundaries,
        and synthesizes + plays each sentence immediately.

        Stops when the None sentinel is received from the queue
        (same sentinel that OllamaClient.stream_chat() sends).

        This produces the overlapped "talking while thinking" effect:
        Jarvis speaks sentence 1 while the LLM is still generating sentence 2+.

        Args:
            token_queue : queue.Queue fed by OllamaClient.stream_chat().
                          Each item is a token str; None = end of stream.
        """
        if not _TTSModelStore.ready.wait(timeout=10):
            logger.warning("[Speaker] speak_stream() called before Kokoro loaded. Skipping.")
            return

        self._interrupt_flag.clear()
        self._set_speaking(True)

        buffer      = ""
        total_start = time.perf_counter()
        spoken      = 0

        try:
            while True:
                try:
                    token = token_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                # None sentinel = LLM stream finished
                if token is None:
                    break

                if self._interrupt_flag.is_set():
                    # Drain the queue silently so the producer doesn't block
                    _drain_queue(token_queue)
                    break

                buffer += token

                # Check if buffer contains a complete sentence boundary
                sentences = split_into_sentences(buffer)

                # If we have >= 2 sentences, all but the last are complete
                while len(sentences) >= 2:
                    ready_sentence = sentences[0]
                    # Rebuild buffer from the remaining sentences
                    sentences = sentences[1:]
                    buffer    = " ".join(sentences)

                    if self._interrupt_flag.is_set():
                        break

                    audio = _synthesize(ready_sentence)
                    if audio is not None and not self._interrupt_flag.is_set():
                        play_audio_chunk(audio, TTS_CONFIG["sample_rate"])
                        spoken += 1

            # Speak whatever remains in the buffer after the stream ends
            remainder = buffer.strip()
            if remainder and not self._interrupt_flag.is_set():
                audio = _synthesize(remainder)
                if audio is not None:
                    play_audio_chunk(audio, TTS_CONFIG["sample_rate"])
                    spoken += 1

            total = time.perf_counter() - total_start
            logger.info(
                f"[Speaker] speak_stream() complete — "
                f"{spoken} sentence(s) spoken in {total:.2f}s."
            )
        finally:
            self._set_speaking(False)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _set_speaking(self, state: bool) -> None:
        with self._speaking_lock:
            self._is_speaking = state


def _drain_queue(q: queue.Queue) -> None:
    """Empties a queue without blocking — used during interrupt to unblock producers."""
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break
