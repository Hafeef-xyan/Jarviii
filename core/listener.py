"""
core/listener.py

PURPOSE:
  Push-to-talk voice capture thread.
  Records audio → silero-vad filter → faster-whisper transcription
  → speaker ID → auth check → drops result into shared input_queue.

CONTROLS:
  F2        : hold to record, release to process
  F3        : toggle voice input ON / OFF
  ESC       : signals shutdown (handled in main.py)

DEPENDS ON:
  core/speaker_id.py    — who is speaking?
  core/auth_manager.py  — what mode are we in?
  utils/audio_utils.py  — normalize / resample / pad helpers
  faster-whisper        — GPU-accelerated STT (large-v3-turbo)
  silero-vad            — torch.hub VAD for real-time chunk filtering
"""

import sys
import time
import queue
import threading
import numpy as np
import pyaudio
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config.settings import KEYS, SAMPLE_RATE, STT_CONFIG
from utils.logger import setup_logger
from utils.audio_utils import normalize_audio, resample_audio, pad_audio

logger = setup_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_RECORD_SECONDS = 30      # Safety cap — stops if SPACE held too long
MIN_RECORD_SECONDS = 0.5     # Ignore accidental taps shorter than this
CHUNK_SIZE         = 512     # PyAudio frames per read (silero-vad needs ≤512 @ 16kHz)
VAD_SAMPLE_RATE    = 16_000  # silero-vad always works at 16kHz


# ── CUDA auto-detection ───────────────────────────────────────────────────────

def _resolve_device() -> tuple[str, str]:
    """
    Returns (device, compute_type) with CUDA availability check.
    Falls back to ('cpu', 'int8') gracefully if torch/CUDA unavailable.
    """
    preferred_device  = STT_CONFIG["device"]
    preferred_compute = STT_CONFIG["compute_type"]

    if preferred_device == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
                logger.info(f"CUDA available — using GPU: {gpu}")
                return "cuda", preferred_compute
            else:
                logger.warning(
                    "CUDA requested but torch.cuda.is_available() = False. "
                    "Falling back to CPU / int8."
                )
        except ImportError:
            logger.warning(
                "torch not importable — cannot use CUDA. "
                "Falling back to CPU / int8."
            )
    else:
        logger.info(f"Device override: '{preferred_device}' from STT_CONFIG.")
        return preferred_device, preferred_compute

    return "cpu", "int8"


# ── Model Loaders (each loaded once at class init, reused every recording) ────

class _ModelStore:
    """Container for lazily-initialised STT and VAD model references."""
    whisper = None
    vad     = None
    vad_utils = None
    device  = None
    lock    = threading.Lock()


def _load_whisper() -> None:
    """Loads faster-whisper WhisperModel into _ModelStore."""
    with _ModelStore.lock:
        if _ModelStore.whisper is not None:
            return
        try:
            from faster_whisper import WhisperModel
            device, compute_type = _resolve_device()
            _ModelStore.device = device
            logger.info(
                f"Loading faster-whisper '{STT_CONFIG['model_size']}' "
                f"on {device} ({compute_type})..."
            )
            _ModelStore.whisper = WhisperModel(
                model_size_or_path = STT_CONFIG["model_size"],
                device             = device,
                compute_type       = compute_type,
            )
            logger.info(
                f"faster-whisper '{STT_CONFIG['model_size']}' "
                f"loaded on {device} ✅"
            )
        except Exception as e:
            logger.error(f"Failed to load faster-whisper model: {e}")
            raise


def _load_silero_vad() -> None:
    """Loads silero-vad from torch.hub into _ModelStore."""
    with _ModelStore.lock:
        if _ModelStore.vad is not None:
            return
        try:
            import torch
            logger.info("Loading silero-vad from torch.hub...")
            model, vad_utils = torch.hub.load(
                repo_or_dir = "snakers4/silero-vad",
                model       = "silero_vad",
                force_reload = False,
                onnx        = False,
            )
            device = _ModelStore.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model  = model.to(device)
            _ModelStore.vad       = model
            _ModelStore.vad_utils = vad_utils
            logger.info(f"silero-vad loaded on {device} ✅")
        except Exception as e:
            logger.error(f"Failed to load silero-vad: {e}")
            raise


# ── VAD Scoring ───────────────────────────────────────────────────────────────

def _vad_score(chunk_np: np.ndarray) -> float:
    """
    Runs a single 512-sample chunk through silero-vad.
    Returns a speech probability score in [0.0, 1.0].
    Returns 1.0 (pass-through) if the VAD model failed to load.
    """
    if _ModelStore.vad is None:
        return 1.0

    try:
        import torch
        device = _ModelStore.device or "cpu"
        tensor = torch.from_numpy(chunk_np).float().to(device)
        score  = _ModelStore.vad(tensor, VAD_SAMPLE_RATE).item()
        return float(score)
    except Exception as e:
        logger.debug(f"_vad_score error: {e}")
        return 1.0   # on error, keep the chunk rather than silently drop it


# ── Transcription ─────────────────────────────────────────────────────────────

def _transcribe(audio: np.ndarray) -> str:
    """
    Preprocesses and transcribes audio using faster-whisper.

    Pipeline:
      normalize → resample to 16kHz → pad to 1s min → faster-whisper
      → post-transcription corrections for known misrecognitions

    Args:
        audio : 1-D float32 numpy array captured from PyAudio.

    Returns:
        Transcript string, stripped of whitespace. "" on failure.
    """
    try:
        # Preprocessing
        audio = normalize_audio(audio)
        audio = resample_audio(audio, SAMPLE_RATE, VAD_SAMPLE_RATE)
        audio = pad_audio(audio, min_duration_sec=1.0, sr=VAD_SAMPLE_RATE)

        model = _ModelStore.whisper
        if model is None:
            logger.error("Whisper model not loaded — cannot transcribe.")
            return ""

        t0 = time.perf_counter()

        segments, info = model.transcribe(
            audio,
            language           = STT_CONFIG["language"],
            vad_filter         = STT_CONFIG["vad_filter"],
            vad_parameters     = {"threshold": STT_CONFIG["vad_threshold"]},
            beam_size          = 3,
            best_of            = 1,
            temperature        = 0.0,
            initial_prompt     = STT_CONFIG.get("initial_prompt", ""),
            condition_on_previous_text = False,
            no_speech_threshold = 0.5,
        )

        # faster-whisper returns a generator — consume it
        transcript = " ".join(seg.text for seg in segments).strip()

        # ── Post-transcription corrections ────────────────────────────────
        # Fix known Whisper misrecognitions using the corrections dictionary
        corrections = STT_CONFIG.get("corrections", {})
        if corrections and transcript:
            lower = transcript.lower()
            for wrong, right in corrections.items():
                if wrong in lower:
                    # Case-insensitive replacement
                    import re
                    transcript = re.sub(re.escape(wrong), right, transcript, flags=re.IGNORECASE)
                    logger.debug(f"STT correction: '{wrong}' → '{right}'")

        elapsed = time.perf_counter() - t0
        logger.info(
            f"Transcribed in {elapsed:.2f}s on {_ModelStore.device} | "
            f"lang={info.language} prob={info.language_probability:.2f} | "
            f"text={transcript!r}"
        )
        return transcript

    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        return ""


# ── Recording (with silero-vad per-chunk filtering) ──────────────────────────

def _record_while_held(stop_event: threading.Event) -> np.ndarray:
    """
    Captures microphone audio via PyAudio until stop_event is set
    (F2 released) or MAX_RECORD_SECONDS is reached.

    Each 512-sample chunk is run through silero-vad; chunks that score
    below STT_CONFIG['vad_threshold'] are discarded before accumulation.

    Returns a float32 1-D numpy array at SAMPLE_RATE.
    """
    pa           = pyaudio.PyAudio()
    speech_chunks = []
    max_chunks   = int(MAX_RECORD_SECONDS * SAMPLE_RATE / CHUNK_SIZE)
    threshold    = STT_CONFIG["vad_threshold"]

    stream = pa.open(
        format            = pyaudio.paInt16,
        channels          = 1,
        rate              = SAMPLE_RATE,
        input             = True,
        frames_per_buffer = CHUNK_SIZE,
    )

    try:
        chunk_count = 0
        while not stop_event.is_set() and chunk_count < max_chunks:
            raw   = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

            score = _vad_score(chunk)
            if score >= threshold:
                speech_chunks.append(chunk)

            chunk_count += 1
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()

    if not speech_chunks:
        return np.array([], dtype=np.float32)

    result = np.concatenate(speech_chunks, axis=0)
    logger.debug(
        f"_record_while_held: kept {len(speech_chunks)}/{chunk_count} chunks "
        f"(vad_threshold={threshold})"
    )
    return result


# ── Listener Thread ───────────────────────────────────────────────────────────

class VoiceListener:
    """
    Runs as a background daemon thread.
    Monitors keyboard for F2 (push-to-talk) and F3 (voice toggle).
    Drops processed results into input_queue for main.py to consume.

    Output dict format (identical to text_input.py — main.py handles both):
    {
        "source"      : "voice",
        "raw_text"    : str,        # original transcript
        "clean_text"  : str,        # secret phrase stripped
        "identity"    : str,        # "owner" | "unknown" | ...
        "confidence"  : float,      # speaker ID score
        "mode"        : Mode,       # current auth mode
        "action"      : str         # "upgraded" | "none" | ...
    }
    """

    def __init__(self, input_queue: queue.Queue, auth_manager):
        self.input_queue   = input_queue
        self.auth          = auth_manager
        self.voice_enabled = True
        self._stop_flag    = threading.Event()
        self._thread       = None
        # Optional callback: called the instant F2 is pressed.
        # Wire speaker.interrupt() here so talking immediately cuts Jarvis off.
        self.on_ptt_start  = None   # type: callable | None

    def start(self):
        """Starts model loading and the listener loop in daemon threads."""
        # Preload both models in background so startup doesn't stall main loop
        threading.Thread(target=_load_whisper,    name="WhisperLoader",  daemon=True).start()
        threading.Thread(target=_load_silero_vad, name="SileroVADLoader", daemon=True).start()

        self._thread = threading.Thread(
            target = self._listen_loop,
            name   = "VoiceListener",
            daemon = True,
        )
        self._thread.start()
        logger.info("VoiceListener started (faster-whisper + silero-vad).")

    def stop(self):
        """Signals the listener thread to exit cleanly."""
        self._stop_flag.set()
        logger.info("VoiceListener stopped.")

    def _listen_loop(self):
        """
        Main loop — runs until stop() is called.
        Uses pynput for non-blocking key detection.
        Dispatches each recording to a background thread so the key
        listener stays responsive during potentially slow transcription.
        """
        try:
            from pynput import keyboard
        except ImportError:
            logger.error("pynput not installed. Run: pip install pynput")
            return

        ptt_active     = threading.Event()   # True while F2 is held
        stop_recording = threading.Event()   # Set when F2 released

        def on_press(key):
            try:
                if key == keyboard.Key.f2 and not ptt_active.is_set():
                    if self.voice_enabled:
                        # Fire interrupt callback BEFORE recording starts
                        # so any ongoing TTS is cut immediately
                        if callable(self.on_ptt_start):
                            try:
                                self.on_ptt_start()
                            except Exception as cb_err:
                                logger.debug(f"on_ptt_start callback error: {cb_err}")
                        ptt_active.set()
                        stop_recording.clear()

                elif key == keyboard.Key.f3:
                    self.voice_enabled = not self.voice_enabled
                    state = "ON 🎙️" if self.voice_enabled else "OFF 🔇"
                    print(f"\n  [Voice input toggled {state}]")
                    logger.info(f"Voice toggled: {state}")

            except Exception as e:
                logger.debug(f"Key press error: {e}")

        def on_release(key):
            try:
                if key == keyboard.Key.f2 and ptt_active.is_set():
                    ptt_active.clear()
                    stop_recording.set()
            except Exception as e:
                logger.debug(f"Key release error: {e}")

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()

        logger.info("Push-to-talk ready. Hold F2 to speak.")

        while not self._stop_flag.is_set():
            if ptt_active.wait(timeout=0.1):
                if not self.voice_enabled:
                    ptt_active.clear()
                    continue

                print("\n  🎙️  Listening... (release F2 to stop)")
                start_time = time.time()

                # Record while F2 held (VAD filters chunks inline)
                audio    = _record_while_held(stop_recording)
                duration = time.time() - start_time

                # Ignore accidental taps
                if duration < MIN_RECORD_SECONDS or len(audio) == 0:
                    logger.debug("Recording too short or empty — ignored.")
                    ptt_active.clear()
                    continue

                print("  ⚙️  Processing...")

                # Run transcription in a non-blocking background thread
                threading.Thread(
                    target = self._process_audio,
                    args   = (audio,),
                    daemon = True,
                ).start()

                ptt_active.clear()

        listener.stop()

    def _process_audio(self, audio: np.ndarray) -> None:
        """
        Background thread: speaker ID + transcription + auth + queue.
        Speaker ID and transcription run IN PARALLEL for speed.
        """
        # ── Run transcription and speaker ID in parallel ──────────────────
        identity   = "unknown"
        transcript = ""

        def _do_transcribe():
            nonlocal transcript
            transcript = _transcribe(audio)

        def _do_speaker_id():
            nonlocal identity
            if hasattr(self.auth, "verify_and_set_mode"):
                identity = self.auth.verify_and_set_mode(audio)

        t_transcribe = threading.Thread(target=_do_transcribe, name="Transcribe", daemon=True)
        t_speaker_id = threading.Thread(target=_do_speaker_id, name="SpeakerID", daemon=True)

        t_transcribe.start()
        t_speaker_id.start()

        t_transcribe.join()
        t_speaker_id.join()

        if not transcript:
            logger.debug("Empty transcript after processing — skipping.")
            return

        confidence = 0.0
        auth_result = self.auth.process_voice_input(identity, confidence, transcript)

        if auth_result.get("action") == "blocked":
            print("  🔒 Input blocked — auth lockout active.")
            return

        result = {
            "source"    : "voice",
            "raw_text"  : transcript,
            "clean_text": auth_result["clean_text"],
            "identity"  : identity,
            "confidence": confidence,
            "mode"      : auth_result["mode"],
            "action"    : auth_result["action"],
        }

        if auth_result["action"] == "upgraded":
            print("  ✅ Full power mode activated.")

        logger.info(
            f"Voice input queued | identity={identity} "
            f"score={confidence:.2f} | mode={auth_result['mode'].value}"
        )

        self.input_queue.put(result)


# ── Standalone Test Block ─────────────────────────────────────────────────────

if __name__ == "__main__":
    from core.auth_manager import AuthManager

    print("\n" + "="*55)
    print("  🤖 JARVIS — Listener Test (faster-whisper + silero-vad)")
    print("="*55)
    print("\n  Controls:")
    print("  F2      → hold to speak")
    print("  F3      → toggle voice on/off")
    print("  Ctrl+C  → exit test\n")

    test_queue = queue.Queue()
    auth       = AuthManager()
    listener   = VoiceListener(test_queue, auth)
    listener.start()

    try:
        while True:
            try:
                result = test_queue.get(timeout=0.5)
                print("\n  ── Result from queue ──────────────────")
                print(f"  Source     : {result['source']}")
                print(f"  Identity   : {result['identity']} ({result['confidence']:.2f})")
                print(f"  Raw text   : {result['raw_text']}")
                print(f"  Clean text : {result['clean_text']}")
                print(f"  Mode       : {result['mode'].value}")
                print(f"  Action     : {result['action']}")
                print("  ───────────────────────────────────────\n")
            except queue.Empty:
                continue
    except KeyboardInterrupt:
        print("\n  Stopping listener...")
        listener.stop()
        print("  ✅ Done.\n")