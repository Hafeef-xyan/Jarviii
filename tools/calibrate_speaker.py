"""
tools/calibrate_speaker.py

JARVIS SPEAKER CALIBRATION TOOL
================================
Finds the optimal pyannote cosine-similarity threshold for YOUR specific
microphone and voice, then optionally writes it to config/settings.py.

RUN:
    cd C:\\Users\\DELL\\Jarvis
    python tools/calibrate_speaker.py

PHASES:
    1. Enroll  — 3 x 5-second recordings → mean owner embedding
    2. Test    — 10 x 4-second recordings → similarity scores
    3. Analyse — min, max, mean, median, recommended threshold
    4. Save    — optionally patch config/settings.py and re-enroll profile
"""

import os
import re
import sys
import time
from pathlib import Path
from statistics import mean, median

import numpy as np

# ── Resolve project root so relative paths work regardless of cwd ─────────────
SCRIPT_DIR   = Path(__file__).resolve().parent          # tools/
PROJECT_ROOT = SCRIPT_DIR.parent                        # Jarvis/
SETTINGS_FILE = PROJECT_ROOT / "config" / "settings.py"
PROFILES_DIR  = PROJECT_ROOT / "security" / "profiles"
HF_TOKEN_FILE = PROJECT_ROOT / "security" / ".hf_token"
SR = 16_000   # sample rate Hz


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _banner(text: str) -> None:
    width = 60
    print("\n" + "═" * width)
    print(f"  {text}")
    print("═" * width)


def _step(n: int, text: str) -> None:
    print(f"\n  [{n}] {text}")


def _resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        print("  ✅ HF token found in environment variable.")
        return token
    if HF_TOKEN_FILE.exists():
        token = HF_TOKEN_FILE.read_text().strip()
        if token:
            print(f"  ✅ HF token loaded from {HF_TOKEN_FILE}.")
            return token
    print("  ❌ No HuggingFace token found.")
    print("     Option 1: set environment variable  HF_TOKEN=hf_xxxx")
    print(f"    Option 2: echo 'hf_xxxx' > {HF_TOKEN_FILE}")
    print("     Get token: https://huggingface.co/settings/tokens")
    return None


def _record(duration_sec: int, label: str) -> np.ndarray | None:
    """Records mono float32 audio via sounddevice. Returns None on failure."""
    try:
        import sounddevice as sd
        input(f"\n  Press ENTER to record {label} ({duration_sec}s)...")
        print(f"  🎙️  Recording {label}... speak naturally now!")
        clip = sd.rec(
            int(duration_sec * SR),
            samplerate = SR,
            channels   = 1,
            dtype      = "float32",
        )
        sd.wait()
        audio = clip.flatten()
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.001:
            print(f"  ⚠️  {label}: signal too quiet (RMS={rms:.4f}) — skipping.")
            return None
        print(f"  ✅ {label} captured  (RMS={rms:.4f})")
        return audio
    except Exception as e:
        print(f"  ❌ Recording failed for {label}: {e}")
        return None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — pyannote model loading (inline, no Jarvis imports)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_pyannote(token: str):
    """Loads pyannote/embedding and returns an Inference object."""
    print("\n  Loading pyannote/embedding model (first run downloads ~300 MB)...")
    try:
        import torch
        from pyannote.audio import Model, Inference

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Device: {device.upper()}")

        model = Model.from_pretrained("pyannote/embedding", use_auth_token=token)
        model = model.to(device)
        inference = Inference(model, window="whole")
        print("  ✅ pyannote/embedding ready.")
        return inference, device
    except ImportError:
        print("  ❌ pyannote.audio not installed. Run: pip install pyannote.audio>=3.1.0")
        sys.exit(1)
    except Exception as e:
        print(f"  ❌ Model load failed: {e}")
        sys.exit(1)


def _extract_embedding(inference, audio: np.ndarray) -> np.ndarray | None:
    """Returns speaker embedding array for the given audio."""
    try:
        import torch
        waveform   = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        audio_file = {"waveform": waveform, "sample_rate": SR}
        embedding  = inference(audio_file)
        arr = np.array(embedding.data if hasattr(embedding, "data") else embedding).flatten()
        return arr
    except Exception as e:
        print(f"  ⚠️  Embedding extraction failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — settings.py patcher
# ═══════════════════════════════════════════════════════════════════════════════

def _get_current_threshold() -> float | None:
    """Reads the current similarity_threshold from config/settings.py."""
    try:
        text = SETTINGS_FILE.read_text(encoding="utf-8")
        m = re.search(r'"similarity_threshold"\s*:\s*([0-9.]+)', text)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def _patch_threshold(new_value: float) -> bool:
    """Replaces similarity_threshold value in config/settings.py."""
    try:
        text = SETTINGS_FILE.read_text(encoding="utf-8")
        patched = re.sub(
            r'("similarity_threshold"\s*:\s*)([0-9.]+)',
            lambda m: f'{m.group(1)}{new_value:.2f}',
            text,
        )
        if patched == text:
            print("  ⚠️  Pattern not found in settings.py — no change made.")
            return False
        SETTINGS_FILE.write_text(patched, encoding="utf-8")
        return True
    except Exception as e:
        print(f"  ❌ Failed to patch settings.py: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Main calibration flow
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    _banner("JARVIS SPEAKER CALIBRATION")
    print("""
  This script finds your optimal voice recognition threshold.
  Speak naturally — pretend you are giving Jarvis a command.
  Avoid background noise. Keep mic distance consistent.
    """)

    # ── Resolve HF token ──────────────────────────────────────────────────────
    _banner("STEP 0 — HuggingFace Token")
    token = _resolve_hf_token()
    if token is None:
        sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────────────
    inference, device = _load_pyannote(token)

    # ── PHASE 1: Enroll ───────────────────────────────────────────────────────
    _banner("PHASE 1 — ENROLLMENT  (3 samples × 5 seconds)")
    print("  Say something like: 'Hey Jarvis, show me today's schedule.'")
    print("  Use your normal speaking voice. Vary the sentences slightly.\n")

    enroll_embeddings = []
    for i in range(1, 4):
        audio = _record(5, f"Enroll sample {i}/3")
        if audio is None:
            continue
        emb = _extract_embedding(inference, audio)
        if emb is not None:
            enroll_embeddings.append(emb)
        else:
            print(f"  ⚠️  Could not extract embedding for enroll sample {i}.")

    if len(enroll_embeddings) < 2:
        print("\n  ❌ Need at least 2 successful enrollment samples. Exiting.")
        sys.exit(1)

    mean_embedding = np.mean(np.stack(enroll_embeddings), axis=0)
    # Normalise the mean embedding
    norm = np.linalg.norm(mean_embedding)
    if norm > 0:
        mean_embedding = mean_embedding / norm

    print(f"\n  ✅ Owner reference embedding built from {len(enroll_embeddings)} sample(s).")

    # ── PHASE 2: Test ─────────────────────────────────────────────────────────
    _banner("PHASE 2 — TESTING  (10 samples × 4 seconds)")
    print("  Keep speaking naturally. Different sentences each time.")
    print("  These scores determine your threshold.\n")

    scores = []
    for i in range(1, 11):
        audio = _record(4, f"Test sample {i}/10")
        if audio is None:
            print(f"  ⏭️   Skipping sample {i}.")
            continue
        emb = _extract_embedding(inference, audio)
        if emb is None:
            print(f"  ⚠️  Embedding failed for sample {i} — skipping.")
            continue
        sim = _cosine(mean_embedding, emb)
        scores.append(sim)
        icon = "✅" if sim >= 0.60 else "⚠️ "
        print(f"  Sample {i:>2}: similarity = {sim:.3f}  {icon}")

    if len(scores) < 3:
        print("\n  ❌ Not enough valid test samples (need ≥3). Exiting.")
        sys.exit(1)

    # ── PHASE 3: Analysis ─────────────────────────────────────────────────────
    _banner("PHASE 3 — ANALYSIS")

    sorted_scores = sorted(scores)
    s_min    = min(scores)
    s_max    = max(scores)
    s_mean   = mean(scores)
    s_median = median(scores)
    recommended = round(max(0.01, s_median - 0.05), 2)
    current   = _get_current_threshold()

    print(f"\n  Scores (sorted): {[f'{s:.3f}' for s in sorted_scores]}")
    print(f"\n  Min    : {s_min:.3f}")
    print(f"  Max    : {s_max:.3f}")
    print(f"  Mean   : {s_mean:.3f}")
    print(f"  Median : {s_median:.3f}")

    width = 38
    print("\n" + "═" * width)
    print(f"  RECOMMENDED THRESHOLD: {recommended:.2f}")
    print(f"  Current setting:       {current if current is not None else '(unknown)'}")
    print("═" * width)

    print(f"""
  How the recommendation works:
    Median score = {s_median:.3f}
    Safety margin = -0.05
    Recommended  = {recommended:.2f}

  If you keep getting locked out → lower the threshold slightly.
  If strangers are getting access → raise the threshold slightly.
    """)

    # ── PHASE 4: Auto-save ────────────────────────────────────────────────────
    _banner("PHASE 4 — SAVE THRESHOLD")
    answer = input(f"  Save threshold {recommended:.2f} to config/settings.py? (y/n): ").strip().lower()
    if answer == "y":
        ok = _patch_threshold(recommended)
        if ok:
            print(f"  ✅ Threshold updated in config/settings.py  ({recommended:.2f})")
        else:
            print("  ❌ Auto-save failed. Set it manually:")
            print(f'     "similarity_threshold": {recommended:.2f},')
    else:
        print("  Skipped. To update manually, find this line in config/settings.py:")
        print(f'    "similarity_threshold": {current},')
        print(f"  and change it to:")
        print(f'    "similarity_threshold": {recommended:.2f},')

    # ── Optional: re-enroll owner profile ────────────────────────────────────
    _banner("OPTIONAL — RE-ENROLL OWNER PROFILE")
    owner_profile = PROFILES_DIR / "owner.npy"
    print("  Re-enrolling overwrites the stored voice fingerprint with the")
    print("  mean embedding from Phase 1 (your freshest samples).\n")

    if owner_profile.exists():
        print(f"  Existing profile: {owner_profile}")
    else:
        print("  No existing profile found.")

    answer2 = input("  Re-enroll owner profile with Phase 1 samples? (y/n): ").strip().lower()
    if answer2 == "y":
        try:
            PROFILES_DIR.mkdir(parents=True, exist_ok=True)
            if owner_profile.exists():
                owner_profile.unlink()
                print("  🗑️  Deleted old owner.npy")
            np.save(str(owner_profile), mean_embedding)
            print(f"  ✅ New owner profile saved → {owner_profile}")
            print("  Jarvis will use this embedding next boot.")
        except Exception as e:
            print(f"  ❌ Failed to save profile: {e}")
    else:
        print("  Profile unchanged.")

    _banner("CALIBRATION COMPLETE")
    print("  Restart Jarvis for the new threshold to take effect.\n")


if __name__ == "__main__":
    main()
