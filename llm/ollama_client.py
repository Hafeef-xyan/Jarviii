"""
llm/ollama_client.py

PURPOSE:
  The ONLY place in the entire project that talks to Ollama.
  Every other module uses this class — never import ollama directly elsewhere.

METHODS:
  chat(system_prompt, user_input, history, model_name)
      → Main conversation. model_name is optional; defaults to primary model.
  quick_ask(prompt, model_name)
      → Single-shot, no history (used by intent router for classification).
  health_check(model_name)
      → Pings Ollama to verify a specific model is available.
  preload_models()
      → Warms all 4 models into Ollama's memory on startup.
  stream_chat(system_prompt, user_input, out_queue, model_name, history)
      → Streams each token chunk into a provided queue.Queue() object.
"""

import time
import queue
import ollama
from utils.logger import setup_logger
from config.settings import LLM_CONFIG, MODEL_REGISTRY

logger = setup_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
_RETRY_ATTEMPTS    = 2
_RETRY_BASE_DELAY  = 0.5   # seconds; doubles each retry (exponential backoff)
_FALLBACK_MODEL    = MODEL_REGISTRY["summarization"]["name"]   # llama3.1:8b
_HEALTH_CACHE      = {"models": [], "ts": 0}
_HEALTH_CACHE_TTL  = 120   # seconds


class OllamaClient:

    def __init__(self):
        self.base_model     = LLM_CONFIG["model"]       # qwen2.5 — primary
        self.base_url       = LLM_CONFIG["base_url"]
        self._verify_connection()

    # ── Startup ───────────────────────────────────────────────────────────────

    def _verify_connection(self):
        """Confirm Ollama is running. Does NOT check individual models."""
        try:
            ollama.list()
            logger.info("OllamaClient — Ollama daemon reachable ✅")
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}.\n"
                f"Is Ollama running?  Error: {e}"
            )

    def health_check(self, model_name: str) -> bool:
        """
        Returns True if model_name is available in Ollama, False otherwise.
        Caches the model list for _HEALTH_CACHE_TTL seconds to avoid
        redundant HTTP round-trips on every inference call.
        """
        try:
            now = time.time()
            if now - _HEALTH_CACHE["ts"] > _HEALTH_CACHE_TTL:
                _HEALTH_CACHE["models"] = [m.model for m in ollama.list().models]
                _HEALTH_CACHE["ts"] = now
                logger.debug(f"health_check cache refreshed — {len(_HEALTH_CACHE['models'])} models")
            if model_name in _HEALTH_CACHE["models"]:
                return True
            logger.warning(
                f"health_check FAILED — '{model_name}' not found in Ollama. "
                f"Run: ollama pull {model_name}"
            )
            return False
        except Exception as e:
            logger.error(f"health_check error for '{model_name}': {e}")
            return False

    def preload_models(self) -> None:
        """
        Sends a minimal dummy prompt to each model so Ollama loads their
        weights into VRAM before the first real user query hits.
        Call this once on startup (non-blocking — runs per model sequentially).
        """
        logger.info("Preloading all 4 models into Ollama memory...")
        for category, cfg in MODEL_REGISTRY.items():
            model = cfg["name"]
            if not self.health_check(model):
                logger.warning(f"Skipping preload for '{model}' — not installed.")
                continue
            try:
                ollama.chat(
                    model=model,
                    messages=[{"role": "user", "content": "hi"}],
                    options={"num_predict": 1, "num_ctx": 64},
                )
                logger.info(f"Preloaded '{model}' ({category}) ✅")
            except Exception as e:
                logger.warning(f"Preload failed for '{model}': {e}")

    # ── Core Chat ─────────────────────────────────────────────────────────────

    def chat(
        self,
        system_prompt : str,
        user_input    : str,
        history       : list = None,
        model_name    : str  = None,
    ) -> str:
        """
        Main conversation method with retry + exponential backoff.

        Args:
            system_prompt : Model-specific personality / mode instructions.
            user_input    : Cleaned user text (secrets already stripped).
            history       : Optional [{\"role\": ..., \"content\": ...}] for context.
            model_name    : Which Ollama model to call. Defaults to primary model.

        Returns:
            str: The model's reply, or a graceful error message.
        """
        model    = model_name or self.base_model
        cfg      = self._cfg_for_model(model)
        messages = self._build_messages(system_prompt, user_input, history)

        last_error = None
        for attempt in range(1, _RETRY_ATTEMPTS + 1):
            try:
                response = ollama.chat(
                    model    = model,
                    messages = messages,
                    options  = {
                        "temperature"    : cfg["temperature"],
                        "num_predict"    : cfg["max_tokens"],
                        "num_ctx"        : cfg["context_window"],
                        "repeat_penalty" : 1.15,
                        "top_p"          : 0.9,
                    },
                    keep_alive = "10m",
                )
                reply = response["message"]["content"].strip()
                logger.info(
                    f"chat() [{model}] attempt={attempt} "
                    f"reply={reply[:80]!r}..."
                )
                return reply

            except Exception as e:
                last_error = e
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    f"chat() [{model}] attempt {attempt}/{_RETRY_ATTEMPTS} "
                    f"failed: {e}. Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)

        logger.error(
            f"chat() [{model}] all {_RETRY_ATTEMPTS} attempts failed. "
            f"Last error: {last_error}"
        )
        return "I encountered an error. Please try again."

    def quick_ask(self, prompt: str, model_name: str = None) -> str:
        """
        Single-shot prompt — no history, no system prompt.
        Used by the intent router for classification and internal tasks.

        Args:
            prompt     : Raw prompt string.
            model_name : Which model to call. Defaults to phi3:mini for speed.

        Returns:
            str: Model response (short, deterministic), or "" on failure.
        """
        model = model_name or MODEL_REGISTRY["chitchat"]["name"]  # phi3:mini

        try:
            response = ollama.chat(
                model    = model,
                messages = [{"role": "user", "content": prompt}],
                options  = {
                    "temperature" : 0.1,   # low → consistent classification output
                    "num_predict" : 32,    # category word is short
                    "num_ctx"     : 512,
                },
                keep_alive = "10m",
            )
            result = response["message"]["content"].strip()
            logger.debug(f"quick_ask() [{model}] → {result!r}")
            return result

        except Exception as e:
            logger.error(f"quick_ask() [{model}] error: {e}")
            return ""

    # ── Streaming ─────────────────────────────────────────────────────────────

    def stream_chat(
        self,
        system_prompt : str,
        user_input    : str,
        out_queue     : queue.Queue,
        model_name    : str  = None,
        history       : list = None,
    ) -> None:
        """
        Streams the model response token-by-token into out_queue.
        Puts each chunk string as an item; puts None when done (sentinel).

        Callers consume like:
            while (chunk := out_queue.get()) is not None:
                print(chunk, end="", flush=True)

        Args:
            system_prompt : Model-specific personality.
            user_input    : Cleaned user text.
            out_queue     : queue.Queue to push token chunks into.
            model_name    : Which model to use. Defaults to primary.
            history       : Optional conversation history.
        """
        model    = model_name or self.base_model
        cfg      = self._cfg_for_model(model)
        messages = self._build_messages(system_prompt, user_input, history)

        logger.info(f"stream_chat() starting — model={model}")
        try:
            stream = ollama.chat(
                model    = model,
                messages = messages,
                stream   = True,
                options  = {
                    "temperature"    : cfg["temperature"],
                    "num_predict"    : cfg["max_tokens"],
                    "num_ctx"        : cfg["context_window"],
                    "repeat_penalty" : 1.15,
                    "top_p"          : 0.9,
                },
                keep_alive = "10m",
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                out_queue.put(token)
            logger.info(f"stream_chat() [{model}] — stream complete.")
        except Exception as e:
            logger.error(f"stream_chat() [{model}] error: {e}")
            out_queue.put("\n[Stream error — please try again.]")
        finally:
            out_queue.put(None)   # sentinel — always sent, even on error

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _cfg_for_model(self, model_name: str) -> dict:
        """
        Look up per-model config from MODEL_REGISTRY by model string.
        Falls back to base LLM_CONFIG values if no match.
        """
        for cfg in MODEL_REGISTRY.values():
            if cfg["name"] == model_name:
                return cfg
        # Unknown model — use reasonable defaults
        logger.debug(f"_cfg_for_model: '{model_name}' not in registry, using defaults.")
        return {
            "temperature":    LLM_CONFIG["temperature"],
            "max_tokens":     LLM_CONFIG["max_tokens"],
            "context_window": LLM_CONFIG["context_window"],
        }

    def _build_messages(
        self,
        system_prompt : str,
        user_input    : str,
        history       : list = None,
    ) -> list:
        """
        Assembles messages list in Ollama/OpenAI format.
        Keeps only last 6 exchanges to manage RAM usage.
        """
        messages = [{"role": "system", "content": system_prompt}]

        if history:
            messages.extend(history[-6:])  # last 6 only — RAM friendly

        messages.append({"role": "user", "content": user_input})
        return messages