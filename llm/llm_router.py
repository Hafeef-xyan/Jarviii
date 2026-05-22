"""
llm/llm_router.py

PURPOSE:
  Intelligent 4-model router for Jarvis.
  Every user query passes through here before hitting an LLM.

ROUTING LOGIC:
  1. phi3:mini classifies the query into one of:
       chitchat | reasoning | coding | summarization
  2. The matching model from MODEL_REGISTRY is called.
  3. If the primary call fails, llama3.1:8b is used as a fallback.

USAGE (from main.py or any other module):
    from llm.llm_router import LLMRouter
    router = LLMRouter(client)            # client = OllamaClient instance
    result = router.route(user_input, system_prompt=None, history=None)
    response  = result["response"]
    model_used = result["model_used"]
    category  = result["category"]
"""

import re
import queue
from utils.logger import setup_logger
from config.settings import MODEL_REGISTRY
from config.prompts import (
    ROUTER_CLASSIFICATION_PROMPT,
    PHI3_SYSTEM_PROMPT,
    QWEN_SYSTEM_PROMPT,
    DEEPSEEK_SYSTEM_PROMPT,
    LLAMA_SYSTEM_PROMPT,
    JARVIS_SYSTEM_PROMPT,
)

logger = setup_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
_VALID_CATEGORIES  = {"chitchat", "reasoning", "coding", "summarization"}
_FALLBACK_CATEGORY = "summarization"   # llama3.1:8b
_FALLBACK_MODEL    = MODEL_REGISTRY[_FALLBACK_CATEGORY]["name"]

# Map category → the right system prompt for that model
# NOTE: chitchat uses QWEN prompt, NOT PHI3. phi3 is the classifier ONLY —
# it is too small (2.2GB) to generate quality responses (mangles names etc.).
_CATEGORY_PROMPT_MAP = {
    "chitchat":      QWEN_SYSTEM_PROMPT,
    "reasoning":     QWEN_SYSTEM_PROMPT,
    "coding":        DEEPSEEK_SYSTEM_PROMPT,
    "summarization": LLAMA_SYSTEM_PROMPT,
}

# Override which model handles each category.
# phi3:mini ONLY classifies — it never generates a user-facing response.
_CATEGORY_MODEL_OVERRIDE = {
    "chitchat": MODEL_REGISTRY["reasoning"]["name"],  # qwen2.5:14b handles chitchat
}


class LLMRouter:
    """
    Intelligent router that classifies each query and dispatches it
    to the most appropriate local Ollama model.

    Args:
        client : An OllamaClient instance. Injected to avoid circular imports
                 and to make the router testable in isolation.
    """

    def __init__(self, client):
        self._client = client
        logger.info("LLMRouter initialised — 4-model routing active.")

    # ── Public API ────────────────────────────────────────────────────────────

    def route(
        self,
        user_input    : str,
        system_prompt : str  = None,
        history       : list = None,
    ) -> dict:
        """
        Main entry point. Call this instead of client.chat() directly.

        Args:
            user_input    : The user's message (already cleaned / auth-checked).
            system_prompt : Override the auto-selected prompt. Rarely needed.
            history       : Optional conversation history list.

        Returns:
            dict with keys:
              "response"   (str)  — The model's reply.
              "model_used" (str)  — The Ollama model string that replied.
              "category"   (str)  — Classification bucket: chitchat / reasoning / …
              "fallback"   (bool) — True if the primary model failed and
                                    llama3.1:8b took over.
        """
        # ── Step 1: Classify with phi3:mini ───────────────────────────────────
        category = self._classify(user_input)

        # ── Step 2: Select model + prompt ─────────────────────────────────────
        model_cfg  = MODEL_REGISTRY[category]
        model_name = _CATEGORY_MODEL_OVERRIDE.get(category, model_cfg["name"])
        prompt     = system_prompt or _CATEGORY_PROMPT_MAP[category]

        logger.info(
            f"[Router] category='{category}' → model='{model_name}' "
            f"| query={user_input[:60]!r}"
        )

        # ── Step 3: Call selected model with health check first ───────────────
        if self._client.health_check(model_name):
            response = self._client.chat(
                system_prompt = prompt,
                user_input    = user_input,
                history       = history,
                model_name    = model_name,
            )
            # chat() returns its error string on failure — detect it
            if not self._is_error_response(response):
                logger.info(
                    f"[Router] '{model_name}' responded successfully. "
                    f"reply={response[:60]!r}..."
                )
                # Guard: never surface no_tool / none / empty to the speaker
                if not response or response.strip().lower() in (
                    "no_tool", "no_tool+llm_fallback", "none", ""
                ):
                    response = "I don't have the capability to do that currently, sir."
                return {
                    "response":   response,
                    "model_used": model_name,
                    "category":   category,
                    "fallback":   False,
                }
            logger.warning(
                f"[Router] '{model_name}' returned an error response. "
                "Falling back to llama3.1:8b..."
            )
        else:
            logger.warning(
                f"[Router] health_check failed for '{model_name}'. "
                "Falling back to llama3.1:8b..."
            )

        # ── Step 4: Fallback to llama3.1:8b ──────────────────────────────────
        return self._fallback(user_input, history)

    def stream_route(
        self,
        user_input    : str,
        out_queue     : queue.Queue,
        system_prompt : str  = None,
        history       : list = None,
        category      : str  = None,
    ) -> dict:
        """
        Streams the response to out_queue instead of blocking.
        """
        if not category:
            category = self._classify(user_input)

        model_cfg  = MODEL_REGISTRY[category]
        model_name = _CATEGORY_MODEL_OVERRIDE.get(category, model_cfg["name"])
        prompt     = system_prompt or _CATEGORY_PROMPT_MAP[category]

        logger.info(
            f"[Router] stream category='{category}' → model='{model_name}' "
            f"| query={user_input[:60]!r}"
        )

        if self._client.health_check(model_name):
            self._client.stream_chat(
                system_prompt = prompt,
                user_input    = user_input,
                out_queue     = out_queue,
                model_name    = model_name,
                history       = history,
            )
            return {"model_used": model_name, "category": category, "fallback": False}
        else:
            logger.warning(f"[Router] health_check failed for '{model_name}'. Streaming fallback...")
            self._client.stream_chat(
                system_prompt = LLAMA_SYSTEM_PROMPT,
                user_input    = user_input,
                out_queue     = out_queue,
                model_name    = _FALLBACK_MODEL,
                history       = history,
            )
            return {"model_used": _FALLBACK_MODEL, "category": _FALLBACK_CATEGORY, "fallback": True}

    # ── Direct model access (bypasses phi3 classification) ────────────────────

    def direct_chat(
        self,
        user_input    : str,
        system_prompt : str,
        model_name    : str,
        history       : list = None,
    ) -> dict:
        """
        Calls a specific model directly — NO phi3 classification overhead.
        Use this from agents and browser tools that already know which model
        they need. Falls back to llama3.1:8b on failure.

        Args:
            user_input    : The user's message or agent prompt.
            system_prompt : System prompt for the model.
            model_name    : Exact Ollama model string to call.
            history       : Optional conversation history.

        Returns:
            dict with keys: response, model_used, category, fallback
        """
        logger.info(
            f"[Router] direct_chat → model='{model_name}' "
            f"| query={user_input[:60]!r}"
        )

        if self._client.health_check(model_name):
            response = self._client.chat(
                system_prompt = system_prompt,
                user_input    = user_input,
                history       = history,
                model_name    = model_name,
            )
            if not self._is_error_response(response):
                if not response or response.strip().lower() in (
                    "no_tool", "no_tool+llm_fallback", "none", ""
                ):
                    response = "I don't have the capability to do that currently, sir."
                return {
                    "response":   response,
                    "model_used": model_name,
                    "category":   "direct",
                    "fallback":   False,
                }

        # Fallback
        return self._fallback(user_input, history)

    def direct_stream_chat(
        self,
        user_input    : str,
        system_prompt : str,
        model_name    : str,
        out_queue     : queue.Queue,
        history       : list = None,
    ) -> dict:
        """
        Streams from a specific model directly — NO phi3 classification.
        """
        logger.info(
            f"[Router] direct_stream → model='{model_name}' "
            f"| query={user_input[:60]!r}"
        )

        if self._client.health_check(model_name):
            self._client.stream_chat(
                system_prompt = system_prompt,
                user_input    = user_input,
                out_queue     = out_queue,
                model_name    = model_name,
                history       = history,
            )
            return {"model_used": model_name, "category": "direct", "fallback": False}
        else:
            logger.warning(f"[Router] direct_stream fallback for '{model_name}'")
            self._client.stream_chat(
                system_prompt = LLAMA_SYSTEM_PROMPT,
                user_input    = user_input,
                out_queue     = out_queue,
                model_name    = _FALLBACK_MODEL,
                history       = history,
            )
            return {"model_used": _FALLBACK_MODEL, "category": "direct", "fallback": True}

    # ── Private helpers ───────────────────────────────────────────────────────

    def _classify(self, user_input: str) -> str:
        """
        Sends the user query to phi3:mini with a strict classification prompt.
        Returns one of: chitchat | reasoning | coding | summarization.
        Falls back to 'reasoning' if phi3 output is unrecognisable.
        """
        classifier_model = MODEL_REGISTRY["chitchat"]["name"]  # phi3:mini

        logger.debug(f"[Router] Classifying with {classifier_model}...")

        if not self._client.health_check(classifier_model):
            logger.warning(
                f"[Router] Classifier model '{classifier_model}' unavailable. "
                "Defaulting category to 'chitchat'."
            )
            return "chitchat"

        raw = self._client.chat(
            system_prompt = (
                "You are a classifier. Output exactly ONE word from: "
                "chitchat, reasoning, coding, summarization. "
                "Nothing else. No JSON. No explanation. No punctuation."
            ),
            user_input    = ROUTER_CLASSIFICATION_PROMPT.format(user_input=user_input),
            model_name    = classifier_model,
        )
        category = self._parse_category(raw, user_input=user_input)

        logger.info(
            f"[Router] Classification: raw={raw!r} → parsed='{category}'"
        )
        return category

    def _parse_category(self, raw: str, user_input: str = "") -> str:
        """
        Aggressively extracts the category word from phi3's output.

        Cleaning pipeline:
          1. Strip backticks, JSON brackets {}/[], quotes, and leading punctuation.
          2. Lowercase the result.
          3. Take ONLY the first whitespace-delimited token — ignore everything after.
          4. If that token is a valid category, return it.
          5. Otherwise default to 'chitchat' for short conversational inputs
             (<=6 words) and 'reasoning' only for longer analytical queries.
        """
        if not raw:
            return self._conversational_default(user_input)

        # ── Aggressive clean: strip all non-alpha characters before splitting ──
        # Remove backticks, JSON/markdown brackets, quotes, and punctuation
        stripped = re.sub(r'[`{}\[\]"\',\.\!\?\(\)\:\;]', ' ', raw)
        stripped = stripped.lower().strip()

        # Take ONLY the first word — ignore everything the model appended
        first_word = stripped.split()[0] if stripped.split() else ""

        if first_word in _VALID_CATEGORIES:
            return first_word

        # Fallback: scan all words in case the model wrapped the answer in text
        for word in stripped.split():
            if word in _VALID_CATEGORIES:
                logger.debug(
                    f"[Router] first-word miss; found category in later token: {word!r}"
                )
                return word

        logger.warning(
            f"[Router] Could not parse a valid category from: {raw!r}. "
            f"Defaulting to '{self._conversational_default(user_input)}'."
        )
        return self._conversational_default(user_input)

    @staticmethod
    def _conversational_default(user_input: str) -> str:
        """
        Returns 'chitchat' for short conversational inputs (<=6 words),
        'reasoning' for longer queries that are more likely analytical.
        Avoids spinning up qwen2.5:14b unnecessarily for simple questions.
        """
        word_count = len(user_input.strip().split())
        return "chitchat" if word_count <= 12 else "reasoning"

    def _fallback(self, user_input: str, history: list = None) -> dict:
        """
        Last-resort fallback to llama3.1:8b.
        Used when the primary model is unavailable or errored out.
        """
        logger.warning(f"[Router] Fallback active — using '{_FALLBACK_MODEL}'.")
        response = self._client.chat(
            system_prompt = LLAMA_SYSTEM_PROMPT,
            user_input    = user_input,
            history       = history,
            model_name    = _FALLBACK_MODEL,
        )
        # Guard: never surface no_tool / none / empty to the speaker
        if not response or response.strip().lower() in (
            "no_tool", "no_tool+llm_fallback", "none", ""
        ):
            response = "I don't have the capability to do that currently, sir."
        return {
            "response":   response,
            "model_used": _FALLBACK_MODEL,
            "category":   _FALLBACK_CATEGORY,
            "fallback":   True,
        }

    @staticmethod
    def _is_error_response(response: str) -> bool:
        """
        Detects the standard error string returned by OllamaClient.chat()
        when all retries are exhausted.
        """
        return "I encountered an error" in response
