"""
memory/episodic_memory.py

PURPOSE:
  Long-term episodic memory backed by ChromaDB.
  Stores every conversation turn as an embedded episode.
  Supports semantic recall and background consolidation of old episodes.

PUBLIC API:
  em = EpisodicMemory()
  em.store_episode(user_input, response)
  results = em.recall_episodes(query, n=3)  → list[dict]
  em.consolidate(age_days=7, summarizer_fn=callable)
  em.clear_all()                            — deletes and recreates the ChromaDB collection
"""

import threading
import uuid
from datetime import datetime, timezone, timedelta
from typing import Callable

from config.settings import MEMORY_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)


class EpisodicMemory:
    """
    ChromaDB-backed episodic memory storing full conversation turns
    as embedded documents for semantic retrieval.

    ChromaDB is lazy-loaded in a background daemon thread so startup
    is never blocked.  All public methods fail silently if ChromaDB
    is not available.
    """

    def __init__(self):
        self._collection = None
        self._lock       = threading.Lock()
        self._ready      = threading.Event()
        threading.Thread(
            target = self._init_chroma,
            daemon = True,
            name   = "EpisodicChromaInit",
        ).start()

    def _init_chroma(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            from pathlib import Path

            db_path = MEMORY_CONFIG["chroma_db_path"]
            Path(db_path).mkdir(parents=True, exist_ok=True)

            client = chromadb.PersistentClient(
                path     = db_path,
                settings = ChromaSettings(anonymized_telemetry=False),
            )
            collection = client.get_or_create_collection(
                name     = MEMORY_CONFIG["collection_name"],
                metadata = {"hnsw:space": "cosine"},
            )
            with self._lock:
                self._collection = collection
            self._ready.set()
            logger.info(
                f"[EpisodicMemory] ChromaDB ready ✅ "
                f"(collection='{MEMORY_CONFIG['collection_name']}', "
                f"docs={collection.count()})"
            )
        except Exception as e:
            logger.error(f"[EpisodicMemory] ChromaDB init failed: {e}")
            self._ready.set()   # unblock callers even on failure

    # ── Public API ────────────────────────────────────────────────────────────

    def store_episode(self, user_input: str, response: str) -> None:
        """
        Embeds and stores a conversation turn as a single episode document.

        Document text = "User: <input>\nJarvis: <response>" for richer
        semantic retrieval (both sides of the conversation are embedded).

        Args:
            user_input : User's cleaned input.
            response   : Jarvis's full response.
        """
        if not self._ready.wait(timeout=8) or self._collection is None:
            logger.warning("[EpisodicMemory] store_episode: not ready — skipping.")
            return

        doc_text  = f"User: {user_input.strip()}\nJarvis: {response.strip()}"
        doc_id    = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            self._collection.upsert(
                documents  = [doc_text],
                ids        = [doc_id],
                metadatas  = [{"timestamp": timestamp, "type": "episode"}],
            )
            logger.debug(
                f"[EpisodicMemory] stored episode id={doc_id} "
                f"len={len(doc_text)}"
            )
        except Exception as e:
            logger.error(f"[EpisodicMemory] store_episode error: {e}")

    def recall_episodes(self, query: str, n: int = None) -> list[dict]:
        """
        Semantically searches stored episodes for context relevant to query.

        Args:
            query : The user's current input or agent task.
            n     : Max results. Defaults to MEMORY_CONFIG["episodic_recall_count"].

        Returns:
            List of dicts: [{"text": str, "timestamp": str}, ...]
            Empty list if nothing relevant found or ChromaDB unavailable.
        """
        if not query.strip():
            return []
        if not self._ready.wait(timeout=5) or self._collection is None:
            return []

        k = n or MEMORY_CONFIG.get("episodic_recall_count", 3)

        try:
            count = self._collection.count()
            if count == 0:
                return []

            results = self._collection.query(
                query_texts = [query],
                n_results   = min(k, count),
            )
            docs      = results.get("documents", [[]])[0]
            metas     = results.get("metadatas", [[]])[0]
            episodes  = []
            for doc, meta in zip(docs, metas):
                episodes.append({
                    "text":      doc,
                    "timestamp": meta.get("timestamp", ""),
                })
            logger.debug(
                f"[EpisodicMemory] recall_episodes: {len(episodes)} result(s) "
                f"for query={query[:60]!r}"
            )
            return episodes
        except Exception as e:
            logger.error(f"[EpisodicMemory] recall_episodes error: {e}")
            return []

    def consolidate(self, age_days: int, summarizer_fn: Callable[[str], str]) -> None:
        """
        Compresses episodes older than age_days into a single summary episode.

        Steps:
          1. Query all episodes (large n to get all).
          2. Filter those whose timestamp < now - age_days.
          3. If any found, call summarizer_fn(combined_text) → summary string.
          4. Store the summary as a new episode with type="consolidation".
          5. Delete the originals by ID.

        Args:
            age_days      : Episodes older than this are consolidated.
            summarizer_fn : callable(text: str) -> str  (uses llama3.1:8b).
        """
        if not self._ready.wait(timeout=10) or self._collection is None:
            logger.warning("[EpisodicMemory] consolidate: not ready — skipping.")
            return

        cutoff = datetime.now(timezone.utc) - timedelta(days=age_days)

        try:
            count = self._collection.count()
            if count == 0:
                logger.info("[EpisodicMemory] consolidate: collection empty — nothing to do.")
                return

            # Fetch all episodes (cap at 10 000 to avoid memory issues)
            results = self._collection.get(
                limit = min(count, 10_000),
                where = {"type": "episode"},   # only raw episodes, not prior summaries
            )
            docs   = results.get("documents", [])
            metas  = results.get("metadatas", [])
            ids    = results.get("ids", [])

            # Filter by age
            old_docs = []
            old_ids  = []
            for doc, meta, doc_id in zip(docs, metas, ids):
                ts_str = meta.get("timestamp", "")
                try:
                    ts = datetime.fromisoformat(ts_str)
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if ts < cutoff:
                        old_docs.append(doc)
                        old_ids.append(doc_id)
                except Exception:
                    pass   # skip unparseable timestamps

            if not old_docs:
                logger.info(
                    f"[EpisodicMemory] consolidate: no episodes older than "
                    f"{age_days} day(s) found."
                )
                return

            logger.info(
                f"[EpisodicMemory] consolidate: compressing {len(old_docs)} "
                f"episode(s) older than {age_days} day(s)."
            )

            combined = "\n\n".join(old_docs)
            summary  = summarizer_fn(combined)

            if summary and summary.strip():
                ts_now = datetime.now(timezone.utc).isoformat()
                self._collection.upsert(
                    documents = [summary.strip()],
                    ids       = [str(uuid.uuid4())],
                    metadatas = [{
                        "timestamp":    ts_now,
                        "type":         "consolidation",
                        "source_count": str(len(old_docs)),
                    }],
                )
                logger.info(
                    f"[EpisodicMemory] consolidate: stored summary "
                    f"({len(summary)} chars)."
                )

            # Delete originals
            self._collection.delete(ids=old_ids)
            logger.info(
                f"[EpisodicMemory] consolidate: deleted {len(old_ids)} "
                f"original episode(s)."
            )

        except Exception as e:
            logger.error(f"[EpisodicMemory] consolidate error: {e}")

    # ── Maintenance ───────────────────────────────────────────────────────────

    def clear_all(self) -> None:
        """
        Deletes the entire ChromaDB collection and recreates it empty.
        Intended for startup cleanup or manual reset — use with caution.
        """
        if not self._ready.wait(timeout=10) or self._collection is None:
            logger.warning("[EpisodicMemory] clear_all: ChromaDB not ready — skipping.")
            return
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            from pathlib import Path

            db_path         = MEMORY_CONFIG["chroma_db_path"]
            collection_name = MEMORY_CONFIG["collection_name"]

            client = chromadb.PersistentClient(
                path     = db_path,
                settings = ChromaSettings(anonymized_telemetry=False),
            )
            # Delete the existing collection
            try:
                client.delete_collection(name=collection_name)
                logger.info(f"[EpisodicMemory] clear_all: deleted collection '{collection_name}'.")
            except Exception:
                pass  # collection may not exist yet — that's fine

            # Recreate it fresh
            collection = client.get_or_create_collection(
                name     = collection_name,
                metadata = {"hnsw:space": "cosine"},
            )
            with self._lock:
                self._collection = collection
            logger.info(f"[EpisodicMemory] clear_all: collection '{collection_name}' recreated empty. ✅")
        except Exception as e:
            logger.error(f"[EpisodicMemory] clear_all error: {e}")
