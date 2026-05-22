"""
utils/event_bus.py

PURPOSE:
  Lightweight publish-subscribe event bus for decoupled component communication.
  Components emit events without knowing who listens. Listeners subscribe without
  knowing who emits. No external dependencies — stdlib only.

USAGE:
  from utils.event_bus import event_bus

  # Subscribe (anywhere, at any time):
  def on_mode_changed(data):
      print(f"Mode changed to: {data['mode']}")

  event_bus.subscribe("auth.mode_changed", on_mode_changed)

  # Emit (from any component):
  event_bus.emit("auth.mode_changed", {"mode": "full_power", "speaker": "owner"})

EVENTS CURRENTLY USED:
  auth.mode_changed    — emitted by AuthManager when mode switches
  auth.session_expired — emitted when session timeout fires
  auth.enrolled        — emitted after successful voice enrollment
"""

import threading
from collections import defaultdict
from utils.logger import setup_logger

logger = setup_logger(__name__)


class EventBus:
    """
    Thread-safe publish-subscribe event bus.

    All listener callbacks are invoked synchronously on the emitting thread.
    For long-running listeners, wrap in a daemon thread inside the callback.
    """

    def __init__(self):
        self._listeners: dict[str, list[callable]] = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, event: str, callback: callable) -> None:
        """
        Register a callback for an event name.

        Args:
            event    : Event name string (e.g. "auth.mode_changed").
            callback : Callable that accepts a single dict payload argument.
        """
        with self._lock:
            self._listeners[event].append(callback)
        logger.debug(f"[EventBus] Subscribed to '{event}': {callback.__name__}")

    def unsubscribe(self, event: str, callback: callable) -> None:
        """Remove a previously registered callback."""
        with self._lock:
            self._listeners[event] = [
                cb for cb in self._listeners[event] if cb is not callback
            ]
        logger.debug(f"[EventBus] Unsubscribed from '{event}': {callback.__name__}")

    def emit(self, event: str, data: dict = None) -> None:
        """
        Emits an event to all registered listeners.

        Args:
            event : Event name string.
            data  : Payload dict passed to every listener. Defaults to {}.
        """
        payload = data or {}
        with self._lock:
            callbacks = list(self._listeners[event])

        if not callbacks:
            logger.debug(f"[EventBus] emit '{event}' — no listeners.")
            return

        logger.debug(f"[EventBus] emit '{event}' → {len(callbacks)} listener(s).")
        for cb in callbacks:
            try:
                cb(payload)
            except Exception as e:
                logger.error(
                    f"[EventBus] Listener '{cb.__name__}' raised on event '{event}': {e}"
                )

    def clear(self, event: str = None) -> None:
        """
        Removes all listeners for a specific event, or all events if event is None.
        Useful for testing.
        """
        with self._lock:
            if event:
                self._listeners.pop(event, None)
            else:
                self._listeners.clear()


# Global singleton — import and use directly:
# from utils.event_bus import event_bus
event_bus = EventBus()
