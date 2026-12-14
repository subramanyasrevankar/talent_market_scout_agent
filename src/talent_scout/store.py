"""Long-term user preference store backed by LangGraph InMemoryStore + JSON file."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Dict
from langgraph.store.memory import InMemoryStore

_STORE = InMemoryStore()
_NAMESPACE = ("talent_scout", "preferences")
def _default_prefs_path() -> pathlib.Path:
    return pathlib.Path(os.getenv("TALENT_SCOUT_PREFS_PATH", ".talent_scout/prefs.json"))


def get_store() -> InMemoryStore:
    """Return the shared LangGraph InMemoryStore instance."""
    return _STORE


def _read_file(path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_file(path: pathlib.Path, data: Dict[str, Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_preferences(
    user_id: str,
    store: InMemoryStore | None = None,
    prefs_path: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Load saved preferences (currency, country, remote) for user_id."""
    if not user_id:
        return {}
    path = prefs_path if prefs_path is not None else _default_prefs_path()
    s = store or _STORE
    item = s.get(_NAMESPACE, user_id)
    if item and isinstance(item.value, dict):
        return dict(item.value)
    file_data = _read_file(path).get(user_id)
    if isinstance(file_data, dict) and file_data:
        s.put(_NAMESPACE, user_id, dict(file_data))
        return dict(file_data)
    return {}


def save_preferences(
    user_id: str,
    prefs: Dict[str, Any],
    store: InMemoryStore | None = None,
    prefs_path: pathlib.Path | None = None,
) -> None:
    """Persist non-empty user preferences keyed by user_id."""
    if not user_id or not prefs:
        return
    path = prefs_path if prefs_path is not None else _default_prefs_path()
    s = store or _STORE
    existing = load_preferences(user_id, store=s, prefs_path=path)
    merged = {**existing, **{k: v for k, v in prefs.items() if v}}
    s.put(_NAMESPACE, user_id, merged)
    all_data = _read_file(path)
    all_data[user_id] = merged
    _write_file(path, all_data)
