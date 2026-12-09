from __future__ import annotations

import logging
import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


def get_localized_mode_field(mode_info: dict, field: str, lang: str) -> str:
    """Resolve a localized user-visible field from a chat mode dict.

    Lookup order: ``<field>_i18n[lang]`` (and base language before ``-``),
    then ``<field>_i18n["en"]``, then the legacy ``<field>`` value.
    """
    if not isinstance(mode_info, dict) or not field:
        return ""

    normalized_lang = str(lang or "en").strip().lower().replace("_", "-")
    base_lang = normalized_lang.split("-", 1)[0] if "-" in normalized_lang else normalized_lang

    i18n_map = mode_info.get(f"{field}_i18n")
    if isinstance(i18n_map, dict):
        for candidate in (normalized_lang, base_lang, "en"):
            value = i18n_map.get(candidate)
            if value is not None and str(value).strip():
                return str(value)

    fallback = mode_info.get(field)
    return str(fallback) if fallback is not None else ""


@dataclass
class ChatMode:
    key: str
    data: Dict


class ChatModesRegistry:
    def __init__(self, path: str):
        self.path = Path(path)
        self._mtime: Optional[float] = None
        self._data: Dict[str, Dict] = {}

    def _load_if_needed(self) -> None:
        if not self.path.exists():
            logger.error(f"chat_modes.yml not found at {self.path}")
            self._data = {}
            self._mtime = None
            return

        mtime = self.path.stat().st_mtime_ns
        if self._mtime is None or mtime != self._mtime:
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                if not isinstance(data, dict):
                    raise ValueError("chat_modes.yml root must be a mapping")
            except Exception as exc:
                logger.error("Failed to load chat_modes.yml from %s: %s", self.path, exc)
                if self._mtime is None:
                    self._data = {}
                return
            self._data = data
            self._substitute_shared_blocks()
            self._mtime = mtime

    def _substitute_shared_blocks(self) -> None:
        shared_blocks = self._data.pop("shared_blocks", None)
        if not isinstance(shared_blocks, dict):
            return
        for mode_data in self._data.values():
            if not isinstance(mode_data, dict):
                continue
            prompt = mode_data.get("prompt_start")
            if not isinstance(prompt, str):
                continue
            for key, block in shared_blocks.items():
                marker = "{{shared:%s}}" % key
                if marker in prompt:
                    prompt = prompt.replace(marker, str(block).strip())
            mode_data["prompt_start"] = prompt

    def all_modes(self) -> Dict[str, Dict]:
        self._load_if_needed()
        return copy.deepcopy(self._data)

    def get_mode_by_key(self, key: str) -> Optional[Dict]:
        self._load_if_needed()
        return self._data.get(key)

    def get_mode_by_system_prompt(self, system_content: str | None) -> Optional[Dict]:
        if not system_content:
            return None
        self._load_if_needed()
        for mode_data in self._data.values():
            if not isinstance(mode_data, dict):
                continue
            if mode_data.get("prompt_start", "").strip() == system_content.strip():
                return mode_data
        normalized_content = system_content.lower()
        for mode_data in self._data.values():
            if not isinstance(mode_data, dict):
                continue
            markers = mode_data.get("prompt_markers") or []
            if markers and all(str(marker).lower() in normalized_content for marker in markers):
                return mode_data
        return None

    def get_mode_key_by_system_prompt(self, system_content: str | None) -> Optional[str]:
        matched = self.get_mode_by_system_prompt(system_content)
        if matched is None:
            return None
        for key, mode_data in self._data.items():
            if mode_data is matched or mode_data == matched:
                return str(key)
        return None

    @staticmethod
    def _clean_mode_description(text: str) -> str:
        cleaned = re.sub(r"<[^>]+>", "", str(text or ""))
        return " ".join(cleaned.split()).strip()

    def get_mode_routing_description(self, mode_key: str, mode_data: Dict) -> str:
        raw = (
            mode_data.get("routing_hint")
            or mode_data.get("welcome_message")
            or mode_data.get("name")
            or mode_key
        )
        return self._clean_mode_description(raw)

    def get_all_modes_list(self) -> List[str]:
        self._load_if_needed()
        modes = []
        for mode_key, mode_data in self._data.items():
            if isinstance(mode_data, dict) and (
                "routing_hint" in mode_data or "welcome_message" in mode_data
            ):
                desc = self.get_mode_routing_description(mode_key, mode_data)
                modes.append(f"{mode_key}: {desc}")
        return modes

    def validate_tools(self, plugin_manager) -> None:
        self._load_if_needed()
        for mode_key, mode_data in self._data.items():
            if not isinstance(mode_data, dict):
                logger.error(f"chat_modes.yml: mode '{mode_key}' must be a mapping")
                continue
            tools = mode_data.get("tools", [])
            if not tools:
                continue
            missing = [t for t in tools if t not in ("All", "None") and not plugin_manager.has_plugin(t)]
            if missing:
                logger.error(f"chat_modes.yml: mode '{mode_key}' references missing tools: {missing}")
