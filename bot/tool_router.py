from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Mapping, Sequence

from .model_constants import LLMGATEWAY_DECISIONS_MODEL


logger = logging.getLogger(__name__)

ENABLE_DOMAIN_TOOL_NAME = "enable_tool_domain"
DEFAULT_TOOL_ROUTER_THRESHOLD = 0.35
DEFAULT_TOOL_ROUTER_MIN_PLUGINS = 15


@dataclass(frozen=True)
class ToolDomain:
    id: str
    description: str
    plugins: tuple[str, ...]
    instruction: str


TOOL_DOMAINS: dict[str, ToolDomain] = {
    "web": ToolDomain(
        id="web",
        description="Internet search, reading web pages, screenshots, YouTube transcripts/audio, IP lookup",
        plugins=(
            "ddg_web_search",
            "google_web_search",
            "jina_web_search",
            "web_research",
            "website_content",
            "webshot",
            "youtube_transcript",
            "youtube_audio_extractor",
            "iplocation",
        ),
        instruction=(
            "Does the user request need live web search, reading a URL/website, "
            "taking a webpage screenshot, YouTube video transcript/audio, or IP lookup?"
        ),
    ),
    "code_dev": ToolDomain(
        id="code_dev",
        description="Running code or terminal commands, GitHub repo analysis, diagrams, Wolfram math/science",
        plugins=(
            "terminal",
            "codeinterpreter",
            "github_analysis",
            "show_me_diagrams",
            "wolfram_alpha",
        ),
        instruction=(
            "Does the user request need executing code/shell commands, data calculation, "
            "GitHub repository analysis, generating diagrams, or Wolfram Alpha computation?"
        ),
    ),
    "docs_text": ToolDomain(
        id="docs_text",
        description="Documents/PDF Q&A, Russian legal database (pravo.gov.ru), translation, summarization, prompt optimization, language practice",
        plugins=(
            "text_document_qa",
            "ask_your_pdf",
            "pravo_gov_ru_api",
            "ddg_translate",
            "text_summarizer",
            "prompt_perfect",
            "language_learning",
            "conversation_analytics",
        ),
        instruction=(
            "Does the user request need PDF/document Q&A, Russian laws (pravo.gov.ru), "
            "translation, text summarization, prompt optimization, language practice, or conversation analytics?"
        ),
    ),
    "media": ToolDomain(
        id="media",
        description="Image generation/editing, image search, image-to-video, text-to-speech, emoji reactions",
        plugins=(
            "stable_diffusion",
            "ddg_image_search",
            "haiper_image_to_video",
            "auto_tts",
            "reaction",
        ),
        instruction=(
            "Does the user request need generating/editing/searching images, converting an image to video, "
            "text-to-speech audio, or sending an emoji reaction?"
        ),
    ),
    "memory_tasks": ToolDomain(
        id="memory_tasks",
        description="Reminders, tasks, scheduled cron jobs, long-term memory recall",
        plugins=(
            "reminders",
            "task_management",
            "agent_cron",
            "hindsight_memory",
        ),
        instruction=(
            "Does the user request need setting/listing reminders, managing tasks, "
            "creating recurring scheduled jobs, or explicitly recalling stored long-term memories?"
        ),
    ),
    "lifestyle": ToolDomain(
        id="lifestyle",
        description="Weather, crypto rates, VkusVill groceries, movies, Spotify music, recipes",
        plugins=(
            "weather",
            "crypto",
            "vkusvill",
            "movie_info",
            "spotify",
            "chief",
        ),
        instruction=(
            "Does the user request need weather forecasts, cryptocurrency prices, "
            "VkusVill grocery products/shops, movie info, Spotify music, or cooking recipes?"
        ),
    ),
    "agent_skills": ToolDomain(
        id="agent_skills",
        description="Local skills catalog/scripts, agent task planning/subagents, MCP server management",
        plugins=(
            "skills",
            "agent_tools",
            "mcp_server",
        ),
        instruction=(
            "Does the user request need invoking/installing local skills, multi-step agent planning/subagents, "
            "or managing external MCP servers?"
        ),
    ),
}

# Modes that depend on specific core plugins to function properly.
MODE_PINNED_PLUGINS: dict[str, tuple[str, ...]] = {
    "skills_agent": ("agent_tools", "skills"),
}

_ALL_MAPPED_PLUGINS: frozenset[str] = frozenset(
    plugin_name
    for domain in TOOL_DOMAINS.values()
    for plugin_name in domain.plugins
)


@dataclass
class ToolRoutingState:
    routed: bool
    active_plugins: list[str]
    full_allowed_plugins: list[str]
    enabled_domains: set[str] = field(default_factory=set)
    remaining_domains: dict[str, list[str]] = field(default_factory=dict)

    def enable_domains(self, requested_domains: Sequence[str]) -> dict[str, Any]:
        enabled_now: list[str] = []
        added_plugins: list[str] = []
        already_enabled: list[str] = []
        unknown_domains: list[str] = []

        active_set = set(self.active_plugins)
        for raw_name in requested_domains:
            domain_id = str(raw_name).strip()
            if not domain_id:
                continue
            if domain_id in self.remaining_domains:
                plugins_to_add = self.remaining_domains.pop(domain_id)
                self.enabled_domains.add(domain_id)
                enabled_now.append(domain_id)
                for plugin_name in plugins_to_add:
                    if plugin_name not in active_set:
                        self.active_plugins.append(plugin_name)
                        active_set.add(plugin_name)
                        added_plugins.append(plugin_name)
            elif domain_id in self.enabled_domains:
                already_enabled.append(domain_id)
            else:
                unknown_domains.append(domain_id)

        return {
            "enabled_domains": enabled_now,
            "added_plugins": added_plugins,
            "already_enabled": already_enabled,
            "unknown_domains": unknown_domains,
            "remaining_domains": sorted(self.remaining_domains.keys()),
            "message": (
                "Requested tool domains are now enabled and available on your next step."
                if enabled_now
                else "No new tool domains were enabled."
            ),
        }


def build_enable_domain_tool_spec(routing: ToolRoutingState | None) -> dict[str, Any] | None:
    if routing is None or not routing.routed or not routing.remaining_domains:
        return None

    remaining_ids = sorted(routing.remaining_domains.keys())
    legend_parts = []
    for domain_id in remaining_ids:
        domain = TOOL_DOMAINS.get(domain_id)
        if domain is not None:
            legend_parts.append(f"{domain_id}: {domain.description}")
        else:
            legend_parts.append(domain_id)

    description = (
        "Load additional tool domains for the current turn if needed. "
        "Available domains: " + "; ".join(legend_parts) + "."
    )
    return {
        "type": "function",
        "function": {
            "name": ENABLE_DOMAIN_TOOL_NAME,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "domains": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": remaining_ids,
                        },
                        "minItems": 1,
                        "description": "One or more tool domain IDs to enable for the next step.",
                    }
                },
                "required": ["domains"],
                "additionalProperties": False,
            },
        },
    }


def append_enable_domain_tool(
    tools: list[dict[str, Any]] | None,
    routing: ToolRoutingState | None,
) -> list[dict[str, Any]]:
    result = list(tools) if tools else []
    meta_spec = build_enable_domain_tool_spec(routing)
    if meta_spec is not None:
        result.append(meta_spec)
    return result


def _message_text_preview(content: Any, *, max_chars: int = 500) -> str:
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        parts: list[str] = []
        has_image = False
        for item in content:
            if not isinstance(item, Mapping):
                continue
            item_type = item.get("type")
            if item_type == "text" and isinstance(item.get("text"), str):
                chunk = item["text"].strip()
                if chunk:
                    parts.append(chunk)
            elif item_type in ("image_url", "input_image"):
                has_image = True
        if has_image:
            parts.append("[image attached]")
        text = " ".join(parts).strip()
    else:
        text = ""
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def build_decision_state(
    messages: Sequence[Mapping[str, Any]] | None,
    *,
    max_messages: int = 4,
    max_chars: int = 1500,
) -> str:
    if not messages:
        return ""
    relevant: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        preview = _message_text_preview(msg.get("content"))
        if not preview:
            continue
        relevant.append(f"{role}: {preview}")

    if not relevant:
        return ""
    tail = relevant[-max_messages:]
    joined = "\n".join(tail)
    if len(joined) > max_chars:
        return joined[-max_chars:]
    return joined


def _extract_true_probability(answer: Any) -> float | None:
    if not isinstance(answer, Mapping):
        return None
    probs = answer.get("probabilities")
    if isinstance(probs, Mapping):
        for key in ("true", True):
            if key in probs:
                try:
                    return float(probs[key])
                except (TypeError, ValueError):
                    pass
    if isinstance(answer.get("noul"), bool):
        return 1.0 if answer["noul"] else 0.0
    return None


async def route_turn_tools(
    *,
    gateway_client: Any,
    full_allowed_plugins: Sequence[str],
    messages: Sequence[Mapping[str, Any]] | None,
    mode_key: str | None = None,
    enabled: bool = True,
    model: str | None = None,
    threshold: float = DEFAULT_TOOL_ROUTER_THRESHOLD,
    min_plugins: int = DEFAULT_TOOL_ROUTER_MIN_PLUGINS,
) -> ToolRoutingState:
    full_list = list(full_allowed_plugins)
    unrouted = ToolRoutingState(
        routed=False,
        active_plugins=list(full_list),
        full_allowed_plugins=list(full_list),
    )

    if not enabled or len(full_list) < min_plugins:
        return unrouted

    if gateway_client is None or not getattr(gateway_client, "base_url", ""):
        return unrouted
    if not hasattr(gateway_client, "decisions"):
        return unrouted

    full_set = set(full_list)
    pinned = [
        plugin_name
        for plugin_name in MODE_PINNED_PLUGINS.get(mode_key or "", ())
        if plugin_name in full_set
    ]
    pinned_set = set(pinned)

    # Candidate domains that have at least one non-pinned plugin in full_allowed_plugins.
    candidate_domains: dict[str, list[str]] = {}
    for domain_id, domain in TOOL_DOMAINS.items():
        domain_plugins = [
            p for p in domain.plugins if p in full_set and p not in pinned_set
        ]
        if domain_plugins:
            candidate_domains[domain_id] = domain_plugins

    if not candidate_domains:
        return unrouted

    state_text = build_decision_state(messages)
    if not state_text:
        return unrouted

    questions = {
        domain_id: {
            "type": "noul",
            "instructions": TOOL_DOMAINS[domain_id].instruction,
            "criteria": {
                "true": f"Needs tools from domain '{domain_id}' ({TOOL_DOMAINS[domain_id].description}).",
                "false": f"Does not need tools from domain '{domain_id}'.",
            },
        }
        for domain_id in candidate_domains
    }

    try:
        response = await gateway_client.decisions(
            state_text,
            questions,
            model=(model or "").strip() or LLMGATEWAY_DECISIONS_MODEL,
        )
    except Exception as exc:
        logger.warning(
            "Tool router decisions call failed; falling back to full allowed plugins error=%s",
            type(exc).__name__,
        )
        return unrouted

    answers = response.get("answers") if isinstance(response, Mapping) else None
    if not isinstance(answers, Mapping):
        logger.warning("Tool router received invalid decisions response; falling back to full allowed plugins")
        return unrouted

    selected_domains: set[str] = set()
    for domain_id in candidate_domains:
        prob = _extract_true_probability(answers.get(domain_id))
        if prob is not None and prob >= threshold:
            selected_domains.add(domain_id)

    active_plugins: list[str] = []
    active_set: set[str] = set()
    for plugin_name in pinned:
        if plugin_name not in active_set:
            active_plugins.append(plugin_name)
            active_set.add(plugin_name)

    for domain_id in selected_domains:
        for plugin_name in candidate_domains[domain_id]:
            if plugin_name not in active_set:
                active_plugins.append(plugin_name)
                active_set.add(plugin_name)

    # Preserve any unmapped/custom plugins so we never silently break unknown plugins.
    for plugin_name in full_list:
        if plugin_name not in _ALL_MAPPED_PLUGINS and plugin_name not in active_set:
            active_plugins.append(plugin_name)
            active_set.add(plugin_name)

    remaining_domains = {
        domain_id: plugins
        for domain_id, plugins in candidate_domains.items()
        if domain_id not in selected_domains
    }

    usage = response.get("usage") if isinstance(response, Mapping) else None
    cost_rub = usage.get("cost_rub") if isinstance(usage, Mapping) else None
    logger.info(
        "Tool router routed mode=%s domains=%s active_plugins=%d/%d cost_rub=%s",
        mode_key or "default",
        sorted(selected_domains),
        len(active_plugins),
        len(full_list),
        cost_rub,
    )

    return ToolRoutingState(
        routed=True,
        active_plugins=active_plugins,
        full_allowed_plugins=full_list,
        enabled_domains=selected_domains,
        remaining_domains=remaining_domains,
    )


async def route_chat_mode_via_decisions(
    *,
    gateway_client: Any,
    query: str,
    modes_criteria: Mapping[str, str],
    instructions: str,
    enabled: bool = True,
    model: str | None = None,
) -> str | None:
    if not enabled or not query or not query.strip() or not modes_criteria:
        return None
    if gateway_client is None or not getattr(gateway_client, "base_url", ""):
        return None
    if not hasattr(gateway_client, "decisions"):
        return None

    questions = {
        "chat_mode": {
            "type": "choice",
            "instructions": instructions,
            "criteria": dict(modes_criteria),
        }
    }
    try:
        response = await gateway_client.decisions(
            query.strip()[:1500],
            questions,
            model=(model or "").strip() or LLMGATEWAY_DECISIONS_MODEL,
        )
    except Exception as exc:
        logger.warning(
            "Chat mode decisions call failed; falling back to LLM mode router error=%s",
            type(exc).__name__,
        )
        return None

    answers = response.get("answers") if isinstance(response, Mapping) else None
    answer = answers.get("chat_mode") if isinstance(answers, Mapping) else None
    choice = answer.get("choice") if isinstance(answer, Mapping) else None
    if not isinstance(choice, str):
        return None
    mode_key = choice.strip().lower()
    if mode_key not in modes_criteria:
        logger.warning("Chat mode decisions returned unknown mode_key=%r", mode_key)
        return None

    usage = response.get("usage") if isinstance(response, Mapping) else None
    cost_rub = usage.get("cost_rub") if isinstance(usage, Mapping) else None
    confidence = answer.get("confidence") if isinstance(answer, Mapping) else None
    logger.info(
        "Chat mode decisions selected mode=%s confidence=%s cost_rub=%s",
        mode_key,
        confidence,
        cost_rub,
    )
    return mode_key
