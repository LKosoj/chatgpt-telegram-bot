import json
import logging
import math
from typing import Dict, List

from .plugin import Plugin
from ..model_utilities import ModelUtilities

logger = logging.getLogger(__name__)


class WebResearchPlugin(Plugin):
    """
    Web research plugin backed by LLMGateway research/deep-research.
    """

    returns_untrusted_content = True

    def get_source_name(self) -> str:
        return 'LLMGateway Web Research'

    def get_spec(self) -> List[Dict]:
        return [
            {
                'name': 'research_articles',
                'description': (
                    'In-depth research on a topic: pulls and synthesizes multiple web sources, '
                    'returns a long-form summary with citations. Use when the user asks to explain, '
                    'compare, summarize, or write an overview.'
                ),
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description': 'Research topic or query.'
                        },
                        'max_results_per_lang': {
                            'type': 'integer',
                            'description': 'Maximum number of results per language (regular-research mode only).',
                            'minimum': 1,
                            'maximum': 20,
                            'default': 10
                        },
                        'max_words': {
                            'type': 'integer',
                            'description': 'Target word count for the final report. Only used when the plugin selects deep-research mode (auto-chosen for broad multi-source topics).',
                            'minimum': 200,
                            'maximum': 8000,
                            'default': 2500
                        }
                    },
                    'required': ['query'],
                },
            }
        ]

    async def _choose_research_depth(self, helper, query: str) -> dict[str, str]:
        fallback = {"research_type": "research", "reason": "fallback"}
        try:
            timeout_seconds = float(helper.config.get('web_research_depth_timeout_seconds', 10.0))
        except (TypeError, ValueError):
            timeout_seconds = 10.0
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            timeout_seconds = 10.0
        content = await ModelUtilities(helper).classify_json(
            kind='web_research_depth',
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Оцени сложность web research запроса. Верни только JSON: "
                        "{\"research_type\":\"research\"|\"deep_research\",\"reason\":\"...\"}. "
                        "deep_research выбирай только если нужен длинный многошаговый отчет, "
                        "сравнение многих источников, due diligence или широкое исследование."
                    )
                },
                {"role": "user", "content": f"{query}\n\nВерни ответ строго в формате JSON."}
            ],
            timeout_seconds=timeout_seconds,
            temperature=0,
            max_tokens=1000,
        )
        if content is None:
            logger.warning("Web research depth classifier returned no content; falling back to regular research")
            return fallback

        decision = None
        stripped = content.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                decision = parsed
        except (TypeError, ValueError):
            pass

        if decision is None:
            decoder = json.JSONDecoder()
            first_dict = None
            idx = 0
            while idx < len(content):
                brace = content.find("{", idx)
                if brace == -1:
                    break
                try:
                    parsed, end = decoder.raw_decode(content, brace)
                except (TypeError, ValueError):
                    idx = brace + 1
                    continue
                if isinstance(parsed, dict):
                    if first_dict is None:
                        first_dict = parsed
                    if "research_type" in parsed:
                        decision = parsed
                        break
                idx = end
            if decision is None:
                decision = first_dict

        if decision is None:
            logger.warning("Web research depth classifier did not return valid JSON; falling back to regular research")
            return fallback
        research_type = decision.get("research_type")
        if research_type not in {"research", "deep_research"}:
            logger.warning(
                "Unsupported research_type from light model (%r); falling back to regular research",
                research_type,
            )
            return fallback
        return {
            "research_type": research_type,
            "reason": str(decision.get("reason") or ""),
        }

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        try:
            query = (kwargs.get('query') or '').strip()
            if not query:
                return {'error': 'Запрос не может быть пустым'}

            decision = await self._choose_research_depth(helper, query)
            logger.info(
                "LLMGateway research decision: type=%s reason=%s",
                decision["research_type"],
                decision["reason"],
            )

            language = (self.get_bot_language() or "").strip() or "ru"
            if decision["research_type"] == "deep_research":
                data = await helper.gateway_client.web_deep_research(
                    query,
                    max_words=int(kwargs.get("max_words", 2500)),
                    language=language,
                )
            else:
                data = await helper.gateway_client.web_research(
                    query,
                    max_results_per_lang=int(kwargs.get("max_results_per_lang", 10)),
                    output_language=language,
                )

            return {
                'result': {
                    'research_type': decision["research_type"],
                    'decision_reason': decision["reason"],
                    'output': data.get('output', ''),
                    'sources': data.get('sources', []),
                    'source_urls': data.get('source_urls', []),
                    'usage': data.get('usage', {}),
                }
            }

        except Exception as e:
            error_msg = f"Ошибка выполнения веб-исследования через LLMGateway: {str(e)}"
            logger.error(error_msg)
            return {'error': error_msg}
