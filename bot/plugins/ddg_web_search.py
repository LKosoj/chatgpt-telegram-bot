import logging
import re
from typing import Dict, List

from .plugin import Plugin

logger = logging.getLogger(__name__)


def _language_from_region(region: str) -> str:
    tokens = [tok for tok in re.split(r"[-_]", (region or "").strip().lower()) if tok]
    if tokens:
        if tokens[0] == "en":
            return "en"
        if tokens[0] == "ru":
            return "ru"
    if "en" in tokens:
        return "en"
    if "ru" in tokens:
        return "ru"
    return "ru"


class DDGWebSearchPlugin(Plugin):
    """
    Backward-compatible web search plugin backed by LLMGateway.
    """

    returns_untrusted_content = True

    def get_source_name(self) -> str:
        return "LLMGateway Web Search"

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "web_search",
            "description": (
                "Run a quick LLMGateway-backed web search for one concrete fact, recent news, or local/"
                "regional information, returning ranked snippets with title, URL, and excerpt. Call when "
                "the answer depends on fresh public information that the model is unlikely to know."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query phrased in natural language, the way the user would type it."
                    },
                    "region": {
                        "type": "string",
                        "description": (
                            "Optional language hint as a 2-letter code such as 'en' for English-language "
                            "sources or 'ru' for Russian; defaults to Russian."
                        ),
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of result snippets to return (1-20).",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 5
                    }
                },
                "required": ["query"],
            },
        }]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        try:
            query = (kwargs.get('query') or '').strip()
            if not query:
                return {"error": self.t("ddg_web_search_empty_query")}

            max_results = int(kwargs.get("max_results", 5))
            language = _language_from_region(kwargs.get("region", "ru-ru"))
            data = await helper.gateway_client.web_search(
                query,
                max_results=max_results,
                language=language,
            )

            results = data.get("data", [])
            if not results:
                return {"result": "No web search results found."}

            formatted_results = [
                {
                    "snippet": item.get("snippet", ""),
                    "title": item.get("title", ""),
                    "link": item.get("url", item.get("link", "")),
                }
                for item in results
            ]
            logger.info("LLMGateway search returned %s results", len(formatted_results))
            return {"result": formatted_results}

        except Exception as e:
            error_msg = f"Ошибка выполнения поиска через LLMGateway: {str(e)}"
            logger.error(error_msg)
            return {"error": error_msg}
