import logging
from typing import Dict, List
from urllib.parse import urlparse

from .ddg_web_search import _language_from_region
from .plugin import Plugin

logger = logging.getLogger(__name__)


class DDGImageSearchPlugin(Plugin):
    """
    Backward-compatible image search plugin backed by LLMGateway web search.
    """

    def get_source_name(self) -> str:
        return "LLMGateway Image Search"

    def get_spec(self) -> List[Dict]:
        return [{
            "name": "search_images",
            "description": (
                "Search for existing images on the web (real photos, gifs, memes). Use to find "
                "actual photographs of a person/place/thing or to retrieve an existing image."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "type": {
                        "type": "string",
                        "enum": ["photo", "gif"],
                        "description": "Type of image to return.",
                    },
                    "region": {
                        "type": "string",
                        "description": "Optional region/language hint, e.g. 'en' for English-language sources, 'ru' for Russian.",
                    }
                },
                "required": ["query"],
            },
        }]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        query = (kwargs.get('query') or '').strip()
        if not query:
            return {"error": "No query provided"}

        requested_type = kwargs.get('type') or 'photo'
        try:
            data = await helper.gateway_client.web_search(
                query,
                max_results=10,
                language=_language_from_region(kwargs.get("region", "ru-ru")),
                include_images=True,
            )
            first_url = None
            for result in data.get("data", []):
                for image in result.get("images", []):
                    image_url = image.get("url")
                    if not image_url:
                        continue
                    if first_url is None:
                        first_url = image_url
                    if requested_type == "gif":
                        if urlparse(image_url).path.lower().endswith(".gif"):
                            return {
                                'direct_result': {
                                    'kind': 'gif',
                                    'format': 'url',
                                    'value': image_url,
                                }
                            }
                    else:
                        return {
                            'direct_result': {
                                'kind': requested_type,
                                'format': 'url',
                                'value': image_url,
                            }
                        }

            if requested_type == "gif" and first_url:
                return {
                    'direct_result': {
                        'kind': 'photo',
                        'format': 'url',
                        'value': first_url,
                    }
                }

            return {"result": "No image results found"}
        except Exception as e:
            logger.exception("Image search failed")
            return {"error": f"Image search failed: {e}"}
