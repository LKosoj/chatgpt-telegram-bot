import logging
from typing import Dict, List

from .plugin import Plugin

logger = logging.getLogger(__name__)


class WebsiteContentPlugin(Plugin):
    """
    A plugin to query text from a website through LLMGateway web_read.
    """

    returns_untrusted_content = True

    def get_source_name(self) -> str:
        return 'LLMGateway Web Read'

    def get_spec(self) -> List[Dict]:
        return [
            {
                'name': 'website_content',
                'description': (
                    'Fetch and clean the body text and title of a regular web page (article, blog, docs). '
                    'For a YouTube video URL returns the transcript text (no timestamps). '
                    'Use only when you already have a specific URL to a text/HTML page or a YouTube video.'
                ),
                'parameters': {
                    'type': 'object',
                    'properties': {'url': {'type': 'string', 'description': 'Page URL.'}},
                    'required': ['url'],
                },
            }
        ]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        try:
            url = (kwargs.get('url') or '').strip()
            if not url:
                return {'error': 'URL not provided'}

            data = await helper.gateway_client.web_read(url)
            return {
                'title': data.get('title') or data.get('url') or url,
                'summary': data.get('content', ''),
            }
        except Exception as e:
            logger.exception("Failed to read website content")
            return {'error': 'An unexpected error occurred: ' + str(e)}
