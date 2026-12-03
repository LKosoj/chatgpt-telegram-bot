import asyncio
import os
from typing import Dict, List

import wolframalpha

from .plugin import Plugin


class WolframAlphaPlugin(Plugin):
    """
    A plugin to answer questions using WolframAlpha.
    """

    returns_untrusted_content = True
    DEFAULT_TIMEOUT = 15.0

    def __init__(self):
        self.app_id = os.getenv('WOLFRAM_APP_ID')
        self._client = wolframalpha.Client(self.app_id) if self.app_id else None

    def get_source_name(self) -> str:
        return "WolframAlpha"

    def get_spec(self) -> List[Dict]:
        if not self.app_id:
            return []
        return [{
            "name": "answer_with_wolfram_alpha",
            "description": (
                "Wolfram Alpha computational engine. Use for: math (derivatives, integrals, "
                "equation solving, symbolic algebra), unit conversions, physics/chemistry/engineering "
                "computations, and authoritative scientific facts (constants, properties, well-known "
                "dates). One-shot computational queries that have a single closed-form answer. "
                "No code execution, no data files. "
                "Query MUST be in English. Do NOT use for current news, opinion, or local info."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query, in English (translate if necessary)."}
                },
                "required": ["query"]
            }
        }]

    async def execute(self, function_name, helper, **kwargs) -> Dict:
        if function_name != "answer_with_wolfram_alpha":
            return {"error": f"Unknown function: {function_name}"}

        if not self.app_id or self._client is None:
            return {"error": "WOLFRAM_APP_ID is not configured"}

        query = str(kwargs.get("query") or "").strip()
        if not query:
            return {"error": "Query must not be empty"}

        try:
            res = await asyncio.wait_for(
                asyncio.to_thread(self._client.query, query),
                timeout=self.DEFAULT_TIMEOUT,
            )
            assumption = next(res.pods).text
            answer = next(res.results).text
        except (asyncio.TimeoutError, TimeoutError):
            return {"error": "Wolfram Alpha request timed out"}
        except StopIteration:
            return {"error": "Wolfram Alpha wasn't able to answer it"}
        except Exception as e:
            message = str(e)
            if self.app_id:
                message = message.replace(self.app_id, "[REDACTED]")
            return {"error": f"Wolfram Alpha request failed: {message}"}

        if answer is None or answer == "":
            return {'answer': 'No good Wolfram Alpha Result was found'}
        return {'assumption': assumption, 'answer': answer}

