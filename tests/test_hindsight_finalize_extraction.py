from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bot.plugins.hindsight_memory import (
    AUTONOMOUS_EXTRACTION_ADDENDUM,
    HindsightError,
    HindsightMemoryPlugin,
    HINDSIGHT_EXTRACTOR_PROMPT,
)


def _build_plugin(**config_overrides) -> HindsightMemoryPlugin:
    plugin = HindsightMemoryPlugin()
    # Bring up an "active" plugin: client present + enabled.
    fake_openai = SimpleNamespace(
        config={'light_model': 'fake-light'},
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock())
            )
        ),
    )

    async def _chat_completion(**kwargs):
        return await fake_openai.client.chat.completions.create(**kwargs)

    fake_openai.chat_completion = _chat_completion
    plugin.initialize(
        openai=fake_openai,
        plugin_config={
            'hindsight_base_url': 'http://x',
            'hindsight_api_token': 't',
            **config_overrides,
        },
    )
    return plugin


class RecordingHindsightClient:
    enabled = True

    def __init__(self, *, fail_first_with_duplicate: bool = False):
        self.calls = []
        self.fail_first_with_duplicate = fail_first_with_duplicate

    async def retain_memories(self, bank_id, items, **kwargs):
        self.calls.append((bank_id, items, kwargs))
        if self.fail_first_with_duplicate and len(self.calls) == 1:
            raise HindsightError(
                "Hindsight request failed: 500 {\"detail\":\"Batch contains duplicate document_ids: "
                "['telegram-123-sess-1-final']. Each content item in a batch must have a unique "
                "document_id to avoid race conditions.\"}"
            )
        return {"success": True, "items_count": len(items)}


def test_session_transcript_skips_system_and_empty():
    plugin = _build_plugin()
    transcript = plugin._session_transcript_for_hindsight([
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "  spaces  "},
        {"role": "assistant", "content": "reply"},
    ])
    assert "ignored" not in transcript
    assert "user: hello" in transcript
    assert "user: spaces" in transcript
    assert "assistant: reply" in transcript


def test_session_transcript_serializes_list_content():
    plugin = _build_plugin()
    transcript = plugin._session_transcript_for_hindsight([
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA1234BBBB"}},
                {"type": "input_audio", "input_audio": {"data": "AUDIOBASE64", "format": "wav"}},
                {"type": "text", "text": "describe this chart"},
                "plain string item",
            ],
        },
    ])
    assert transcript == "user: describe this chart\nplain string item"
    assert "base64" not in transcript
    assert "AAAA1234BBBB" not in transcript
    assert "AUDIOBASE64" not in transcript

    # Image-only list yields empty transcript
    image_only = plugin._session_transcript_for_hindsight([
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA1234BBBB"}},
            ],
        },
    ])
    assert image_only == ""


def test_session_transcript_skips_tool_messages_and_assistant_only():
    plugin = _build_plugin()
    transcript = plugin._session_transcript_for_hindsight([
        {"role": "user", "content": "check server"},
        {"role": "tool", "content": "huge raw terminal output " * 500},
        {"role": "assistant", "content": "done"},
    ])
    assert "huge raw terminal output" not in transcript
    assert "user: check server" in transcript
    assert "assistant: done" in transcript

    # Assistant-only batch must yield empty transcript for non-autonomous turns
    assert plugin._session_transcript_for_hindsight([
        {"role": "assistant", "content": "standalone reply"},
    ]) == ""
    # Autonomous turns may still extract operational facts from assistant output
    assert "assistant: standalone reply" in plugin._session_transcript_for_hindsight(
        [{"role": "assistant", "content": "standalone reply"}],
        autonomous=True,
    )


def test_session_transcript_caps_message_and_total_length():
    plugin = _build_plugin()
    huge_messages = [
        {"role": "user", "content": f"msg-{i} " + ("x" * 6000)}
        for i in range(10)
    ]
    transcript = plugin._session_transcript_for_hindsight(huge_messages)
    assert len(transcript) <= 24000
    assert "... [truncated]" in transcript
    assert "msg-9 " in transcript  # newest message is preserved


def test_session_transcript_returns_empty_when_budget_drops_all_user_messages():
    plugin = _build_plugin()
    messages = [{"role": "user", "content": "early user fact"}] + [
        {"role": "assistant", "content": f"reply-{i} " + ("a" * 2000)}
        for i in range(20)
    ]
    assert plugin._session_transcript_for_hindsight(messages) == ""
    autonomous_transcript = plugin._session_transcript_for_hindsight(messages, autonomous=True)
    assert "reply-19 " in autonomous_transcript


def test_session_transcript_caps_assistant_tighter_than_user():
    plugin = _build_plugin()
    user_text = "u" * 3000
    assistant_text = "a" * 3000
    transcript = plugin._session_transcript_for_hindsight([
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ])
    user_line, assistant_line = transcript.split("\n\n")
    assert user_line == f"user: {user_text}"
    assert assistant_line.startswith("assistant: " + ("a" * 1500))
    assert assistant_line.endswith(" ... [truncated]")
    assert len(assistant_line) < len(user_line)

    # Autonomous assistant messages use the full HINDSIGHT_MAX_MESSAGE_CHARS cap
    auto_transcript = plugin._session_transcript_for_hindsight(
        [{"role": "assistant", "content": assistant_text}],
        autonomous=True,
    )
    assert auto_transcript == f"assistant: {assistant_text}"


def test_parse_memory_items_extracts_json_and_respects_limit():
    plugin = _build_plugin(hindsight_max_auto_save_items=2)
    raw = '{"items":[{"content":"a"},{"content":"b"},{"content":"c"}]}'
    items = plugin._parse_hindsight_memory_items(raw)
    assert len(items) == 2
    assert items[0]["content"] == "a"


def test_parse_memory_items_drops_sensitive():
    plugin = _build_plugin()
    raw = '{"items":[{"content":"api key abc"},{"content":"clean fact"}]}'
    items = plugin._parse_hindsight_memory_items(raw)
    assert len(items) == 1
    assert items[0]["content"] == "clean fact"


def test_parse_memory_items_returns_empty_on_bad_json():
    plugin = _build_plugin()
    assert plugin._parse_hindsight_memory_items("not json") == []
    assert plugin._parse_hindsight_memory_items("") == []


def test_looks_sensitive_memory_flags_markers():
    plugin = _build_plugin()
    for s in ["My password is x", "Bearer abc", "Содержит пароль", "sk-12345", "AI-SERV-..."]:
        assert plugin._looks_sensitive_memory(s), f"should flag: {s}"
    assert not plugin._looks_sensitive_memory("clean fact about user")


async def test_extract_calls_openai_client_with_extractor_prompt():
    plugin = _build_plugin()
    plugin.openai.client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"items":[{"content":"keep me"}]}'))],
    ))
    items = await plugin._extract_hindsight_memory_items("user: hi\nassistant: hi")
    assert items == [{"content": "keep me", "context": ""}]
    call = plugin.openai.client.chat.completions.create.call_args
    assert call.kwargs["model"] == "fake-light"
    assert call.kwargs["messages"][0]["content"] == HINDSIGHT_EXTRACTOR_PROMPT


async def test_extract_hindsight_memory_items_mixes_in_autonomous_addendum():
    plugin = _build_plugin()
    plugin.openai.client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"items":[]}'))],
    ))
    await plugin._extract_hindsight_memory_items("user: hi", autonomous=True)
    call = plugin.openai.client.chat.completions.create.call_args
    content = call.kwargs["messages"][0]["content"]
    assert content.startswith(HINDSIGHT_EXTRACTOR_PROMPT)
    assert AUTONOMOUS_EXTRACTION_ADDENDUM in content


async def test_extract_hindsight_memory_items_default_omits_addendum():
    plugin = _build_plugin()
    plugin.openai.client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"items":[]}'))],
    ))
    await plugin._extract_hindsight_memory_items("user: hi")
    call = plugin.openai.client.chat.completions.create.call_args
    assert call.kwargs["messages"][0]["content"] == HINDSIGHT_EXTRACTOR_PROMPT


async def test_finalize_session_memory_happy_path():
    plugin = _build_plugin()
    plugin._extract_hindsight_memory_items = AsyncMock(
        return_value=[{"content": "fact a", "context": ""}]
    )
    plugin._retain_hindsight_items = AsyncMock()
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    saved = await plugin.finalize_session_memory(123, "sess-1", messages)
    assert saved == 1
    plugin._retain_hindsight_items.assert_awaited_once()


async def test_finalize_session_memory_propagates_autonomous_flag():
    plugin = _build_plugin()
    plugin._extract_hindsight_memory_items = AsyncMock(return_value=[])
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]

    await plugin.finalize_session_memory(123, "sess-1", messages, autonomous=True)

    plugin._extract_hindsight_memory_items.assert_awaited_once()
    assert plugin._extract_hindsight_memory_items.call_args.kwargs["autonomous"] is True


async def test_finalize_session_memory_uses_unique_document_ids_for_batch_items():
    plugin = _build_plugin()
    plugin.client = RecordingHindsightClient()
    plugin._extract_hindsight_memory_items = AsyncMock(
        return_value=[
            {"content": "fact a", "context": ""},
            {"content": "fact b", "context": ""},
        ]
    )
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]

    saved = await plugin.finalize_session_memory(123, "sess-1", messages)

    assert saved == 2
    retained_items = plugin.client.calls[0][1]
    assert [item["document_id"] for item in retained_items] == [
        "telegram-123-sess-1-final-1",
        "telegram-123-sess-1-final-2",
    ]
    assert {item["metadata"]["session_id"] for item in retained_items} == {"sess-1"}


async def test_finalize_session_memory_retries_duplicate_document_ids_with_new_session_id():
    plugin = _build_plugin()
    plugin.client = RecordingHindsightClient(fail_first_with_duplicate=True)
    plugin._extract_hindsight_memory_items = AsyncMock(
        return_value=[
            {"content": "fact a", "context": ""},
            {"content": "fact b", "context": ""},
        ]
    )
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]

    saved = await plugin.finalize_session_memory(123, "sess-1", messages, raise_on_error=True)

    assert saved == 2
    assert len(plugin.client.calls) == 2
    retained_items = plugin.client.calls[1][1]
    retry_session_ids = {item["metadata"]["session_id"] for item in retained_items}
    assert len(retry_session_ids) == 1
    retry_session_id = retry_session_ids.pop()
    assert retry_session_id.startswith("sess-1-")
    assert retry_session_id != "sess-1"
    assert [item["document_id"] for item in retained_items] == [
        f"telegram-123-{retry_session_id}-final-1",
        f"telegram-123-{retry_session_id}-final-2",
    ]


async def test_finalize_session_memory_returns_zero_when_inactive():
    plugin = HindsightMemoryPlugin()
    plugin.initialize(plugin_config={})  # no creds → inactive
    messages = [{"role": "user", "content": "x"}]
    assert await plugin.finalize_session_memory(1, "s", messages) == 0


async def test_finalize_session_memory_returns_zero_for_empty_session_id():
    plugin = _build_plugin()
    assert await plugin.finalize_session_memory(1, "", [{"role": "user", "content": "x"}]) == 0
    assert await plugin.finalize_session_memory(1, None, [{"role": "user", "content": "x"}]) == 0


async def test_finalize_session_memory_swallows_exception_by_default():
    plugin = _build_plugin()
    plugin._extract_hindsight_memory_items = AsyncMock(side_effect=RuntimeError("boom"))
    saved = await plugin.finalize_session_memory(1, "s", [{"role": "user", "content": "x"}])
    assert saved == 0


async def test_finalize_session_memory_raises_when_raise_on_error_true():
    plugin = _build_plugin()
    plugin._extract_hindsight_memory_items = AsyncMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        await plugin.finalize_session_memory(
            1, "s", [{"role": "user", "content": "x"}], raise_on_error=True,
        )
