from types import SimpleNamespace

import pytest

from bot.chat_response_utils import (
    EMPTY_MODEL_RESPONSE_ERROR,
    StreamingThinkTagFilter,
    choice_message_text,
    finalize_chat_answer,
    first_choice_or_raise,
    format_usage_and_plugins_footer,
    leading_system_count,
    strip_pua_citation_markers,
)


# ---------------------------------------------------------------------------
# first_choice_or_raise
# ---------------------------------------------------------------------------


def test_first_choice_or_raise_returns_first_choice():
    c0 = SimpleNamespace(message=SimpleNamespace(content="first"))
    c1 = SimpleNamespace(message=SimpleNamespace(content="second"))
    response = SimpleNamespace(choices=[c0, c1])
    assert first_choice_or_raise(response) is c0


def test_first_choice_or_raise_raises_on_empty_choices():
    response = SimpleNamespace(choices=[])
    with pytest.raises(ValueError, match=EMPTY_MODEL_RESPONSE_ERROR):
        first_choice_or_raise(response)


def test_first_choice_or_raise_raises_on_none_response_or_none_choices():
    with pytest.raises(ValueError, match=EMPTY_MODEL_RESPONSE_ERROR):
        first_choice_or_raise(None)
    with pytest.raises(ValueError, match=EMPTY_MODEL_RESPONSE_ERROR):
        first_choice_or_raise(SimpleNamespace(choices=None))


def test_openai_helper_reexports_first_choice_or_raise():
    import bot.openai_helper as openai_helper_mod

    assert openai_helper_mod._first_choice_or_raise is first_choice_or_raise


# ---------------------------------------------------------------------------
# leading_system_count
# ---------------------------------------------------------------------------


def test_leading_system_count_empty_list():
    assert leading_system_count([]) == 0


def test_leading_system_count_no_system_messages():
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert leading_system_count(messages) == 0


def test_leading_system_count_all_leading_system():
    messages = [
        {"role": "system", "content": "a"},
        {"role": "system", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    assert leading_system_count(messages) == 2


def test_leading_system_count_stops_at_first_non_system():
    messages = [
        {"role": "system", "content": "a"},
        {"role": "user", "content": "b"},
        {"role": "system", "content": "c"},
    ]
    # A system message after a non-system message does not count.
    assert leading_system_count(messages) == 1


def test_leading_system_count_ignores_non_dict_entries_as_break():
    messages = [{"role": "system", "content": "a"}, "not-a-dict", {"role": "system", "content": "b"}]
    assert leading_system_count(messages) == 1


# ---------------------------------------------------------------------------
# finalize_chat_answer
# ---------------------------------------------------------------------------


class FakePluginManager:
    def get_plugin_source_name(self, function_name):
        return function_name.split(".", 1)[0]


class FakeHelper:
    def __init__(self, config):
        self.config = config
        self.plugin_manager = FakePluginManager()
        self.history_calls = []

    async def _add_to_history(self, chat_id, *, role, content, session_id=None):
        self.history_calls.append((chat_id, role, content, session_id))


def _config(**overrides):
    base = {
        "n_choices": 1,
        "bot_language": "en",
        "show_usage": False,
        "show_plugins_used": False,
    }
    base.update(overrides)
    return base


def _choice(content):
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None), finish_reason="stop")


def _usage(total, prompt=None, completion=None):
    return SimpleNamespace(total_tokens=total, prompt_tokens=prompt, completion_tokens=completion)


async def test_finalize_chat_answer_single_choice_no_usage_no_plugins():
    helper = FakeHelper(_config())
    response = SimpleNamespace(choices=[_choice("hello")], usage=_usage(5))

    answer, total_tokens = await finalize_chat_answer(helper, chat_id=1, response=response)

    assert answer == "hello"
    assert total_tokens == 5
    assert helper.history_calls == [(1, "assistant", "hello", None)]


async def test_finalize_chat_answer_multiple_choices_numbered():
    helper = FakeHelper(_config(n_choices=2))
    response = SimpleNamespace(choices=[_choice("first"), _choice("second")], usage=_usage(9))

    answer, total_tokens = await finalize_chat_answer(helper, chat_id=1, response=response, session_id="s1")

    assert "1⃣\nfirst" in answer
    assert "2⃣\nsecond" in answer
    assert total_tokens == 9
    # Only the first choice is written to history.
    assert helper.history_calls == [(1, "assistant", "first", "s1")]


async def test_finalize_chat_answer_show_usage_with_full_split():
    helper = FakeHelper(_config(show_usage=True))
    response = SimpleNamespace(choices=[_choice("hi")], usage=_usage(7, prompt=3, completion=4))

    answer, total_tokens = await finalize_chat_answer(helper, chat_id=1, response=response)

    assert total_tokens == 7
    assert "\U0001f4b0 7 tokens" in answer
    assert "3 prompt" in answer
    assert "4 completion" in answer


async def test_finalize_chat_answer_show_usage_without_matching_split_omits_parens():
    helper = FakeHelper(_config(show_usage=True))
    token_accumulator = [3, 4]  # total (7) != usage_tokens (5) -> parenthetical omitted
    response = SimpleNamespace(choices=[_choice("hi")], usage=_usage(5, prompt=2, completion=3))

    answer, total_tokens = await finalize_chat_answer(
        helper, chat_id=1, response=response, token_accumulator=token_accumulator,
    )

    assert total_tokens == 7
    assert "\U0001f4b0 7 tokens" in answer
    assert "prompt" not in answer


async def test_finalize_chat_answer_show_plugins_used_with_show_usage():
    helper = FakeHelper(_config(show_usage=True, show_plugins_used=True))
    response = SimpleNamespace(choices=[_choice("hi")], usage=_usage(5, prompt=2, completion=3))

    answer, total_tokens = await finalize_chat_answer(
        helper, chat_id=1, response=response, plugins_used=("web_search.search",),
    )

    assert "\U0001f50c web_search" in answer


async def test_finalize_chat_answer_show_plugins_used_without_show_usage():
    helper = FakeHelper(_config(show_usage=False, show_plugins_used=True))
    response = SimpleNamespace(choices=[_choice("hi")], usage=_usage(5))

    answer, total_tokens = await finalize_chat_answer(
        helper, chat_id=1, response=response, plugins_used=("web_search.search",),
    )

    assert answer.endswith("\U0001f50c web_search")


async def test_finalize_chat_answer_no_plugins_used_no_footer_when_show_usage_false():
    helper = FakeHelper(_config())
    response = SimpleNamespace(choices=[_choice("hi")], usage=_usage(5))

    answer, total_tokens = await finalize_chat_answer(helper, chat_id=1, response=response)

    assert answer == "hi"


# ---------------------------------------------------------------------------
# StreamingThinkTagFilter
# ---------------------------------------------------------------------------


def _run_filter(chunks: list[str], *, max_tag_len: int = 256) -> tuple[list[str], str]:
    flt = StreamingThinkTagFilter(max_tag_len=max_tag_len)
    emitted = [flt.feed(chunk) for chunk in chunks]
    tail = flt.flush()
    return emitted, "".join(emitted) + tail


def test_think_filter_normal_text_fast_path():
    emitted, full = _run_filter(["hello ", "world"])
    assert emitted == ["hello ", "world"]
    assert full == "hello world"


def test_think_filter_single_chunk_block():
    _, full = _run_filter(["<think>internal reasoning</think>final answer"])
    assert full == "final answer"


def test_think_filter_split_across_chunks():
    emitted, full = _run_filter(["pre ", "<thi", "nk>sec", "ret</th", "ink> post"])
    assert "secret" not in "".join(emitted)
    assert full == "pre  post"


def test_think_filter_single_char_streaming():
    text = "hi <think>secret thoughts</think>there"
    emitted, full = _run_filter(list(text))
    assert "secret" not in "".join(emitted)
    assert full == "hi there"


def test_think_filter_case_insensitive_and_attributes():
    _, full = _run_filter(['<THINK mode="deep" id=\'1\'>hidden</THINK >visible'])
    assert full == "visible"


def test_think_filter_multiple_blocks():
    _, full = _run_filter(["a<think>1</think>b<think>2</think>c"])
    assert full == "abc"


def test_think_filter_unclosed_think_discarded_on_flush():
    _, full = _run_filter(["visible", "<think>never closed", " still secret"])
    assert full == "visible"


def test_think_filter_stray_closing_tag_dropped():
    _, full = _run_filter(["hello</think> world"])
    assert full == "hello world"


def test_think_filter_split_stray_closing_tag_dropped():
    _, full = _run_filter(["hello</th", "ink> world"])
    assert full == "hello world"


def test_think_filter_angle_bracket_inside_think_block():
    _, full = _run_filter(["<think>a < b", "</think>ok"])
    assert full == "ok"


@pytest.mark.parametrize(
    "chunks, expected",
    [
        (["a < b"], "a < b"),
        (["<div>hello</div>"], "<div>hello</div>"),
        (["<thinking>keep</thinking>"], "<thinking>keep</thinking>"),
        (["<think", "ing>keep</think", "ing>"], "<thinking>keep</thinking>"),
        (["1 <"], "1 <"),
    ],
)
def test_think_filter_preserves_benign_angle_brackets(chunks, expected):
    _, full = _run_filter(chunks)
    assert full == expected


def test_think_filter_respects_max_tag_len():
    oversized = "<think " + ("x" * 40)
    _, full = _run_filter([oversized], max_tag_len=16)
    assert full == oversized


# ---------------------------------------------------------------------------
# PUA citation marker sanitization
# ---------------------------------------------------------------------------


def test_strip_pua_citation_markers_strips_blocks_and_stray_chars():
    raw = (
        "Summary [OpenAI](https://openai.com)"
        "\ue200cite\ue202turn272258search1\ue202turn272258search4\ue201"
        " and stray\ue202\ue20f end."
    )
    assert strip_pua_citation_markers(raw) == "Summary [OpenAI](https://openai.com) and stray end."


def test_strip_pua_citation_markers_strips_unclosed_citation_tail_and_bare_tokens():
    unclosed = "Вывод. \ue200cite\ue202turn699132view3\ue202turn699132view2"
    assert strip_pua_citation_markers(unclosed).strip() == "Вывод."

    bare = (
        "В приложении я отделил карту тем девятитомника от выводов по прочитанным главам и собственной программы. "
        "citeturn699132view3turn699132view2turn699132view1turn699132view0turn699132view4"
    )
    assert strip_pua_citation_markers(bare).strip() == (
        "В приложении я отделил карту тем девятитомника от выводов по прочитанным главам и собственной программы."
    )

    normal = "Please cite turn 3 in the game notation."
    assert strip_pua_citation_markers(normal) == normal


@pytest.mark.asyncio
async def test_deliver_to_user_and_direct_result_strip_citation_markers(tmp_path):
    from bot.agent_delivery import send_agent_response
    from bot.plugins.agent_tools import AgentToolsPlugin

    plugin = AgentToolsPlugin()
    plugin.storage_root = str(tmp_path)
    result = await plugin._deliver_to_user(
        helper=None,
        chat_id=123,
        user_id=456,
        text=(
            "Готово. \ue200cite\ue202turn699132view3\ue202turn699132view2\ue201 "
            "citeturn699132view1turn699132view0"
        ),
    )
    assert result["success"] is True
    assert result["direct_result"]["text"] == "Готово."

    sent_texts: list[str] = []

    class FakeBot:
        async def send_message(self, **kwargs):
            sent_texts.append(kwargs["text"])
            return SimpleNamespace(message_id=1)

    await send_agent_response(
        FakeBot(),
        chat_id=123,
        response={
            "direct_result": {
                "kind": "final",
                "text": "Ответ. citeturn699132view3turn699132view2",
                "artifacts": [],
            }
        },
        config={"telegram_rich_messages_enabled": False},
    )
    assert sent_texts == ["Ответ."]


def test_choice_message_text_strips_pua_citation_markers_and_preserves_markdown():
    choice = _choice(
        "Here is the answer "
        "\ue200cite\ue202turn272258search1\ue202turn272258search4\ue201 "
        "see [docs](https://example.com/docs)."
    )
    assert choice_message_text(choice) == "Here is the answer  see [docs](https://example.com/docs)."


def test_think_filter_strips_pua_citation_across_chunk_boundaries():
    chunks = [
        "Result ",
        "\ue200ci",
        "te\ue202turn272258",
        "search1",
        "\ue201 [link](https://example.com)",
    ]
    emitted, full = _run_filter(chunks)
    assert "turn272258" not in "".join(emitted)
    assert full == "Result  [link](https://example.com)"


def test_think_filter_strips_pua_citation_single_char_streaming():
    text = "Answer\ue200cite\ue202turn272258search1\ue201 done."
    emitted, full = _run_filter(list(text))
    assert "cite" not in "".join(emitted)
    assert full == "Answer done."


def test_think_filter_unclosed_pua_flushes_without_pua_chars():
    emitted, full = _run_filter(["Hello ", "\ue200trailing\ue202text"])
    assert emitted == ["Hello ", ""]
    assert full == "Hello trailingtext"
    assert not any("\ue200" <= ch <= "\ue20f" for ch in full)


def test_think_filter_unclosed_pua_respects_max_tag_len():
    oversized = "Hi \ue200" + ("a" * 30)
    emitted, full = _run_filter([oversized], max_tag_len=16)
    assert emitted == ["Hi " + ("a" * 30)]
    assert full == "Hi " + ("a" * 30)
    assert not any("\ue200" <= ch <= "\ue20f" for ch in full)


def test_think_filter_combines_think_blocks_and_pua_markers():
    chunks = [
        "<thi",
        "nk>secret \ue200cite\ue202turn1\ue201</think>",
        "Visible\ue200cite\ue202turn2",
        "search0\ue201!",
    ]
    _, full = _run_filter(chunks)
    assert full == "Visible!"


# ---------------------------------------------------------------------------
# format_usage_and_plugins_footer
# ---------------------------------------------------------------------------


def test_format_usage_and_plugins_footer_variants():
    assert format_usage_and_plugins_footer(
        show_usage=False,
        show_plugins_used=False,
        bot_language="en",
        total_tokens=10,
    ) == ""

    assert format_usage_and_plugins_footer(
        show_usage=True,
        show_plugins_used=False,
        bot_language="en",
        total_tokens=10,
    ) == "\n\n---\n\U0001f4b0 10 tokens"

    assert format_usage_and_plugins_footer(
        show_usage=True,
        show_plugins_used=False,
        bot_language="en",
        total_tokens=10,
        prompt_tokens=3,
        completion_tokens=7,
    ) == "\n\n---\n\U0001f4b0 10 tokens (3 prompt, 7 completion)"

    assert format_usage_and_plugins_footer(
        show_usage=True,
        show_plugins_used=True,
        bot_language="en",
        total_tokens="10",
        plugin_names=("web", "calc"),
    ) == "\n\n---\n\U0001f4b0 10 tokens\n\U0001f50c web, calc"

    assert format_usage_and_plugins_footer(
        show_usage=False,
        show_plugins_used=True,
        bot_language="en",
        total_tokens=10,
        plugin_names=("web",),
    ) == "\n\n---\n\U0001f50c web"

    assert format_usage_and_plugins_footer(
        show_usage=False,
        show_plugins_used=True,
        bot_language="en",
        total_tokens=10,
        plugin_names=(),
    ) == ""
