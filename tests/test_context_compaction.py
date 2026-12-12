from __future__ import annotations

import base64
import io
import logging

import pytest
from PIL import Image

from bot.context_compaction import (
    COMPACTED_TOOL_OUTPUT_PREFIX,
    DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS,
    DEFAULT_TOOL_LOOP_COMPACT_MIN_CHARS,
    DEFAULT_TOOL_LOOP_COMPACT_PREVIEW_CHARS,
    DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS,
    PRIOR_SUMMARY_PREFIX,
    SUMMARY_WINDOW_PROMPT,
    _has_meaningful_text,
    cap_text_with_notice,
    check_request_budget,
    compact_old_tool_outputs,
    count_conversational_messages,
    count_messages_tokens,
    count_vision_tokens,
    deterministic_summary_text,
    encoding_for_model_or_default,
    is_conversational_message,
    safe_cut_index,
    serialize_messages_for_summary,
    trim_conversation_with_deterministic_summary,
)


def _make_png_bytes(width: int = 100, height: int = 100) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_constants_are_non_empty():
    assert isinstance(SUMMARY_WINDOW_PROMPT, str) and len(SUMMARY_WINDOW_PROMPT) > 50
    assert PRIOR_SUMMARY_PREFIX == "[prior_summary]: "


def test_safe_cut_index_basic_and_bounds():
    assert safe_cut_index([], 0) == 0
    assert safe_cut_index([{"role": "user", "content": "hi"}], 0) == 0
    assert safe_cut_index([{"role": "user", "content": "hi"}], 1) == 1
    assert safe_cut_index([{"role": "user", "content": "hi"}], -1) == 0
    assert safe_cut_index([{"role": "user", "content": "hi"}], 5) == 0

    msgs = [{"role": "user", "content": f"m{i}"} for i in range(6)]
    assert safe_cut_index(msgs, 3) == 3


def test_safe_cut_index_keeps_tool_call_and_result_together():
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "search"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "res"},
        {"role": "assistant", "content": "done"},
    ]
    # Cutting right after assistant tool_calls (index 2) walks forward past tool reply
    assert safe_cut_index(msgs, 2) == 3


def test_safe_cut_index_bails_on_unclosed_tool_call():
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "search"}}],
        },
        {"role": "user", "content": "interrupted"},
    ]
    assert safe_cut_index(msgs, 2) == 0


def test_serialize_messages_for_summary_handles_variants():
    msgs = [
        "not-a-dict",
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "x"}}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "weather"}}],
        },
        {"role": "tool", "name": "weather", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]
    rendered = serialize_messages_for_summary(msgs)
    assert rendered.splitlines() == [
        "user: hello",
        "assistant: [tool_call weather]",
        "[tool_result weather] sunny",
        "assistant: It is sunny.",
    ]


@pytest.mark.parametrize(
    ("text", "max_chars", "tail_chars"),
    [
        ("short", 100, 10),
        ("x" * 200, 0, 10),
        ("x" * 200, -5, 10),
        ("x" * 200, 10, 5),
        ("a" * 80 + "b" * 80, 60, 15),
    ],
)
def test_cap_text_with_notice_respects_bound(text, max_chars, tail_chars):
    result = cap_text_with_notice(text, max_chars=max_chars, tail_chars=tail_chars)
    assert len(result) <= max(0, max_chars)
    if max_chars <= 0:
        assert result == ""
    elif len(text) <= max_chars:
        assert result == text


def test_deterministic_summary_text_truncates_with_head_and_tail():
    msgs = [
        {"role": "user", "content": "HEAD_MARKER " + ("x" * 100)},
        {"role": "assistant", "content": ("y" * 100) + " TAIL_MARKER"},
    ]
    summary = deterministic_summary_text(msgs, max_chars=90, tail_chars=20)
    assert len(summary) <= 90
    assert "HEAD_MARKER" in summary
    assert "TAIL_MARKER" in summary
    assert "truncated" in summary


def test_trim_conversation_with_deterministic_summary_merges_prior_and_respects_budget():
    conv = [
        {"role": "system", "content": "You are helpful."},
        {"role": "system", "content": f"{PRIOR_SUMMARY_PREFIX}old fact"},
        {"role": "user", "content": "m1"},
        {"role": "assistant", "content": "m2"},
        {"role": "user", "content": "m3"},
        {"role": "assistant", "content": "m4"},
    ]
    trimmed = trim_conversation_with_deterministic_summary(
        conv,
        max_history_size=2,
        max_chars=500,
        tail_chars=50,
    )
    assert trimmed[0] == {"role": "system", "content": "You are helpful."}
    assert trimmed[1]["role"] == "system"
    assert trimmed[1]["content"].startswith(PRIOR_SUMMARY_PREFIX)
    assert "old fact" in trimmed[1]["content"]
    assert "user: m1" in trimmed[1]["content"]
    assert "assistant: m2" in trimmed[1]["content"]
    assert trimmed[2:] == [
        {"role": "user", "content": "m3"},
        {"role": "assistant", "content": "m4"},
    ]

    # Token budget forces an additional cut down to the last message
    budgeted = trim_conversation_with_deterministic_summary(
        conv,
        max_history_size=4,
        max_chars=500,
        tail_chars=50,
        model="gpt-4o",
        token_budget=3,
        count_tokens_fn=lambda msgs, _model: len(msgs),
    )
    assert budgeted[-1] == {"role": "assistant", "content": "m4"}
    assert len(budgeted) == 3


def test_trim_conversation_disabled_summary_keeps_existing_prior_summary():
    conv = [
        {"role": "system", "content": "sys"},
        {"role": "system", "content": f"{PRIOR_SUMMARY_PREFIX}keep me"},
        {"role": "user", "content": "drop"},
        {"role": "assistant", "content": "stay"},
    ]
    trimmed = trim_conversation_with_deterministic_summary(
        conv,
        max_history_size=1,
        max_chars=0,
        tail_chars=0,
    )
    assert trimmed == [
        {"role": "system", "content": "sys"},
        {"role": "system", "content": f"{PRIOR_SUMMARY_PREFIX}keep me"},
        {"role": "assistant", "content": "stay"},
    ]


def test_encoding_and_check_request_budget():
    enc = encoding_for_model_or_default("unknown-custom-alias")
    assert len(enc.encode("hello")) >= 1

    msgs = [{"role": "user", "content": "hi"}]
    assert check_request_budget(msgs, None, "gpt-4o", 50, context_window=1000, token_count=100) == 50
    assert check_request_budget(msgs, None, "gpt-4o", 900, context_window=1000, token_count=100) == 850
    assert check_request_budget(msgs, None, "gpt-4o", None, context_window=1000, token_count=100) == 850

    with pytest.raises(ValueError, match="не помещаются"):
        check_request_budget(msgs, [{"description": "a " * 200}], "gpt-4o", 10, context_window=100, token_count=90)


def test_count_vision_tokens_details_and_error_logging(caplog):
    small_png = _make_png_bytes(100, 100)
    assert count_vision_tokens(small_png, detail="low") == 85
    assert count_vision_tokens(small_png, detail="high") == 85 + 170
    assert count_vision_tokens(small_png, detail="auto") == 85 + 170

    large_png = _make_png_bytes(1024, 1024)
    assert count_vision_tokens(large_png, detail="high") == 85 + 4 * 170

    custom_log = logging.getLogger("test.vision.custom")
    with caplog.at_level(logging.ERROR, logger="test.vision.custom"):
        with pytest.raises(ValueError, match="Unknown vision_detail"):
            count_vision_tokens(small_png, detail="ultra", log=custom_log)
    assert any("Error processing image for token counting" in rec.message for rec in caplog.records)


def test_count_messages_tokens_text_tool_calls_and_multimodal():
    png_b64 = base64.b64encode(_make_png_bytes(64, 64)).decode("ascii")
    messages = [
        {"role": "system", "name": "sys", "content": "Be concise."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{png_b64}"}},
                {"type": "custom_part", "payload": 42},
                "raw-part",
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "1", "function": {"name": "ping", "arguments": "{}"}}],
        },
    ]

    called = []

    def fake_vision(data: bytes) -> int:
        called.append(len(data))
        return 123

    total = count_messages_tokens(messages, "gpt-4o", count_vision_fn=fake_vision)
    assert len(called) == 1 and called[0] > 0
    assert total > 123


def test_count_conversational_messages_excludes_system_and_tool_steps():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Find weather"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "weather"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        {
            "role": "assistant",
            "content": "   ",
            "tool_calls": [{"id": "c2", "function": {"name": "forecast"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "20C"},
        {
            "role": "assistant",
            "content": "Checking details...",
            "tool_calls": [{"id": "c3", "function": {"name": "details"}}],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "clear"},
        {
            "role": "assistant",
            "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "  "}],
            "tool_calls": [{"id": "c4", "function": {"name": "img"}}],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Looking at chart"}],
            "tool_calls": [{"id": "c5", "function": {"name": "chart"}}],
        },
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "legacy_fn", "arguments": "{}"},
        },
        {"role": "function", "name": "legacy_fn", "content": "ok"},
        {
            "role": "assistant",
            "content": "Running legacy fn",
            "function_call": {"name": "legacy_fn", "arguments": "{}"},
        },
        {"role": "assistant", "content": "It is sunny and 20C."},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": "Thanks"}]},
        {"role": "developer", "content": "unknown role"},
        "not-a-dict",
        None,
    ]

    assert is_conversational_message({"role": "system", "content": "sys"}) is False
    assert is_conversational_message({"role": "tool", "content": "res"}) is False
    assert is_conversational_message({"role": "function", "content": "res"}) is False
    assert is_conversational_message({"role": "assistant", "content": ["  ", "note"], "tool_calls": [{"id": "1"}]}) is True
    assert is_conversational_message({"role": "assistant", "content": 123, "tool_calls": [{"id": "1"}]}) is True
    assert is_conversational_message("raw") is False

    # Counted:
    # 1. user "Find weather"
    # 2. assistant with tool_calls + "Checking details..."
    # 3. assistant with tool_calls + [{"type": "text", "text": "Looking at chart"}]
    # 4. assistant with function_call + "Running legacy fn"
    # 5. assistant "It is sunny and 20C."
    # 6. assistant "" (no tool_calls / function_call)
    # 7. user [{"type": "text", "text": "Thanks"}]
    assert count_conversational_messages(messages) == 7


def test_conversational_message_edge_cases():
    assert count_conversational_messages(None) == 0
    assert count_conversational_messages([]) == 0
    assert _has_meaningful_text({}) is False
    assert _has_meaningful_text(False) is False
    assert is_conversational_message(
        {"role": "assistant", "content": {}, "tool_calls": [{"id": "1"}]}
    ) is False
    assert is_conversational_message(
        {"role": "assistant", "content": False, "tool_calls": [{"id": "1"}]}
    ) is False
    assert is_conversational_message(
        {"role": "user", "content": "Function foo.bar returned: {\"ok\": true}"}
    ) is False
    assert is_conversational_message(
        {"role": "user", "content": "Regular user question about Function foo.bar"}
    ) is True


def test_compact_old_tool_outputs_noop_under_threshold():
    large = "A" * 2000
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "name": "t1", "content": large},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2"}]},
        {"role": "tool", "tool_call_id": "c2", "name": "t2", "content": large},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c3"}]},
        {"role": "tool", "tool_call_id": "c3", "name": "t3", "content": large},
    ]
    before = [dict(m) for m in messages]

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=500,
        keep_recent_rounds=2,
        count_tokens_fn=lambda msgs, model: 499,
    )

    assert (compacted, saved) == (0, 0)
    assert messages == before


def test_compact_old_tool_outputs_noop_within_keep_recent_rounds_without_counting():
    large = "B" * 3000
    messages = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": large},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2"}]},
        {"role": "tool", "tool_call_id": "c2", "content": large},
    ]
    called = False

    def _boom(msgs, model):
        nonlocal called
        called = True
        return 999_999

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=1,
        keep_recent_rounds=2,
        count_tokens_fn=_boom,
    )

    assert (compacted, saved) == (0, 0)
    assert called is False


def test_compact_old_tool_outputs_compacts_old_batch_preserves_recent_and_metadata():
    payload_1a = "FIRST_BATCH_A " + ("x" * 2000)
    payload_1b = "FIRST_BATCH_B " + ("y" * 2500)
    payload_2 = "RECENT_ROUND_2 " + ("z" * 2000)
    payload_3 = "RECENT_ROUND_3 " + ("w" * 2000)
    messages = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "do task"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1a"}, {"id": "c1b"}]},
        {"role": "tool", "tool_call_id": "c1a", "name": "search", "content": payload_1a},
        {"role": "tool", "tool_call_id": "c1b", "name": "fetch", "content": payload_1b},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2"}]},
        {"role": "tool", "tool_call_id": "c2", "name": "read", "content": payload_2},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c3"}]},
        {"role": "tool", "tool_call_id": "c3", "name": "check", "content": payload_3},
    ]

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=100,
        keep_recent_rounds=2,
        min_chars=DEFAULT_TOOL_LOOP_COMPACT_MIN_CHARS,
        preview_chars=DEFAULT_TOOL_LOOP_COMPACT_PREVIEW_CHARS,
        count_tokens_fn=lambda msgs, model: 500,
    )

    assert compacted == 2
    assert saved > 3000
    # System, user, assistant messages untouched
    assert messages[0] == {"role": "system", "content": "sys prompt"}
    assert messages[1] == {"role": "user", "content": "do task"}
    assert messages[2]["role"] == "assistant"
    # Parallel batch in round 1 both compacted, metadata preserved
    assert messages[3]["role"] == "tool"
    assert messages[3]["tool_call_id"] == "c1a"
    assert messages[3]["name"] == "search"
    assert messages[3]["content"].startswith(
        f"{COMPACTED_TOOL_OUTPUT_PREFIX} original ~{len(payload_1a)} chars]\nFIRST_BATCH_A "
    )
    assert messages[4]["role"] == "tool"
    assert messages[4]["tool_call_id"] == "c1b"
    assert messages[4]["name"] == "fetch"
    assert messages[4]["content"].startswith(
        f"{COMPACTED_TOOL_OUTPUT_PREFIX} original ~{len(payload_1b)} chars]\nFIRST_BATCH_B "
    )
    # Recent 2 rounds untouched
    assert messages[6]["content"] == payload_2
    assert messages[8]["content"] == payload_3


def test_compact_old_tool_outputs_handles_legacy_function_skips_small_and_already_compacted_and_is_idempotent():
    legacy_large = "LEGACY_FN " + ("a" * 2000)
    small_old = "small result"
    already_prefix = f"{COMPACTED_TOOL_OUTPUT_PREFIX} original ~5000 chars]\n" + ("p" * 1600)
    already_json = '{"result": "compacted_tool_result", "summary": "' + ("s" * 1600) + '"}'
    recent_large = "RECENT " + ("r" * 2000)

    messages = [
        {"role": "assistant", "content": "", "function_call": {"name": "legacy"}},
        {"role": "function", "name": "legacy", "content": legacy_large},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "small"}, {"id": "p"}, {"id": "j"}]},
        {"role": "tool", "tool_call_id": "small", "content": small_old},
        {"role": "tool", "tool_call_id": "p", "content": already_prefix},
        {"role": "tool", "tool_call_id": "j", "content": already_json},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "recent"}]},
        {"role": "tool", "tool_call_id": "recent", "content": recent_large},
    ]

    compacted_1, saved_1 = compact_old_tool_outputs(
        messages,
        threshold_tokens=50,
        keep_recent_rounds=1,
        count_tokens_fn=lambda msgs, model: 500,
    )

    assert compacted_1 == 1
    assert saved_1 > 1000
    assert messages[1]["role"] == "function"
    assert messages[1]["name"] == "legacy"
    assert messages[1]["content"].startswith(COMPACTED_TOOL_OUTPUT_PREFIX)
    # Small and already-compacted outputs skipped
    assert messages[3]["content"] == small_old
    assert messages[4]["content"] == already_prefix
    assert messages[5]["content"] == already_json
    # Recent round preserved
    assert messages[7]["content"] == recent_large

    # Second call is idempotent (no remaining candidates)
    snapshot = [dict(m) for m in messages]
    compacted_2, saved_2 = compact_old_tool_outputs(
        messages,
        threshold_tokens=50,
        keep_recent_rounds=1,
        count_tokens_fn=lambda msgs, model: 500,
    )
    assert (compacted_2, saved_2) == (0, 0)
    assert messages == snapshot


def test_compact_old_tool_outputs_disabled_when_threshold_non_positive():
    large = "Z" * 2500
    messages = [
        {"role": "tool", "tool_call_id": "c1", "content": large},
        {"role": "assistant", "content": "mid"},
        {"role": "tool", "tool_call_id": "c2", "content": large},
        {"role": "assistant", "content": "mid2"},
        {"role": "tool", "tool_call_id": "c3", "content": large},
    ]
    before = [dict(m) for m in messages]

    assert compact_old_tool_outputs(messages, threshold_tokens=0, keep_recent_rounds=1) == (0, 0)
    assert compact_old_tool_outputs(messages, threshold_tokens=-10, keep_recent_rounds=1) == (0, 0)
    assert messages == before
    assert DEFAULT_TOOL_LOOP_COMPACT_THRESHOLD_TOKENS == 28_000
    assert DEFAULT_TOOL_LOOP_COMPACT_KEEP_RECENT_ROUNDS == 2


def test_compact_old_tool_outputs_counts_only_uncompacted_candidates_not_already_compacted():
    # Already-compacted old outputs total far more than threshold_tokens, while
    # the single new candidate is below threshold_tokens. Compaction must NOT fire
    # (otherwise every subsequent round would thrash the prompt cache).
    already_compacted_1 = f"{COMPACTED_TOOL_OUTPUT_PREFIX} original ~5000 chars]\n" + ("p" * 400)
    already_compacted_2 = f"{COMPACTED_TOOL_OUTPUT_PREFIX} original ~6000 chars]\n" + ("q" * 400)
    new_candidate = "NEW_CANDIDATE " + ("n" * 1600)
    recent = "RECENT " + ("r" * 1600)

    messages = [
        {"role": "tool", "tool_call_id": "old1", "content": already_compacted_1},
        {"role": "assistant", "content": "step1"},
        {"role": "tool", "tool_call_id": "old2", "content": already_compacted_2},
        {"role": "assistant", "content": "step2"},
        {"role": "tool", "tool_call_id": "cand", "content": new_candidate},
        {"role": "assistant", "content": "step3"},
        {"role": "tool", "tool_call_id": "rec", "content": recent},
    ]
    counted_ids: list[str] = []

    def _count(msgs, model):
        counted_ids.extend(m.get("tool_call_id") for m in msgs)
        # Return 100 per message: 1 candidate -> 100 < 250, whereas all 3 old
        # messages would have been 300 >= 250.
        return 100 * len(msgs)

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=250,
        keep_recent_rounds=1,
        count_tokens_fn=_count,
    )

    assert (compacted, saved) == (0, 0)
    assert counted_ids == ["cand"]
    assert messages[4]["content"] == new_candidate


def test_compact_old_tool_outputs_keep_recent_rounds_zero_compacts_all_rounds():
    large_1 = "ROUND1 " + ("a" * 2000)
    large_2 = "ROUND2 " + ("b" * 2000)
    messages = [
        {"role": "tool", "tool_call_id": "c1", "content": large_1},
        {"role": "assistant", "content": "mid"},
        {"role": "tool", "tool_call_id": "c2", "content": large_2},
    ]

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=10,
        keep_recent_rounds=0,
        count_tokens_fn=lambda msgs, model: 500,
    )

    assert compacted == 2
    assert saved > 2000
    assert messages[0]["content"].startswith(COMPACTED_TOOL_OUTPUT_PREFIX)
    assert messages[2]["content"].startswith(COMPACTED_TOOL_OUTPUT_PREFIX)


def test_compact_old_tool_outputs_handles_non_dict_non_string_and_malformed_json():
    malformed_json = '{"result": "compacted_tool_result", ' + ("x" * 2000)
    recent = "RECENT " + ("r" * 2000)
    messages = [
        "non-dict-entry",
        None,
        {"role": "tool", "tool_call_id": "none_c", "content": None},
        {"role": "tool", "tool_call_id": "list_c", "content": [{"type": "text", "text": "a" * 2000}]},
        {"role": "tool", "tool_call_id": "bad_json", "content": malformed_json},
        {"role": "assistant", "content": "next"},
        {"role": "tool", "tool_call_id": "rec", "content": recent},
    ]

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=10,
        keep_recent_rounds=1,
        count_tokens_fn=lambda msgs, model: 500,
    )

    assert compacted == 1
    assert saved > 1000
    assert messages[0] == "non-dict-entry"
    assert messages[1] is None
    assert messages[2]["content"] is None
    assert isinstance(messages[3]["content"], list)
    assert messages[4]["content"].startswith(COMPACTED_TOOL_OUTPUT_PREFIX)
    assert messages[6]["content"] == recent


def test_compact_old_tool_outputs_accepts_custom_compact_content_fn():
    large = '{"ok": true, "path": "/tmp/a.txt", "blob": "' + ("x" * 2000) + '"}'
    recent = "RECENT " + ("r" * 2000)
    messages = [
        {"role": "tool", "tool_call_id": "c1", "name": "fs", "content": large},
        {"role": "assistant", "content": "next"},
        {"role": "tool", "tool_call_id": "c2", "name": "fs", "content": recent},
    ]

    compacted, saved = compact_old_tool_outputs(
        messages,
        threshold_tokens=10,
        keep_recent_rounds=1,
        count_tokens_fn=lambda msgs, model: 500,
        compact_content_fn=lambda msg: '{"result": "compacted_tool_result", "paths": ["/tmp/a.txt"]}',
    )

    assert compacted == 1
    assert saved > 1900
    assert messages[0]["content"] == '{"result": "compacted_tool_result", "paths": ["/tmp/a.txt"]}'
    assert messages[2]["content"] == recent

@pytest.mark.parametrize('content', ['before <|endoftext|> after', [{'type': 'text', 'text': '<|endoftext|>'}]])
def test_special_token_strings_are_counted_as_plain_text(content):
    messages = [{'role': 'user', 'content': content}, {'role': 'user', 'content': 'next turn'}]
    assert count_messages_tokens(messages, 'gpt-4o') > 0

def test_ordinary_text_token_count_is_unchanged():
    messages = [{'role': 'user', 'content': 'Hello, world!'}]
    encoding = encoding_for_model_or_default('gpt-4o')
    assert count_messages_tokens(messages, 'gpt-4o') == 6 + len(encoding.encode('user')) + len(encoding.encode('Hello, world!'))
