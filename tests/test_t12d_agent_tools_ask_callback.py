"""T12d D3: handle_ask_callback markup cleanup is shared via
_clear_ask_user_markup. Covers both single-select and multi-select confirm
branches under the non-blocking, persistent ask_telegram_user design.
"""
from types import SimpleNamespace

import pytest

from bot.plugins.agent_tools import AgentToolsPlugin


class FakeBot:
    async def send_message(self, **kwargs):
        return SimpleNamespace(message_id=1)


class FakeQuery:
    def __init__(self, data):
        self.data = data
        self.from_user = None
        self.answer_calls = []
        self.markup_edits = []

    async def answer(self, text=None, show_alert=False):
        self.answer_calls.append({"text": text, "show_alert": show_alert})

    async def edit_message_reply_markup(self, reply_markup=None):
        self.markup_edits.append(reply_markup)


async def _start_pending_question(plugin, bot, *, multi_select=False, options=None):
    dispatched = []

    async def _dispatch(update, context, text, *, session_id=None):
        dispatched.append({"text": text, "session_id": session_id})

    helper = SimpleNamespace(user_id=42, bot=bot, dispatch_callback_turn=_dispatch)
    plugin.openai = helper
    result = await plugin.execute(
        "ask_telegram_user",
        helper,
        chat_id=10,
        question="Pick one",
        options=options or ["Yes", "No"],
        multi_select=multi_select,
    )
    assert result["success"] is True
    assert result["pending"] is True
    assert result["direct_result"]["kind"] == "already_delivered"
    return result["question_id"], dispatched


@pytest.mark.asyncio
async def test_handle_ask_callback_single_select_clears_markup(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    bot = FakeBot()
    question_id, dispatched = await _start_pending_question(plugin, bot)

    query = FakeQuery(f"agentask:{question_id}:0")
    update = SimpleNamespace(callback_query=query)
    await plugin.handle_ask_callback(update, SimpleNamespace())

    assert dispatched == [{"text": "Yes", "session_id": None}]
    assert query.answer_calls[-1]["text"] == plugin.t("agent_tools_answer_received")
    assert query.markup_edits[-1] is None


@pytest.mark.asyncio
async def test_handle_ask_callback_multi_select_confirm_clears_markup(tmp_path):
    plugin = AgentToolsPlugin()
    plugin.initialize(storage_root=str(tmp_path))
    bot = FakeBot()
    question_id, dispatched = await _start_pending_question(
        plugin, bot, multi_select=True, options=["A", "B", "C"],
    )

    # Toggle one option on first (not the merged branch), then confirm.
    toggle_query = FakeQuery(f"agentask:{question_id}:0")
    await plugin.handle_ask_callback(SimpleNamespace(callback_query=toggle_query), SimpleNamespace())

    confirm_query = FakeQuery(f"agentask:{question_id}:confirm")
    await plugin.handle_ask_callback(SimpleNamespace(callback_query=confirm_query), SimpleNamespace())

    assert dispatched == [{"text": "A", "session_id": None}]
    assert confirm_query.answer_calls[-1]["text"] == plugin.t("agent_tools_answer_received")
    assert confirm_query.markup_edits[-1] is None
