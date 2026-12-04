import httpx

from bot.plugin_manager import PluginManager
from bot.plugins.mcp_server import MCPServerPlugin
from bot.plugins.reminders import RemindersPlugin
from bot.plugins.text_document_qa import TextDocumentQAPlugin


def _make_plugin_manager(plugins: dict) -> PluginManager:
    pm = object.__new__(PluginManager)
    pm.plugins = plugins
    pm.get_plugin = plugins.get
    return pm


def _command_map(plugin) -> dict[str, dict]:
    return {cmd["command"]: cmd for cmd in plugin.get_commands() if cmd.get("command")}


def test_mcp_servers_command_has_explicit_add_to_menu_true():
    plugin = MCPServerPlugin()
    commands = _command_map(plugin)

    assert "mcp_servers" in commands
    cmd = commands["mcp_servers"]
    assert cmd.get("add_to_menu") is True
    assert isinstance(cmd.get("description"), str) and cmd["description"].strip()
    assert callable(cmd.get("handler"))

    pm = _make_plugin_manager({"mcp_server": plugin})
    built = pm.build_bot_commands()
    menu_names = [entry["command"] for entry in built["menu_entries"]]
    assert menu_names == ["mcp_servers"]


def test_reminders_commands_are_menu_discoverable_with_args():
    plugin = RemindersPlugin()
    commands = _command_map(plugin)

    assert set(commands.keys()) == {"set_reminder", "list_reminders", "delete_reminder"}
    for name, cmd in commands.items():
        assert cmd.get("add_to_menu") is True, f"{name} must explicitly set add_to_menu=True"
        assert isinstance(cmd.get("description"), str) and cmd["description"].strip()
        assert callable(cmd.get("handler"))

    assert isinstance(commands["set_reminder"].get("args"), str) and commands["set_reminder"]["args"].strip()
    assert isinstance(commands["delete_reminder"].get("args"), str) and commands["delete_reminder"]["args"].strip()
    assert not commands["list_reminders"].get("args")

    pm = _make_plugin_manager({"reminders": plugin})
    built = pm.build_bot_commands()
    menu_names = [entry["command"] for entry in built["menu_entries"]]
    assert menu_names == ["set_reminder", "list_reminders", "delete_reminder"]


def test_text_document_qa_commands_have_consistent_add_to_menu_and_args():
    plugin = TextDocumentQAPlugin(http_transport=httpx.MockTransport(lambda _req: httpx.Response(404)))
    commands = _command_map(plugin)

    assert set(commands.keys()) == {"rag", "list_documents", "ask_question", "delete_document"}
    assert commands["rag"].get("add_to_menu") is True
    assert commands["list_documents"].get("add_to_menu") is False
    assert commands["ask_question"].get("add_to_menu") is False
    assert commands["delete_document"].get("add_to_menu") is False

    assert isinstance(commands["ask_question"].get("args"), str) and commands["ask_question"]["args"].strip()
    assert isinstance(commands["delete_document"].get("args"), str) and commands["delete_document"]["args"].strip()

    pm = _make_plugin_manager({"text_document_qa": plugin})
    built = pm.build_bot_commands()
    menu_names = [entry["command"] for entry in built["menu_entries"]]
    assert menu_names == ["rag"]


def test_normalized_plugin_menu_entries_are_well_formed():
    plugins = {
        "mcp_server": MCPServerPlugin(),
        "reminders": RemindersPlugin(),
        "text_document_qa": TextDocumentQAPlugin(
            http_transport=httpx.MockTransport(lambda _req: httpx.Response(404))
        ),
    }
    pm = _make_plugin_manager(plugins)
    built = pm.build_bot_commands()

    menu_cmds = [
        cmd
        for cmd in built["plugin_commands"]
        if cmd.get("add_to_menu") and cmd.get("command")
    ]
    assert [cmd["command"] for cmd in menu_cmds] == [
        "mcp_servers",
        "set_reminder",
        "list_reminders",
        "delete_reminder",
        "rag",
    ]
    for cmd in menu_cmds:
        assert isinstance(cmd["command"], str) and not cmd["command"].startswith("/")
        assert isinstance(cmd["description"], str) and cmd["description"].strip()
        assert callable(cmd["handler"])
        assert isinstance(cmd["handler_kwargs"], dict)
        assert cmd["plugin_name"] in plugins
