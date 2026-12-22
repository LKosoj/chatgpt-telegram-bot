# Messenger layer

- `MESSENGER=<name>` selects one adapter for the whole process: `load_messenger()`
  (`bot/messengers/__init__.py`) imports `bot/messengers/<name>.py` and calls its `create_messenger(config)`.
- Core code and plugins take `Update`, `Message`, `Button`, `Keyboard`, handlers, `filters` and errors from
  `bot/messengers/__init__.py`. Names and semantics follow python-telegram-bot.
- Adapters implement `bot/messengers/base.py::Messenger`. A messenger without its own bot API is easier to
  build on `bot/messengers/simple.py::SimpleMessenger`, as `web.py` does.
- To use a new messenger feature, add it to `Messenger` and `BotClient`, then to `telegram.py`.
- `bot/messengers/router.py::Application` routes updates (the first matching handler in each group, up to 256
  updates at once) and owns start and shutdown. Polling belongs to the adapter. Channel posts are not passed to
  the core.
- Local Telegram Bot API mode is on by default (`TELEGRAM_LOCAL_MODE`), with the base URL
  `http://localhost:8081/bot` unless `TELEGRAM_BASE_URL` is set (`bot/config.py::load_runtime_config`). Set
  `TELEGRAM_LOCAL_MODE=false` to use the hosted API.
- Replies get `allow_sending_without_reply=True`, so a deleted original message does not fail the delivery:
  ordinary messages from `Defaults` in `bot/messengers/telegram.py::TelegramMessenger`, rich messages from
  `bot/telegram_rich.py::build_send_rich_message_payload`.
