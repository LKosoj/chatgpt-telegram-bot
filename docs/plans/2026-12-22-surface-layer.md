# Единый слой мессенджеров: план доработки (2026-12-22)

## Цель

Ядро и плагины не знают, через что пришёл человек. Telegram, веб и будущий Express — равноправные
адаптеры одного контракта. Одновременно работает один адаптер, его выбирает `MESSENGER`.

```
bot/messengers/telegram.py   bot/messengers/web.py   bot/messengers/<express>.py    адаптеры
                 \                  |                  /
        bot/messengers: base (контракт), models, client, router, filters, errors     единый слой
                                    |
        bot/telegram_bot.py, bot/telegram/*, bot/utils.py, bot/plugins/*             ядро и плагины
```

Критерии готовности:
1. `import telegram` / `from telegram...` есть только в `bot/messengers/telegram.py`. Следит AST-тест.
2. `MessengerBridge` удалён; `MESSENGER=web` не импортирует библиотеку `telegram` вообще (проверка `sys.modules`).
3. Поведение в Telegram прежнее: старые тесты проходят (меняются только импорты и типы, не ожидания), а
   настоящий адаптер проходит сквозной тест с поддельным сервером Bot API на localhost.
4. Веб-чат проходит прежний живой сценарий.
5. Полный набор тестов: падает не больше, чем до работ (один старый тест
   `test_subagent_communication.py::test_inbox_clarifications_injected_and_preserved_across_context_trimming`).
   ruff — не больше 8 старых замечаний, mypy baseline — сумма не больше 815.

Не входит: слияние пользователей, одновременная работа адаптеров, адаптер Express (нужны сервер и ключи),
изменения схемы БД, переименование `bot/telegram_bot.py`, `bot/telegram/` и ключей настроек `telegram_*`
(чисто косметика с огромной разницей в коде).

## Решения

- Типы слоя свои, но имена методов и параметров оставлены знакомыми (`reply_text`, `edit_message_text`,
  `callback_data`): около 300 вызовов не переписываются, тестовые дублёры продолжают подходить.
- Разбивка длинного текста и перевод Markdown в разметку остаются функциями ядра (`bot/utils.py`), но дают
  нейтральный `TextEntity`. Перенос в адаптер не нужен: простым мессенджерам короткие части не мешают.
- Повторная отправка при сбоях, черновики потока, статус занятости остаются в ядре и работают через `BotClient`.
- Всё, что нужно любому НЕ-Telegram интерфейсу (номера сообщений, хранение файлов, устаревшие кнопки,
  ответ на вопрос бота, HTML), живёт в `SimpleMessenger`. Новому адаптеру остаётся start/stop/show/update.
- Сторонние плагины с `from telegram import ...` надо поправить: импортировать из `bot.messengers`.

## Контракт (зафиксирован; менять только через координатора)

Все публичные имена, кроме адаптеров, экспортирует `bot/messengers/__init__.py`; оттуда их берут ядро и плагины.

### errors.py
`MessengerError(Exception)` с `.message`; `NetworkError(MessengerError)`; `BadRequest(NetworkError)`;
`TimedOut(NetworkError)` (сообщение по умолчанию «Timed out»); `Forbidden(MessengerError)`;
`RetryAfter(MessengerError)` с `.retry_after`. Иерархия и тексты как у python-telegram-bot: код разбирает
тексты ошибок («message is not modified» и т.п.).

### models.py
- Строковые перечисления с теми же значениями, что в Telegram: `ParseMode` (MARKDOWN, MARKDOWN_V2, HTML),
  `ChatType` (PRIVATE, GROUP, SUPERGROUP, CHANNEL), `ChatAction` (TYPING, UPLOAD_PHOTO, RECORD_VOICE, ...),
  `ChatMemberStatus` (по использованию в `bot/utils.py`).
- `Button(text, callback_data=None, url=None)`; `Keyboard(rows)` с полем `.inline_keyboard` (кортеж кортежей);
  `ForceReply(selective=None)`; `TextEntity(type, offset, length, url=None, language=None, custom_emoji_id=None)`,
  offset/length в единицах UTF-16; `BotCommand(command, description)`; `CommandScope.ALL_GROUPS`;
  `UploadFile(content, filename=None)`; `InlineArticle(id, title, text, description=None, reply_markup=None)`.
  Значимые типы сравниваются по значению.
- `User(id, first_name, last_name, username, is_bot, language_code)` + `.name`, `.full_name`;
  `Chat(id, type, title, username)`; `ChatMember(status, user, is_member)`.
- `Attachment(file_id, file_unique_id, file_size, file_name, mime_type, duration, width, height)`.
- `Message`: поля, которые читает ядро (message_id, chat, chat_id, from_user, date, text, caption, entities,
  caption_entities, reply_to_message, message_thread_id, is_topic_message, media_group_id, photo (кортеж),
  document, audio, voice, video, video_note, animation, via_bot, quote, reply_markup, is_accessible),
  свойство `effective_attachment`; `parse_entities(types)`; методы `reply_text/_photo/_document/_audio/_voice/_video/
  _animation/_chat_action`, `edit_text`, `edit_reply_markup`, `edit_caption`, `delete`.
- `CallbackQuery(id, from_user, data, message, inline_message_id)`: `answer`, `edit_message_text`,
  `edit_message_reply_markup`. `InlineQuery(id, from_user, query, chat_type)`: `answer(results, cache_time=)`.
- `Update(update_id, message, edited_message, callback_query, inline_query)`: `effective_message`,
  `effective_user`, `effective_chat` по правилам Telegram.
- Объекты знают своего клиента (`_client`), методы — тонкие обёртки над `BotClient`.

### base.py — `Messenger`
Жизненный цикл: `connect()` (можно отправлять) → `listen(dispatch)` (действия людей идут в
`dispatch(update)`) → `stop_listening()` → `close()`. Поле: `me: User`.
- обязательны: `send(OutgoingMessage) -> Message`, `edit(MessageEdit) -> Message | None`;
- по умолчанию «ничего не делают»: `delete`, `draft`, `chat_action`, `answer_callback`, `answer_inline`,
  `set_commands`; `get_commands` → `()`; `get_file` → `BadRequest`; `get_chat_member` → `BadRequest`.
- `OutgoingMessage`: chat_id, text, parse_mode, entities, rich (Markdown целиком), media (вид, содержимое), reply_markup,
  reply_to_message_id, message_thread_id, disable_web_page_preview, extra (таймауты и редкие параметры).
- `MessageEdit`: chat_id, message_id | inline_message_id, text | caption | только клавиатура, то же оформление.

### client.py — `BotClient(messenger)`
То, что ядро получает как `application.bot` / `context.bot` / `openai.bot`. Методы и параметры прежние:
`send_message, send_photo, send_document, send_audio, send_voice, send_video, send_animation,
send_chat_action, edit_message_text, edit_message_caption, edit_message_reply_markup, delete_message,
get_file, get_my_commands, set_my_commands, get_chat_member, answer_callback_query`, плюс
`send_rich`, `send_rich_draft` (вместо `bot._post('sendRichMessage…')`), свойства `id`, `username`.
`on_sent(callback)`: вызывается после каждой отправленной СООБЩЕНИЕМ посылки с `(chat_id, message_thread_id)` — вместо
подмены `bot._post` статусом занятости. `RemoteFile`: `download_as_bytearray()`, `download_to_drive(path)`.

### filters.py и router.py
- Фильтры с `& | ~` и `check(update)`: `COMMAND, TEXT, REPLY, PHOTO, AUDIO, VOICE, VIDEO, VIDEO_NOTE,
  ChatType.GROUP/SUPERGROUP/PRIVATE, Document.ALL/IMAGE/AUDIO/VIDEO/TXT/DOC/DOCX/MimeType(...)`.
- `CommandHandler, MessageHandler, CallbackQueryHandler, InlineQueryHandler, TypeHandler` — семантика python-telegram-bot:
  команда `/cmd@bot`, только если команда в начале текста; `context.args`; `pattern` через `re.match`;
  `context.matches`; отредактированные сообщения — как сейчас.
- `Context`: `bot, application, args, user_data, chat_data, matches, error`.
- `Application(messenger, post_init=, post_shutdown=)`: `bot`, `add_handler(handler, group=0)`,
  `add_error_handler`, `create_task(coro, update=None, name=None)`, `process_update(update)`, `run()`.
  Группы по возрастанию, в группе срабатывает первый подходящий; ошибка обработчика идёт в error handler и не роняет бота;
  обновления параллельно (до 256); `user_data` общий для всех сообщений человека.
  Порядок: connect → post_init → listen → ожидание сигнала → stop_listening → дождаться обработчиков и задач → close → post_shutdown.
  Ошибка connect/post_init завершает процесс так же, как сейчас.

### telegram.py — `TelegramMessenger`
Единственный файл с библиотекой. Настройки (токен, local mode, base_url, proxy) — из config; переводит объекты и ошибки в обе стороны;
`allow_sending_without_reply=True`; `sendRichMessage(Draft)` через `_post`.

### simple.py — `SimpleMessenger(Messenger)`
Общая часть моста: прежний короткий контракт (`start, stop, show, update` + необязательные), `receive(...)`, `press_button(...)`.

## Решения координатора после детальных планов

- Дополнения к контракту приняты: `Message.set_reaction`, `Message.forward_origin`, `Message.get_bot`, `Chat.send_action`,
  `InaccessibleMessage(chat, message_id)` отдельным классом, лишние поля `TextEntity` (user, unix_time, date_time_format),
  `BotClient.answer_inline_query/set_message_reaction`, `Update.bind(bot)` (клиента проставляют `Application` и `BotClient`,
  адаптер о нём не знает), `filters.ALL`, `Application.run(close_loop=)`, `load_messenger(name, config)` → `create_messenger(config)`.
- `dispatch(update)` только ставит обработку в очередь и сразу возвращается.
- `reply_*` повторяют библиотеку: цитата в группах, тема форума; «не передан» и `None` для `message_thread_id` различаются.
- `on_sent` НЕ вызывается для `send_rich`: сейчас `sendRichMessage` статус занятости не двигает, поведение сохраняем.
  Колбэк обычный (не async), вызывается в контексте отправителя.
- `TimedOut` адаптера сохраняет исходную причину: `raise TimedOut(...) from error.__cause__` (по ней напоминания решают,
  повторять ли отправку).
- `ConversationHandler` не переносим: в проекте его никто не использует. Ветка в `auth_guard.py` и её тест удаляются.
- Публикации в каналах (`channel_post`) адаптер не передаёт: диалога в канале и раньше не было, мог прийти лишь отказ в доступе.
- `SimpleMessenger`: обязательны `start(inbox), stop(), show(shown), update(shown)`; необязательны `hide, show_draft,
  typing, notify, show_commands`.
- Задачи 2–8 после ревью задачи 1 идут одной волной.
- Спорные файлы тестов: `test_callback_authorization`, `test_group_session_flow` — 5; `test_t12b_markdown_fallback` — 6;
  `test_retry_delivery`, `test_telegram_streaming`, `test_telegram_builder_config` — 4; `test_message_text_command`,
  `test_plugin_direct_results`, `test_agent_delivery` — 7; `test_phase5_inline_menus` — 8.
  Проверки настройки подключения (local mode, base_url, proxy, Defaults, разбор rich-ответа) переезжают в тест задачи 2.

## Задачи

| № | Задача | Файлы (владелец — только эта задача) | Зависит | Проверка |
|---|---|---|---|---|
| 1 | Слой: errors, models, base, client, filters, router | `bot/messengers/{__init__,errors,models,base,client,filters,router}.py`, `tests/test_messenger_layer.py` | — | сверка фильтров и команд с python-telegram-bot на одних данных |
| 2 | Telegram-адаптер | `bot/messengers/telegram.py`, `tests/test_telegram_messenger.py` | 1 | сквозной тест с поддельным сервером Bot API |
| 3 | SimpleMessenger и веб | `bot/messengers/{simple,web}.py`, `tests/test_messenger_bridge.py` → `tests/test_web_messenger.py` | 1 | HTTP-тесты, без `telegram` |
| 4 | Запуск и маршрутизация | `bot/telegram_bot.py`, `bot/telegram/{__init__,auth_guard}.py`, `bot/conversation_key.py` | 1 | целевые тесты |
| 5 | Меню, админка, задачи | `bot/telegram/{menus,admin,tasks}_controller.py` | 1 | целевые тесты |
| 6 | Медиа, файлы, ходы | `bot/telegram/{media,side,turns,inline}_controller.py`, `{message_buffer,reply_files}.py`, `bot/media_service.py` | 1 | целевые тесты |
| 7 | Доставка | `bot/{utils,agent_delivery,telegram_rich,telegram_stream,openai_helper}.py` | 1 | целевые тесты |
| 8 | Плагины | `agent_cron, agent_tools/*, hindsight_memory/*, reminders, text_document_qa` | 1 | целевые тесты |
| 9 | Чистка: удалить мост, тест-запрет импорта, документация, карта кода | `bot/messengers/bridge.py`, `tests/test_no_telegram_imports.py`, README*, AGENTS.md, `.env.example` | 2–8 | полный набор |
| 10 | Живая проверка | — | 9 | веб и Telegram-адаптер с поддельной моделью и поддельным сервером |

Волны: **А** — задача 1; **Б** — 2 и 3 параллельно; **В** — 4–8 параллельно (файлы не пересекаются; между началом и концом
волны бот не работоспособен, проверка общая в конце); **Г** — 9; **Д** — 10.

Для каждой задачи: детальный план (Sonnet) → разработка (Sonnet) → код-ревью отдельным агентом (Sonnet) → исправления.
После всех задач — цикл общего код-ревью до ответа без ошибок и предупреждений, затем проверка координатором.

## Риски

- Тонкости маршрутизации библиотеки → в задаче 1 сверка с оригиналом на таблице случаев.
- Незаметная порча доставки → ожидания старых тестов не менять, только типы; изменение ожидания требует обоснования.
- Параллельная работа в одном дереве → у файла один владелец; запрещены git-команды, отбрасывающие правки.
- Откат: коммит `5718e46` и архив `~/backup-chatgpt-telegram-bot-2026-12-22-before-surface-layer.tar.gz`.
