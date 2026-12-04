import logging
import os

from dotenv import load_dotenv

from .config import (
    DEFAULT_TELEGRAM_BASE_URL,  # noqa: F401
    _parse_numeric_env,  # noqa: F401
    _parse_numeric_list_env,  # noqa: F401
    first_model_env,  # noqa: F401
    load_runtime_config,
    parse_bool_env,  # noqa: F401
    parse_model_context_windows_env,  # noqa: F401
    parse_model_list_env,  # noqa: F401
    parse_semicolon_list_env,  # noqa: F401
    parse_telegram_rich_mode_env,  # noqa: F401
    validate_telegram_base_url,  # noqa: F401
)
from .database import Database
from .instance_lock import InstanceLockError, acquire_instance_lock, default_lock_path
from .openai_helper import OpenAIHelper, are_functions_available, default_max_tokens
from .plugin_manager import PluginManager
from .telegram_bot import ChatGPTTelegramBot
from .utils import log_exception_shape


def main():
    # Read .env file
    load_dotenv()

    # Setup logging
    logging.basicConfig(
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        level=logging.INFO
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Check if the required environment variables are set
    required_values = ['TELEGRAM_BOT_TOKEN', 'OPENAI_API_KEY']
    missing_values = [value for value in required_values if os.environ.get(value) is None]
    if len(missing_values) > 0:
        logging.error(f'The following environment values are missing in your .env: {", ".join(missing_values)}')
        exit(1)

    lock_path = os.environ.get('INSTANCE_LOCK_PATH') or default_lock_path(
        os.environ.get('DB_PATH')
    )
    try:
        acquire_instance_lock(lock_path)
    except InstanceLockError as exc:
        logging.error("Instance lock unavailable error=%s", log_exception_shape(exc))
        exit(1)

    # Setup configurations
    runtime_config = load_runtime_config(
        are_functions_available_fn=are_functions_available,
        default_max_tokens_fn=default_max_tokens,
    )
    openai_config, telegram_config = runtime_config.to_dicts()
    model = runtime_config.openai.model
    max_sessions = runtime_config.shared.max_sessions

    if openai_config['enable_functions'] and not runtime_config.functions_available:
        logging.error(f'ENABLE_FUNCTIONS is set to true, but the model {model} does not support it. '
                        'Please set ENABLE_FUNCTIONS to false or use a model that supports it.')
        exit(1)

    if telegram_config['allow_group_members_via_authorized_user']:
        logging.info(
            'Group access mode: ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER is enabled -- '
            'any member of a group chat is treated as allowed if the group also '
            'contains an allowed/admin user.'
        )
    else:
        logging.info(
            'Group access mode: ALLOW_GROUP_MEMBERS_VIA_AUTHORIZED_USER is disabled -- '
            'group chat messages are allowed only from the sender\'s own allowed/admin id.'
        )

    plugin_config = {
        'plugins': list(runtime_config.plugins),
    }

    # Setup and run ChatGPT and Telegram bot
    plugin_manager = PluginManager(config=plugin_config)
    # Stage 4A: expose openai_config keys to plugins via get_config_prefix().
    plugin_manager.config.update(openai_config)
    Database.configure(
        db_path=os.environ.get('DB_PATH'),
        max_sessions=max_sessions,
        journal_mode=os.environ.get('SQLITE_JOURNAL_MODE'),
        default_model=model,
    )
    db = Database()
    plugin_manager.set_db(db)
    # Stage 0 hook wiring: plugins may declare DDL via Plugin.register_schema().
    # On stage 0 the registry is effectively empty (no plugin overrides it).
    # Must run BEFORE set_openai(): set_openai triggers initialize() for every
    # plugin, and plugins may read their tables from inside initialize.
    plugin_manager.register_plugin_schemas()
    openai_helper = OpenAIHelper(config=openai_config, plugin_manager=plugin_manager, db=db)
    # Make the helper available to plugins explicitly, before the bot is built.
    plugin_manager.set_openai(openai_helper)
    telegram_bot = ChatGPTTelegramBot(config=telegram_config, openai=openai_helper, db=db)
    telegram_bot.run()


if __name__ == '__main__':
    main()
