"""Библиотеку telegram импортирует только её адаптер: всё остальное работает через bot/messengers."""
import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ADAPTER = 'bot/messengers/telegram.py'


def _imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            yield node.module


def test_only_the_adapter_imports_telegram():
    importers = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / 'bot').rglob('*.py')
        if 'skills' not in path.relative_to(REPO_ROOT).parts  # пользовательские скрипты, не код бота
        and any(name.split('.')[0] == 'telegram' for name in _imported_modules(path))
    }
    assert importers == {ADAPTER}
