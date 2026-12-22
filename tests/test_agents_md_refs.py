"""AGENTS.md ссылается на код как `path.py::Имя`: проверяем, что файлы и имена существуют."""
import ast
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "AGENTS.md").read_text(encoding="utf-8")

_PATH = r"(?:bot|tests|scripts)/[\w/]+\.py"


@lru_cache(maxsize=None)
def _defined_names(path: str) -> frozenset[str]:
    """Имена верхнего уровня и члены классов: `func`, `Class`, `Class.method`, `CONST`."""
    names: set[str] = set()

    def visit(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(prefix + node.name)
            elif isinstance(node, ast.ClassDef):
                names.add(prefix + node.name)
                visit(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names.update(prefix + t.id for t in targets if isinstance(t, ast.Name))

    visit(ast.parse((ROOT / path).read_text(encoding="utf-8")).body, "")
    return frozenset(names)


def test_mentioned_files_exist():
    missing = sorted(p for p in set(re.findall(rf"`({_PATH})", TEXT)) if not (ROOT / p).is_file())
    assert not missing


def test_path_name_refs_exist():
    refs = set(re.findall(rf"`({_PATH})::([\w.]+)`", TEXT))
    assert refs
    missing = sorted(f"{path}::{name}" for path, name in refs if name not in _defined_names(path))
    assert not missing


def test_names_followed_by_their_file_exist():
    """Запись вида `имя()` (`path.py`) или (`имя`, `path.py`)."""
    refs = set(re.findall(rf"`([A-Za-z_][\w.]*)(?:\([^`]*\))?`(?:,\s+|\s+\()`({_PATH})`", TEXT))
    assert refs
    missing = sorted(
        f"{path}: {name}" for name, path in refs
        if name.rsplit(".", 1)[-1] not in {n.rsplit(".", 1)[-1] for n in _defined_names(path)}
    )
    assert not missing


def test_no_line_number_refs():
    assert not re.findall(rf"{_PATH}:\d+", TEXT)
