import ast
import logging
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from bot.html_utils import HTMLVisualizer, PLANTUML_TIMEOUT_SECONDS
from bot.pricing import load_model_token_prices
from scripts import mypy_baseline


# --- scripts/mypy_baseline.py ---------------------------------------------------------


def test_run_mypy_raises_on_crash_exit_code(monkeypatch):
    fake_result = subprocess.CompletedProcess(
        args=["mypy"],
        returncode=2,
        stdout="",
        stderr="mypy: error: invalid option",
    )
    monkeypatch.setattr(mypy_baseline.subprocess, "run", lambda *a, **kw: fake_result)

    with pytest.raises(RuntimeError, match="invalid option"):
        mypy_baseline.run_mypy()


def test_run_mypy_raises_on_missing_module_stderr(monkeypatch):
    fake_result = subprocess.CompletedProcess(
        args=["mypy"],
        returncode=1,
        stdout="",
        stderr="/usr/bin/python: No module named mypy\n",
    )
    monkeypatch.setattr(mypy_baseline.subprocess, "run", lambda *a, **kw: fake_result)

    with pytest.raises(RuntimeError, match="No module named mypy"):
        mypy_baseline.run_mypy()


def test_main_exits_nonzero_and_prints_stderr_when_mypy_crashes(tmp_path, monkeypatch, capsys):
    baseline_path = tmp_path / "mypy_baseline.json"
    mypy_baseline.save_baseline(baseline_path, {})
    monkeypatch.setattr(mypy_baseline, "BASELINE_PATH", baseline_path)

    fake_result = subprocess.CompletedProcess(
        args=["mypy"],
        returncode=2,
        stdout="",
        stderr="fatal: mypy crashed",
    )
    monkeypatch.setattr(mypy_baseline.subprocess, "run", lambda *a, **kw: fake_result)

    exit_code = mypy_baseline.main(["check"])
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "fatal: mypy crashed" in captured.err


def test_main_exits_nonzero_when_mypy_missing_module(tmp_path, monkeypatch, capsys):
    baseline_path = tmp_path / "mypy_baseline.json"
    mypy_baseline.save_baseline(baseline_path, {})
    monkeypatch.setattr(mypy_baseline, "BASELINE_PATH", baseline_path)

    fake_result = subprocess.CompletedProcess(
        args=["mypy"],
        returncode=1,
        stdout="",
        stderr="No module named mypy",
    )
    monkeypatch.setattr(mypy_baseline.subprocess, "run", lambda *a, **kw: fake_result)

    exit_code = mypy_baseline.main(["check"])
    captured = capsys.readouterr()

    assert exit_code != 0
    assert "No module named mypy" in captured.err


# --- bot/pricing.py -------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_entry",
    [
        "m_nan_in=nan:1.0",
        "m_nan_out=1.0:NaN",
        "m_inf_in=inf:1.0",
        "m_inf_out=1.0:inf",
        "m_neginf_in=-inf:1.0",
        "m_neginf_out=1.0:-inf",
    ],
)
def test_load_model_token_prices_skips_non_finite_values(bad_entry, caplog):
    env_value = f"good=0.5:1.5,{bad_entry}"
    with caplog.at_level(logging.WARNING):
        table = load_model_token_prices(env_value)

    assert table == {"good": (0.5, 1.5)}
    assert any("non-finite" in rec.message.lower() for rec in caplog.records)


# --- bot/html_utils.py ----------------------------------------------------------------


def test_generate_plantuml_passes_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("BOT_PLOTS_DIR", str(tmp_path / "plots"))
    monkeypatch.setenv("BOT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BOT_OUTPUT_DIR", str(tmp_path / "output"))

    plots_dir = tmp_path / "plots"
    plots_dir.mkdir(parents=True)
    puml_file = plots_dir / "diagram_sess1.puml"
    puml_file.write_text("@startuml\nA -> B\n@enduml\n", encoding="utf-8")

    visualizer = HTMLVisualizer()
    fake_proc = MagicMock(returncode=0, stderr="")

    with patch("bot.html_utils.subprocess.run", return_value=fake_proc) as mock_run:
        visualizer._generate_plantuml("sess1")

    mock_run.assert_called_once()
    _, kwargs = mock_run.call_args
    assert kwargs.get("timeout") == PLANTUML_TIMEOUT_SECONDS


def test_generate_plantuml_handles_timeout_expired(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("BOT_PLOTS_DIR", str(tmp_path / "plots"))
    monkeypatch.setenv("BOT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BOT_OUTPUT_DIR", str(tmp_path / "output"))

    plots_dir = tmp_path / "plots"
    plots_dir.mkdir(parents=True)
    puml_file = plots_dir / "diagram_sess2.puml"
    puml_file.write_text("@startuml\nA -> B\n@enduml\n", encoding="utf-8")

    visualizer = HTMLVisualizer()

    with (
        patch(
            "bot.html_utils.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["java"], timeout=PLANTUML_TIMEOUT_SECONDS),
        ),
        caplog.at_level(logging.ERROR, logger="bot.html_utils"),
    ):
        # Must not raise
        visualizer._generate_plantuml("sess2")

    assert any("таймаут" in rec.message.lower() for rec in caplog.records)


def test_html_utils_contains_zero_print_calls():
    source_path = Path(__file__).resolve().parents[1] / "bot" / "html_utils.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))

    print_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]
    assert print_lines == [], f"Found print() calls in bot/html_utils.py at lines: {print_lines}"
