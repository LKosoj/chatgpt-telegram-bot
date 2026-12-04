import subprocess
from unittest.mock import MagicMock

from bs4 import BeautifulSoup
import pytest

from bot.html_utils import (
    PLANTUML_TIMEOUT_SECONDS,
    HTMLVisualizer,
    _escape_html,
    _is_safe_url,
    _normalize_mermaid_code,
    _sanitize_html_fragment,
    _SAFE_HREF_SCHEMES,
    _SAFE_SRC_SCHEMES,
)


def _make_visualizer(tmp_path) -> HTMLVisualizer:
    return HTMLVisualizer(
        plots_dir=tmp_path / "plots",
        output_dir=tmp_path / "output",
        data_dir=tmp_path / "data",
    )


def test_escape_html_escapes_special_chars_and_non_strings():
    assert _escape_html('<script>"a" & \'b\'</script>') == (
        "&lt;script&gt;&quot;a&quot; &amp; &#x27;b&#x27;&lt;/script&gt;"
    )
    assert _escape_html(42) == "42"
    assert _escape_html(None) == "None"


@pytest.mark.parametrize(
    ("url", "schemes", "allow_data_image", "expected"),
    [
        ("https://example.com/page", _SAFE_HREF_SCHEMES, False, True),
        ("http://example.com", _SAFE_HREF_SCHEMES, False, True),
        ("mailto:user@example.com", _SAFE_HREF_SCHEMES, False, True),
        ("tel:+1234567890", _SAFE_HREF_SCHEMES, False, True),
        ("#section-1", _SAFE_HREF_SCHEMES, False, True),
        ("/relative/path", _SAFE_HREF_SCHEMES, False, True),
        ("./local.html", _SAFE_HREF_SCHEMES, False, True),
        ("../parent.html", _SAFE_HREF_SCHEMES, False, True),
        ("javascript:alert(1)", _SAFE_HREF_SCHEMES, False, False),
        ("JAVASCRIPT:alert(1)", _SAFE_HREF_SCHEMES, False, False),
        ("vbscript:msgbox(1)", _SAFE_HREF_SCHEMES, False, False),
        ("data:text/html,<script>alert(1)</script>", _SAFE_HREF_SCHEMES, False, False),
        ("data:image/png;base64,AAAA", _SAFE_SRC_SCHEMES, True, True),
        ("data:image/png;base64,AAAA", _SAFE_HREF_SCHEMES, False, False),
        ("data:text/plain;base64,AAAA", _SAFE_SRC_SCHEMES, True, False),
        ("", _SAFE_HREF_SCHEMES, False, False),
        ("   ", _SAFE_HREF_SCHEMES, False, False),
        ("http://[::1", _SAFE_HREF_SCHEMES, False, False),
    ],
)
def test_is_safe_url(url, schemes, allow_data_image, expected):
    assert (
        _is_safe_url(url, allowed_schemes=schemes, allow_data_image=allow_data_image)
        is expected
    )


def test_sanitize_html_fragment_strips_dangerous_tags_and_attrs():
    dirty = (
        '<div>'
        '<script>alert("xss")</script>'
        '<iframe src="https://evil.com" srcdoc="<p>hi</p>"></iframe>'
        '<style>body{display:none}</style>'
        '<a href="javascript:alert(1)" onclick="evil()" target="_blank">Bad</a>'
        '<a href="https://safe.example.com" target="_blank">Good</a>'
        '<img src="javascript:alert(1)" onerror="boom()">'
        '<img src="data:image/png;base64,AAAA">'
        '<form action="javascript:steal()"><button formaction="javascript:x">Go</button></form>'
        '</div>'
    )

    clean = _sanitize_html_fragment(dirty)

    assert "<script" not in clean
    assert "<iframe" not in clean
    assert "<style" not in clean
    assert "onclick" not in clean
    assert "onerror" not in clean
    assert "javascript:" not in clean
    assert 'href="https://safe.example.com"' in clean
    assert 'rel="noopener noreferrer"' in clean
    assert 'src="data:image/png;base64,AAAA"' in clean


def test_normalize_mermaid_code():
    raw = "A &lt;br/&gt; B<br><em>bold</em> &amp; C &lt;--&gt; D"
    normalized = _normalize_mermaid_code(raw)
    assert normalized == "A \n B\nbold & C <--> D"


def test_convert_markdown_basic_tables_and_code_blocks(tmp_path):
    viz = _make_visualizer(tmp_path)
    md = (
        "# Title\n\n"
        "Paragraph with **bold** and `inline_var`.\n\n"
        "| Name | Value |\n"
        "| --- | --- |\n"
        "| alpha | 1 |\n\n"
        "```python\n"
        "def my_func(x):\n"
        "    return x_val + 1\n"
        "```\n"
    )

    result = viz._convert_markdown(md)

    assert "<h1" in result and "Title" in result
    assert "<strong>bold</strong>" in result
    assert "<code>inline_var</code>" in result
    assert "<table>" in result
    assert "<th>Name</th>" in result
    assert "<td>alpha</td>" in result
    soup = BeautifulSoup(result, "html.parser")
    code_block = soup.find("pre")
    assert code_block is not None
    code_text = code_block.get_text()
    assert "def my_func(x):" in code_text
    assert "return x_val + 1" in code_text


def test_convert_markdown_sanitizes_xss_and_downgrades_long_h1(tmp_path):
    viz = _make_visualizer(tmp_path)
    long_heading = "A" * 120
    md = f"# {long_heading}\n\n<script>alert(1)</script>\n\n[Click](javascript:alert(1))"

    result = viz._convert_markdown(md)

    assert "<h1" not in result
    assert f"<p>{long_heading}</p>" in result
    assert "<script" not in result
    assert "javascript:" not in result


def test_convert_markdown_links_references_and_raw_urls(tmp_path):
    viz = _make_visualizer(tmp_path)
    md = (
        "Fact from study [1] and visit https://example.org/path today.\n\n"
        "Sources\n"
        "[1] Example Study https://example.com/study\n"
    )

    result = viz._convert_markdown(md)

    assert 'href="https://example.com/study"' in result
    assert 'href="https://example.org/path"' in result
    assert 'rel="noopener noreferrer"' in result


def test_convert_markdown_renders_mermaid_block(tmp_path):
    viz = _make_visualizer(tmp_path)
    md = "Intro\n\n```mermaid\ngraph TD\n    A --> B\n```\n"

    result = viz._convert_markdown(md)

    assert '<div class="mermaid">' in result
    assert "graph TD" in result


def test_generate_plantuml_skips_when_no_files(tmp_path, monkeypatch):
    viz = _make_visualizer(tmp_path)
    run_mock = MagicMock()
    monkeypatch.setattr("bot.html_utils.subprocess.run", run_mock)

    viz._generate_plantuml("sess1")

    run_mock.assert_not_called()


def test_generate_plantuml_runs_java_with_timeout(tmp_path, monkeypatch):
    viz = _make_visualizer(tmp_path)
    puml_file = viz.plots_dir / "diagram_sess1.puml"
    puml_file.write_text("@startuml\nAlice -> Bob\n@enduml\n", encoding="utf-8")

    completed = subprocess.CompletedProcess(args=["java"], returncode=0, stdout="", stderr="")
    run_mock = MagicMock(return_value=completed)
    monkeypatch.setattr("bot.html_utils.subprocess.run", run_mock)

    viz._generate_plantuml("sess1")

    run_mock.assert_called_once()
    call_args, call_kwargs = run_mock.call_args
    assert call_args[0] == ["java", "-jar", viz.plantuml_jar, "-tpng", str(puml_file)]
    assert call_kwargs["timeout"] == PLANTUML_TIMEOUT_SECONDS
    assert call_kwargs["check"] is False
    assert call_kwargs["capture_output"] is True


def test_generate_plantuml_logs_nonzero_exit_without_raising(tmp_path, monkeypatch, caplog):
    viz = _make_visualizer(tmp_path)
    puml_file = viz.plots_dir / "bad_sess2.puml"
    puml_file.write_text("@startuml\ninvalid\n@enduml\n", encoding="utf-8")

    completed = subprocess.CompletedProcess(
        args=["java"], returncode=1, stdout="", stderr="Syntax Error"
    )
    monkeypatch.setattr("bot.html_utils.subprocess.run", MagicMock(return_value=completed))

    with caplog.at_level("ERROR"):
        viz._generate_plantuml("sess2")

    assert any("Syntax Error" in rec.message for rec in caplog.records)


def test_generate_plantuml_handles_timeout_without_raising(tmp_path, monkeypatch, caplog):
    viz = _make_visualizer(tmp_path)
    puml_file = viz.plots_dir / "slow_sess3.puml"
    puml_file.write_text("@startuml\nA -> B\n@enduml\n", encoding="utf-8")

    monkeypatch.setattr(
        "bot.html_utils.subprocess.run",
        MagicMock(side_effect=subprocess.TimeoutExpired(cmd="java", timeout=PLANTUML_TIMEOUT_SECONDS)),
    )

    with caplog.at_level("ERROR"):
        viz._generate_plantuml("sess3")

    assert any("Таймаут генерации PlantUML" in rec.message for rec in caplog.records)


def test_generate_plantuml_handles_missing_java_without_raising(tmp_path, monkeypatch, caplog):
    viz = _make_visualizer(tmp_path)
    puml_file = viz.plots_dir / "missing_sess4.puml"
    puml_file.write_text("@startuml\nA -> B\n@enduml\n", encoding="utf-8")

    monkeypatch.setattr(
        "bot.html_utils.subprocess.run",
        MagicMock(side_effect=FileNotFoundError("java not found")),
    )

    with caplog.at_level("ERROR"):
        viz._generate_plantuml("sess4")

    assert any("java not found" in rec.message for rec in caplog.records)


def test_clean_data_removes_only_matching_session_files(tmp_path):
    viz = _make_visualizer(tmp_path)
    target_plot = viz.plots_dir / "chart_sessA.png"
    other_plot = viz.plots_dir / "chart_sessB.png"
    target_data = viz.data_dir / "tmp_sessA.json"
    other_data = viz.data_dir / "tmp_sessB.json"
    for path in (target_plot, other_plot, target_data, other_data):
        path.write_text("x", encoding="utf-8")

    viz.clean_data("sessA")

    assert not target_plot.exists()
    assert not target_data.exists()
    assert other_plot.exists()
    assert other_data.exists()
