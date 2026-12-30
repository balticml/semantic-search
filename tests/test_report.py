import pytest

from semantic_search import report


def test_refreshing_results_needs_all_three_paths(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_:
        report.main(["--eval", "runs/x-eval"])
    assert exit_.value.code == 2
    assert "go together" in capsys.readouterr().err


def test_readme_tables_are_what_results_render() -> None:
    block = report.BLOCK.search(report.README.read_text(encoding="utf-8"))
    assert block
    assert block.group(0) == block.group(1) + report.render() + block.group(2)
