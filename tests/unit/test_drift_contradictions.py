"""Tests for documentation pages that contradict each other (no LLM)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from glowfin.config import Config
from glowfin.drift.changes import Change
from glowfin.drift.findings import DriftFinding
from glowfin.drift.reporter import DriftReporter
from glowfin.drift.runner import OfflineState, detect_drift
from glowfin.storage.metadata import RepoRecord


def _check(root: Path, files: dict[str, str]) -> list[DriftFinding]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    record = RepoRecord(id="offline", name="demo", source=str(root))
    run = asyncio.run(detect_drift(OfflineState(Config(), root), record, llm=None))
    return [f for f in run.findings if f.status == "contradicted"]


def _page(name: str, value: str) -> str:
    return f"# Limits\n\n`{name}` defaults to {value}.\n"


def test_two_pages_that_disagree_are_reported_with_both_places(tmp_path: Path) -> None:
    [finding] = _check(
        tmp_path,
        {
            "docs/limits.md": _page("request_timeout", "30s"),
            "docs/faq.md": _page("request_timeout", "60s"),
            "docs/setup.md": _page("request_timeout", "30 seconds"),
        },
    )
    assert (finding.doc_file, finding.doc_line) == ("docs/faq.md", 3)
    assert finding.reason == (
        "This page says `request_timeout` defaults to `60s`; `docs/limits.md:3` says `30s`."
    )
    assert finding.confidence == "medium"
    assert finding.suggestion is None and finding.fix is None


@pytest.mark.parametrize("other", ["30 seconds", "30", "0.5 minutes", "`30s`"])
def test_spellings_of_one_value_agree(tmp_path: Path, other: str) -> None:
    pages = {
        "docs/a.md": _page("request_timeout", "30s"),
        "docs/b.md": _page("request_timeout", other),
    }
    assert _check(tmp_path, pages) == []


def test_a_flag_two_subcommands_share_is_not_reported(tmp_path: Path) -> None:
    pages = {
        "docs/serve.md": _page("--max-items", "10"),
        "docs/export.md": _page("--max-items", "500"),
    }
    assert _check(tmp_path, pages) == []


def test_a_name_several_files_define_is_not_reported(tmp_path: Path) -> None:
    pages = {
        "docs/a.md": _page("max_chunk_age", "2h"),
        "docs/b.md": _page("max_chunk_age", "1h"),
        "ingester.go": 'type A struct {\n\tAge Duration `yaml:"max_chunk_age"`\n}\n',
    }
    assert len(_check(tmp_path, pages)) == 1
    pages["pattern.go"] = pages["ingester.go"]
    assert _check(tmp_path, pages) == []


def test_a_name_the_code_does_not_know_may_differ_between_sibling_folders(tmp_path: Path) -> None:
    pages = {
        "docs/router/values.md": _page("replica_count", "1"),
        "docs/worker/values.md": _page("replica_count", "2"),
    }
    assert _check(tmp_path, pages) == []
    assert _check(tmp_path, {"docs/index.md": _page("replica_count", "2")}) == []


def test_a_name_the_code_does_not_know_is_compared_with_an_inner_folder(tmp_path: Path) -> None:
    pages = {
        "docs/index.md": _page("replica_count", "1"),
        "docs/worker/values.md": _page("replica_count", "2"),
    }
    assert len(_check(tmp_path, pages)) == 1


def test_an_environment_variable_is_compared_across_folders(tmp_path: Path) -> None:
    pages = {
        "docs/features/sso.md": _page("OAUTH_MAX_SESSIONS", "10"),
        "docs/reference/env.md": _page("OAUTH_MAX_SESSIONS", "20"),
    }
    assert len(_check(tmp_path, pages)) == 1


@pytest.mark.parametrize("name", ["timeout", "port", "size", "PORT", "tls.insecure_skip_verify"])
def test_a_name_many_things_have_is_not_reported(tmp_path: Path, name: str) -> None:
    pages = {"docs/client.md": _page(name, "`30`"), "docs/server.md": _page(name, "`60`")}
    assert _check(tmp_path, pages) == []


def test_a_short_environment_variable_may_differ_between_services(tmp_path: Path) -> None:
    pages = {
        "docs/api/env.md": _page("LOG_LEVEL", "`info`"),
        "docs/worker/env.md": _page("LOG_LEVEL", "`debug`"),
    }
    assert _check(tmp_path, pages) == []


def test_a_contributing_guide_is_compared_too(tmp_path: Path) -> None:
    pages = {
        "CONTRIBUTING.md": _page("request_timeout", "30s"),
        "docs/limits.md": _page("request_timeout", "60s"),
    }
    assert len(_check(tmp_path, pages)) == 1


def test_an_unset_default_in_the_code_settles_nothing(tmp_path: Path) -> None:
    pages = {
        "docs/a.md": _page("max_retries", "3"),
        "docs/b.md": _page("max_retries", "5"),
        "config.py": "class Config:\n    max_retries: int | None = None\n",
    }
    assert len(_check(tmp_path, pages)) == 1


def test_a_page_of_another_release_is_not_compared(tmp_path: Path) -> None:
    pages = {
        "content/docs/env.md": _page("OAUTH_MAX_SESSIONS", "10"),
        "content/v1.21-docs/env.md": _page("OAUTH_MAX_SESSIONS", "20"),
    }
    assert _check(tmp_path, pages) == []


def test_a_value_the_code_settles_is_left_to_the_value_check(tmp_path: Path) -> None:
    [finding] = _check(
        tmp_path,
        {
            "docs/a.md": _page("request_timeout", "30"),
            "docs/b.md": _page("request_timeout", "60"),
            "config.py": "class Config:\n    request_timeout: int = 30\n",
        },
    )
    assert finding.doc_file == "docs/b.md" and finding.code_file == "config.py"


def test_a_page_with_several_values_says_nothing(tmp_path: Path) -> None:
    both = "`max_upload_mb` defaults to 10. On paid plans, `max_upload_mb` defaults to 50.\n"
    pages = {"docs/a.md": both, "docs/b.md": _page("max_upload_mb", "50")}
    assert _check(tmp_path, pages) == []


def test_old_releases_are_not_compared(tmp_path: Path) -> None:
    pages = {
        "docs/limits.md": _page("request_timeout", "30s"),
        "docs/migration.md": _page("request_timeout", "60s"),
    }
    assert _check(tmp_path, pages) == []


def test_reports_show_the_other_page_and_do_not_fail_ci(tmp_path: Path) -> None:
    pages = {
        "docs/a.md": _page("request_timeout", "30s"),
        "docs/b.md": _page("request_timeout", "60s"),
    }
    [finding] = _check(tmp_path, pages)
    report = DriftReporter([finding])
    assert report.problems and report.failing() == []
    assert "- **Other page:** `docs/a.md:3`" in report.to_markdown()
    [result] = report.to_sarif()["runs"][0]["results"]
    assert result["ruleId"] == "contradicting-pages"
    [related] = result["relatedLocations"]
    assert related["physicalLocation"]["artifactLocation"]["uri"] == "docs/a.md"
    assert Change(frozenset({"docs/a.md"}), frozenset()).caused(finding)
