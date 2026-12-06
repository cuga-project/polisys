"""``cli explain``: what a profile turns on, read from the profile alone."""

import re
from pathlib import Path

from polisys import cli
from polisys.runtime.registry import COMPONENTS, SETTING_STATUS, WORK_METHOD_CORE, status

PROFILES = Path(__file__).parent.parent / "examples" / "profiles"
COMPONENTS_DOC = Path(__file__).parent.parent / "docs" / "components.md"


def _rows(text):
    """component -> [state, status], from the table that ``explain`` prints."""
    rows = [line.split() for line in text.splitlines()]
    return {row[0]: row[1:3] for row in rows if row and row[0] in COMPONENTS}


def _settings(text):
    """setting -> [value, status], from the table of settings that ``explain`` prints."""
    lines = text.split("\nsetting ", 1)[1].split("\n\n", 1)[0].splitlines()[1:] if "\nsetting " in text else []
    return {key: [value, kind] for key, value, kind in (line.rsplit(None, 2) for line in lines)}


def test_explain_lists_every_component_with_its_state_and_status(capsys):
    assert cli.main(["explain", str(PROFILES / "rules_only.yaml")]) == 0
    out = capsys.readouterr().out
    rows = _rows(out)
    assert set(rows) == set(COMPONENTS)
    assert rows["rules"] == ["on", "core"] and rows["procedure_monitor"] == ["on", "core"]
    assert rows["gate"] == ["off", "experimental"]
    assert "components on: 2 (2 core, 0 experimental); off: 15" in out
    assert "left at auto" not in out  # the profile lists every component
    assert _settings(out) == {"checkers.rules": ["on", "core"]}
    assert "experimental settings on: none" in out


def test_a_profile_with_nothing_on_has_nothing_on(capsys):
    assert cli.main(["explain", str(PROFILES / "baseline.yaml")]) == 0
    assert all(state == "off" for state, _ in _rows(capsys.readouterr().out).values())


def test_a_setting_left_at_auto_is_named_and_counts_as_off(tmp_path, capsys):
    profile = tmp_path / "auto.yaml"
    profile.write_text("policy:\n  organizers:\n    guide: auto\n")
    assert cli.main(["explain", str(profile)]) == 0
    out = capsys.readouterr().out
    assert _rows(out)["guide"] == ["off", "experimental"]
    assert "left at auto" in out and "organizers.guide.mode" in out


def test_a_profile_that_does_not_load_gives_the_reason(tmp_path, capsys):
    assert cli.main(["explain", str(tmp_path / "missing.yaml")]) == 1
    assert "cannot read the file" in capsys.readouterr().out


def test_the_status_of_a_component_is_where_its_code_is():
    core = {name for name in COMPONENTS if status(name) == "core"}
    assert core == {"rules", "procedure_monitor", "intake", "requirements_tracker", "work_method"}


def test_an_experimental_setting_of_a_core_component_is_listed(tmp_path, capsys):
    profile = tmp_path / "data.yaml"
    profile.write_text(
        "policy:\n"
        "  sources: {data: true, listing: true, listing_wait: 120}\n"
        "  checkers: {rules: off, unasked_report: deny}\n"
        "  organizers: {decision_table: on}\n"
        "  notes: {work_method: [readback, worksheet]}\n"
    )
    assert cli.main(["explain", str(profile)]) == 0
    out = capsys.readouterr().out
    assert _rows(out)["intake"] == ["on", "core"] and _rows(out)["work_method"] == ["on", "core"]
    assert "components on: 2 (2 core, 0 experimental)" in out
    assert _settings(out) == {
        "sources.data": ["true", "core"],
        "sources.listing": ["true", "core"],
        "notes.work_method: readback": ["on", "core"],
        "notes.work_method: worksheet": ["on", "experimental"],
        "checkers.unasked_report": ["deny", "experimental"],
        "organizers.decision_table": ["on", "experimental"],
        "sources.listing_wait": ["120", "experimental"],
    }
    assert "settings on: 7 (3 core, 4 experimental)" in out
    assert (
        "experimental settings on: notes.work_method: worksheet, checkers.unasked_report, organizers.decision_table, "
        "sources.listing_wait\n" in out
    )


def test_explain_says_that_hooks_the_host_builds_are_not_shown(capsys):
    assert cli.main(["explain", str(PROFILES / "baseline.yaml")]) == 0
    out = capsys.readouterr().out
    assert "not shown: hooks that the host application builds itself" in out
    assert _settings(out) == {} and "settings on: 0 (0 core, 0 experimental)" in out


def _documented_status():
    """profile key -> status, from the table "Core and experimental components" of docs/components.md. A key in
    parentheses names what a setting needs, not the setting; a row with no profile key (``none: ...``) is skipped."""
    section = COMPONENTS_DOC.read_text(encoding="utf-8").split("## Core and experimental components", 1)[1]
    section = section.split("\n## ", 1)[0]
    found = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[2] not in ("Core", "Experimental") or cells[1].startswith("none"):
            continue
        for key in re.findall(r"`([^`]+)`", re.sub(r"\([^)]*\)", "", cells[1])):
            found[key] = cells[2].lower()
    return found


def test_the_status_of_a_setting_is_the_one_docs_components_md_gives():
    documented = _documented_status()
    work_method = {k: v for k, v in documented.items() if k.startswith("notes.work_method: ")}
    assert work_method == {f"notes.work_method: [{name}]": "core" for name in WORK_METHOD_CORE}
    mine = {}
    for path, kind in SETTING_STATUS.items():
        key = next((k for k in (path, path.rsplit(".", 1)[0]) if k in documented), None)
        assert key is not None, f"{path} has no row in docs/components.md"
        mine[key] = kind
    assert mine == {k: v for k, v in documented.items() if k not in work_method}
