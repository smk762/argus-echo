"""Miso must not upload /clone-voice reference clips to the suite Whisper URL without opt-in.

An empty MISO_STT_URL used to fall through to ARGUS_WHISPER_URL (and compose copied that
name into MISO_STT_URL). Voice clips are personal data; that fallback is not consent.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest
from argus_cortex.peers import PeerRefused

ROOT = Path(__file__).resolve().parents[1]
_NAMES = ("ARGUS_ECHO_MISO_STT_URL", "MISO_STT_URL", "MISO_WHISPER_URL", "ARGUS_WHISPER_URL")


def _opt_in():
    path = ROOT / "engines" / "miso" / "stt_opt_in.py"
    spec = importlib.util.spec_from_file_location("miso_stt_opt_in", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # It imports its engine's `declared`, a name every engine uses: found for this import only.
    before = sys.modules.pop("declared", None)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
        sys.modules.pop("declared", None)
        if before is not None:
            sys.modules["declared"] = before
    return module


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")


def _suite_file(monkeypatch: pytest.MonkeyPatch, path: Path, **values: str) -> None:
    path.write_text("".join(f"{name}={value}\n" for name, value in values.items()))
    path.chmod(0o600)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(path))


def test_empty_miso_stt_url_does_not_send_clips_to_the_suite_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _opt_in()
    _clear(monkeypatch)
    monkeypatch.setenv("ARGUS_WHISPER_URL", "http://whisper:8031")
    assert mod.stt_url() == ""
    assert mod.stt_opt_in() is None
    assert mod.suite_whisper_ignored() is True

    monkeypatch.setenv("MISO_STT_URL", "")
    assert mod.stt_url() == ""
    monkeypatch.setenv("MISO_STT_URL", "   ")
    assert mod.stt_url() == ""

    monkeypatch.setenv("MISO_STT_URL", "off")
    monkeypatch.setenv("MISO_WHISPER_URL", "http://old:2")
    assert mod.stt_url() == ""
    # off refuses the upload; a set suite URL is still not used, so the declined fallback stays visible.
    assert mod.suite_whisper_ignored() is True


def test_an_explicit_miso_url_still_opts_in(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _opt_in()
    _clear(monkeypatch)
    monkeypatch.setenv("ARGUS_WHISPER_URL", "http://suite:3")
    monkeypatch.setenv("MISO_STT_URL", "http://own:1/")
    assert mod.stt_url() == "http://own:1"  # no trailing slash
    assert mod.stt_opt_in() == "MISO_STT_URL"
    assert mod.suite_whisper_ignored() is False

    monkeypatch.setenv("MISO_STT_URL", "")
    monkeypatch.setenv("MISO_WHISPER_URL", "http://old:2")
    assert mod.stt_url() == "http://old:2"
    assert mod.stt_opt_in() == "MISO_WHISPER_URL"


@pytest.mark.parametrize("name", ["ARGUS_ECHO_MISO_STT_URL", "MISO_STT_URL"])
def test_off_under_either_name_beats_the_oldest_one_wherever_it_is_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    # As an alias, MISO_WHISPER_URL in the environment would beat `off` in the suite file, and clips would be uploaded.
    mod = _opt_in()
    _clear(monkeypatch)
    monkeypatch.setenv("MISO_WHISPER_URL", "http://old:2")
    assert mod.stt_url() == "http://old:2"
    _suite_file(monkeypatch, tmp_path / "suite.env", **{name: "off"})
    assert (mod.stt_opt_in(), mod.stt_url()) == (None, "")
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")
    monkeypatch.setenv(name, "OFF")
    assert (mod.stt_opt_in(), mod.stt_url()) == (None, "")


def test_the_url_comes_from_the_variable_that_opted_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = _opt_in()
    _clear(monkeypatch)
    monkeypatch.setenv("MISO_STT_URL", "http://env-old:1")
    _suite_file(monkeypatch, tmp_path / "suite.env", ARGUS_ECHO_MISO_STT_URL="http://file-new:2")
    assert (mod.stt_opt_in(), mod.stt_url()) == ("MISO_STT_URL", "http://env-old:1")  # the environment wins
    monkeypatch.setenv("ARGUS_ECHO_MISO_STT_URL", "off")
    assert (mod.stt_opt_in(), mod.stt_url()) == (None, "")
    monkeypatch.setenv("ARGUS_ECHO_MISO_STT_URL", "http://env-new:3")
    assert (mod.stt_opt_in(), mod.stt_url()) == ("ARGUS_ECHO_MISO_STT_URL", "http://env-new:3")
    monkeypatch.delenv("ARGUS_ECHO_MISO_STT_URL")
    monkeypatch.delenv("MISO_STT_URL")
    assert (mod.stt_opt_in(), mod.stt_url()) == ("ARGUS_ECHO_MISO_STT_URL", "http://file-new:2")


def test_a_malformed_explicit_url_is_still_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _opt_in()
    _clear(monkeypatch)
    monkeypatch.setenv("MISO_STT_URL", "whisper:8031")
    with pytest.raises(PeerRefused) as raised:
        mod.stt_url()
    assert "whisper:8031" not in str(raised.value)


# Compose accepts MISO_STT_URL as a mapping (`KEY: value`, including a value on the next indented
# line or a block scalar) or a list item (`- KEY=value`, quoted or not). Searching for the literal
# `MISO_STT_URL:` skips the list form, and a same-line check never sees a value that is not on the
# key's line, so both can copy ARGUS_WHISPER_URL and still pass.
_MISO_STT_KEY = re.compile(r"(?<![A-Za-z0-9_])(?:ARGUS_ECHO_)?MISO_STT_URL\s*([:=])\s*")
_BLOCK_HEADER = re.compile(r"[|>][+-]?\d*[+-]?")
_SUITE_WHISPER = "ARGUS_WHISPER_URL"


def _without_comment(line: str) -> str:
    """*line* with an unquoted trailing comment removed."""
    out: list[str] = []
    quote: str | None = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
            out.append(char)
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            break
        out.append(char)
    return "".join(out).rstrip()


def _value_continues(separator: str, rest: str) -> bool:
    """True when a `:` assignment's scalar is not finished on the key's line."""
    if separator != ":":
        return False
    rest = rest.strip()
    if not rest or _BLOCK_HEADER.fullmatch(rest):
        return True
    quote = rest[0]
    return quote in {'"', "'"} and rest.count(quote) % 2 == 1


def _miso_stt_values(text: str) -> list[tuple[int, str]]:
    """Every MISO_STT_URL assignment as (line number, value), comments stripped.

    Mapping, list and flow forms count. A colon key with no same-line scalar takes the following
    more-indented lines, which is where Compose puts a folded or block value.
    """
    lines = text.splitlines()
    found: list[tuple[int, str]] = []
    for index, raw in enumerate(lines):
        code = _without_comment(raw)
        for match in _MISO_STT_KEY.finditer(code):
            rest = code[match.end() :]
            if not _value_continues(match.group(1), rest):
                found.append((index + 1, rest.strip()))
                continue
            key_column = match.start()
            same_line = rest.strip()
            parts = [] if not same_line or _BLOCK_HEADER.fullmatch(same_line) else [same_line]
            for nxt in lines[index + 1 :]:
                if not nxt.strip():
                    continue
                nxt_code = _without_comment(nxt)
                if not nxt_code.strip():
                    continue
                if len(nxt) - len(nxt.lstrip(" \t")) <= key_column:
                    break
                parts.append(nxt_code.strip())
            found.append((index + 1, "\n".join(parts)))
    return found


def _miso_stt_whisper_copies(text: str) -> list[str]:
    return [
        f"line {number}: MISO_STT_URL references {_SUITE_WHISPER} ({value!r})"
        for number, value in _miso_stt_values(text)
        if _SUITE_WHISPER in value
    ]


def _assert_no_whisper_copy(text: str) -> None:
    copies = _miso_stt_whisper_copies(text)
    assert not copies, f"MISO_STT_URL must not reference {_SUITE_WHISPER}: {copies}"


def test_compose_does_not_copy_the_suite_whisper_url_into_miso_stt_url() -> None:
    _assert_no_whisper_copy((ROOT / "compose.yaml").read_text())


# Forms the colon-only line filter skipped (`MISO_STT_URL:` not on the line that carries the value),
# plus the mapping form it did see. Each must fail the guard.
_BAD_MISO_STT_COMPOSE = (
    pytest.param(
        "services:\n  miso:\n    environment:\n      - MISO_STT_URL=${ARGUS_WHISPER_URL}\n",
        id="list-equals",
    ),
    pytest.param(
        'services:\n  miso:\n    environment:\n      - "MISO_STT_URL=${ARGUS_WHISPER_URL}"\n',
        id="list-quoted",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      - MISO_STT_URL = ${ARGUS_WHISPER_URL}\n",
        id="list-equals-spaced",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      - MISO_STT_URL=${ARGUS_WHISPER_URL:-http://whisper:8031}\n",
        id="list-default",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      MISO_STT_URL: ${ARGUS_WHISPER_URL}\n",
        id="mapping",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      ARGUS_ECHO_MISO_STT_URL: ${ARGUS_WHISPER_URL}\n",
        id="new-name",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n"
        "      MISO_STT_URL: ${ARGUS_ECHO_MISO_STT_URL:-${MISO_STT_URL:-${ARGUS_WHISPER_URL:-}}}\n",
        id="nested-fallback",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      MISO_STT_URL : ${ARGUS_WHISPER_URL}\n",
        id="mapping-space-before-colon",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      MISO_STT_URL:\n        ${ARGUS_WHISPER_URL}\n",
        id="value-on-next-line",
    ),
    pytest.param(
        "services:\n  miso:\n    environment:\n      MISO_STT_URL: |\n        ${ARGUS_WHISPER_URL}\n",
        id="block-scalar",
    ),
    pytest.param(
        "services:\n  miso:\n    environment: {MISO_STT_URL: ${ARGUS_WHISPER_URL}}\n",
        id="flow-mapping",
    ),
    pytest.param(
        'services:\n  miso:\n    environment: ["MISO_STT_URL=${ARGUS_WHISPER_URL}"]\n',
        id="flow-list",
    ),
)


@pytest.fixture(params=_BAD_MISO_STT_COMPOSE)
def compose_that_copies_suite_whisper(request: pytest.FixtureRequest) -> str:
    """A compose document that copies the suite Whisper URL into MISO_STT_URL."""
    return request.param


def test_guard_fails_when_miso_stt_url_copies_suite_whisper(compose_that_copies_suite_whisper: str) -> None:
    with pytest.raises(AssertionError, match="ARGUS_WHISPER_URL"):
        _assert_no_whisper_copy(compose_that_copies_suite_whisper)


def test_legacy_line_filter_misses_list_form_and_a_following_line() -> None:
    """The old `MISO_STT_URL:` line filter stays green on the two forms this guard used to skip."""
    missed = (
        "services:\n  miso:\n    environment:\n      - MISO_STT_URL=${ARGUS_WHISPER_URL}\n",
        "services:\n  miso:\n    environment:\n      MISO_STT_URL:\n        ${ARGUS_WHISPER_URL}\n",
    )
    for text in missed:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or "MISO_STT_URL:" not in line:
                continue
            assert "ARGUS_WHISPER_URL" not in line, line
        with pytest.raises(AssertionError, match="ARGUS_WHISPER_URL"):
            _assert_no_whisper_copy(text)


def test_an_explicit_or_unset_miso_stt_url_is_not_a_whisper_copy() -> None:
    for text in (
        "services:\n  miso:\n    environment:\n      MISO_STT_URL:\n      MISO_STT_TIMEOUT_S: 60\n",
        "services:\n  miso:\n    environment:\n      MISO_STT_URL: http://whisper:8031\n",
        "services:\n  miso:\n    environment:\n      - MISO_STT_URL\n",
        "services:\n  miso:\n    environment:\n      - MISO_STT_URL=http://own:1\n",
        "services:\n  miso:\n    environment:\n      STT_URL: ${ARGUS_WHISPER_URL}\n",
        "services:\n  miso:\n    environment:\n      # MISO_STT_URL: ${ARGUS_WHISPER_URL}\n      MISO_STT_URL:\n",
        "services:\n  miso:\n    environment:\n      MISO_STT_URL: http://own:1  # not ARGUS_WHISPER_URL\n",
        "services:\n  miso:\n    environment:\n      MISO_STT_URL:\n        # ARGUS_WHISPER_URL is not consent\n      OTHER: 1\n",
    ):
        _assert_no_whisper_copy(text)


def test_stt_opt_in_never_returns_empty_string_when_source_has_no_var_name(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _opt_in()
    _clear(monkeypatch)
    for source in (None, "default", "env:"):
        fake = types.SimpleNamespace(get=lambda: "http://own:1", source=lambda _s=source: _s)
        monkeypatch.setattr(mod, "STT_URL", fake)
        assert mod.stt_opt_in() is None
        assert mod.stt_url() == ""


def test_miso_resolves_stt_through_the_opt_in_and_shows_it() -> None:
    text = (ROOT / "engines" / "miso" / "miso_server.py").read_text()
    assert 'return peer_url("whisper", "MISO_STT_URL", "MISO_WHISPER_URL") or ""' not in text
    assert "stt_url()" in text
    assert '"stt_enabled"' in text
    assert '"stt_source"' in text
    assert '"stt_suite_whisper_ignored"' in text
    assert "clone_stt_suite_fallback_ignored" in text
    assert "clone_reference_to_stt" in text
