"""Miso must not upload /clone-voice reference clips to the suite Whisper URL without opt-in.

An empty MISO_STT_URL used to fall through to ARGUS_WHISPER_URL (and compose copied that
name into MISO_STT_URL). Voice clips are personal data; that fallback is not consent.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from argus_cortex.peers import PeerRefused

ROOT = Path(__file__).resolve().parents[1]
_NAMES = ("MISO_STT_URL", "MISO_WHISPER_URL", "ARGUS_WHISPER_URL")


def _opt_in():
    path = ROOT / "engines" / "miso" / "stt_opt_in.py"
    spec = importlib.util.spec_from_file_location("miso_stt_opt_in", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)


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


def test_a_malformed_explicit_url_is_still_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _opt_in()
    _clear(monkeypatch)
    monkeypatch.setenv("MISO_STT_URL", "whisper:8031")
    with pytest.raises(PeerRefused) as raised:
        mod.stt_url()
    assert "whisper:8031" not in str(raised.value)


def test_compose_does_not_copy_the_suite_whisper_url_into_miso_stt_url() -> None:
    for line in (ROOT / "compose.yaml").read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or "MISO_STT_URL:" not in line:
            continue
        assert "ARGUS_WHISPER_URL" not in line, line


def test_miso_resolves_stt_through_the_opt_in_and_shows_it() -> None:
    text = (ROOT / "engines" / "miso" / "miso_server.py").read_text()
    assert 'return peer_url("whisper", "MISO_STT_URL", "MISO_WHISPER_URL") or ""' not in text
    assert "stt_url()" in text
    assert '"stt_enabled"' in text
    assert '"stt_source"' in text
    assert '"stt_suite_whisper_ignored"' in text
    assert "clone_stt_suite_fallback_ignored" in text
    assert "clone_reference_to_stt" in text
