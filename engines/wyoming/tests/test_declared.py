"""A bridge given no token of its own sends the engines' caller token, under its ARGUS_ECHO_* name or its old one, but
only while no other host can reach its port."""

import os
import subprocess
import sys

import pytest

ENGINE = os.path.join(os.path.dirname(__file__), "..")
BRIDGES = [("tts_bridge", "TTS_TOKEN"), ("asr_bridge", "STT_TOKEN")]
NEW = {"TTS_TOKEN": "ARGUS_ECHO_WYOMING_TTS_TOKEN", "STT_TOKEN": "ARGUS_ECHO_WYOMING_ASR_TOKEN"}


def _token(module, attribute, **env):
    # Each bridge reads its token at import, so each case is a fresh interpreter.
    clean = {k: v for k, v in os.environ.items() if not k.endswith("_TOKEN")}
    code = f"import {module}; print({module}.{attribute})"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ENGINE, env={**clean, **env}, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


@pytest.mark.parametrize(("module", "own"), BRIDGES)
def test_the_caller_token_is_the_fallback_under_either_name(module, own):
    assert _token(module, own) == ""
    assert _token(module, own, ECHO_API_TOKEN="old") == "old"
    assert _token(module, own, ECHO_API_TOKEN="old", ARGUS_ECHO_API_TOKEN="new") == "new"
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="new", **{own: "its-own"}) == "its-own"
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="new", **{own: "old", NEW[own]: "its-own"}) == "its-own"


@pytest.mark.parametrize(("module", "own"), BRIDGES)
def test_a_whitespace_token_sends_none_and_an_empty_one_falls_back(module, own):
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="caller", **{NEW[own]: " "}) == ""
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="caller", **{NEW[own]: ""}) == "caller"
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="caller", **{own: " "}) == "caller"
    assert _token(module, own, ARGUS_ECHO_API_TOKEN="caller", **{own: ""}) == "caller"


def test_a_whitespace_alias_does_not_shadow_a_later_alias(monkeypatch):
    from types import SimpleNamespace

    import declared

    monkeypatch.setenv("FIRST", " ")
    monkeypatch.setenv("SECOND", "legacy")
    monkeypatch.setenv("ARGUS_ECHO_API_TOKEN", "caller")
    own = SimpleNamespace(name="OWN", aliases=("FIRST", "SECOND"), source=lambda: None, get=lambda: None, default=None)
    assert declared.bridge_token(own) == ("legacy", True)


def _served_token(module, attribute, uri, **env):
    code = f"""
import asyncio, sys
import {module} as bridge
class Server:
    @staticmethod
    def from_uri(uri):
        return Server()
    async def run(self, handler):
        print(repr(bridge.{attribute}))
bridge.AsyncServer = Server
sys.argv = ["bridge", "--uri", {uri!r}]
asyncio.run(bridge.main())
"""
    clean = {k: v for k, v in os.environ.items() if not k.endswith("_TOKEN")}
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ENGINE, env={**clean, **env}, capture_output=True, text=True, check=True
    )
    assert "suite-secret" not in out.stderr
    return out.stdout.strip(), "has no authentication" in out.stderr


@pytest.mark.parametrize(("module", "own"), BRIDGES)
def test_the_caller_token_is_not_spent_for_a_port_other_hosts_reach(module, own):
    # Wyoming has no authentication: whoever reaches the port would synthesise or transcribe with the suite's token.
    for uri in ("tcp://0.0.0.0:10200", "tcp://192.168.1.5:10200", "tcp://[::]:10200", "tcp://:10200"):
        assert _served_token(module, own, uri, ARGUS_ECHO_API_TOKEN="suite-secret") == ("''", True), uri
    for uri in ("tcp://127.0.0.1:10200", "tcp://[::1]:10200", "unix:///tmp/bridge.sock", "stdio://"):
        assert _served_token(module, own, uri, ARGUS_ECHO_API_TOKEN="suite-secret") == ("'suite-secret'", False), uri
    # A token given to the bridge itself is the operator's choice, wherever it listens.
    for name in (own, NEW[own]):
        env = {"ARGUS_ECHO_API_TOKEN": "suite-secret", name: "its-own"}
        assert _served_token(module, own, "tcp://0.0.0.0:10200", **env) == ("'its-own'", False), name


@pytest.mark.parametrize(("module", "port"), [("tts_bridge", 10200), ("asr_bridge", 10300)])
def test_a_bridge_listens_on_loopback_unless_told_otherwise(module, port):
    # Wyoming has no authentication, and the bridge may hold a token: other hosts reach it only by an explicit choice.
    code = f"""
import asyncio, sys
import {module} as bridge
class Server:
    @staticmethod
    def from_uri(uri):
        print(uri)
        return Server()
    async def run(self, handler):
        pass
bridge.AsyncServer = Server
sys.argv = ["bridge"]
asyncio.run(bridge.main())
"""

    def listens_on(**env):
        clean = {k: v for k, v in os.environ.items() if not k.endswith("WYOMING_URI")}
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=ENGINE, env={**clean, **env}, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    assert listens_on() == f"tcp://127.0.0.1:{port}"
    assert listens_on(ARGUS_ECHO_WYOMING_URI="") == f"tcp://127.0.0.1:{port}"
    assert listens_on(ARGUS_ECHO_WYOMING_URI="tcp://0.0.0.0:9") == "tcp://0.0.0.0:9"
