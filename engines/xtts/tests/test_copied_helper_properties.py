"""Property tests (hypothesis) for the helpers each TTS engine carries its own copy of (smk762/argus-echo#172): every
property runs against every copy, and the copies must answer alike.

The engines share no code (ADR-0001), so ``_clone_tokens``, ``_slug_id``, ``_safetensors_metadata``,
``_read_member`` and ``_effective_speed`` are repeated in the servers. A copy that drifts is a bug in one engine that
the others' tests can't see, so this file loads the sibling servers by path and compares them. It lives with XTTS
because this engine's test requirements cover what the four servers import; none of them imports torch or a model
until a request needs one.

- ``_clone_tokens``: every name is a consumer name, every token is long enough and listed once, a malformed entry is
  skipped without raising, and a well-formed list comes back whole and in order.
- ``_slug_id``: any text becomes a valid companion id, and a valid id is left alone.
- ``_safetensors_metadata``: any bytes give a string map or ``ValueError``.
- ``_read_member``: a member of any archive is read whole and within its limit, or refused with ``ValueError``.
- ``_effective_speed``: always within the contract's range, and 1.0 for unset, non-positive and non-finite speeds.
"""

import importlib.util
import io
import json
import math
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

import pytest
import structlog
import xtts_server
from hypothesis import example, given
from hypothesis import strategies as st
from test_properties import UNREADABLE, archives, malformed_prompts, prompt_files

ENGINES_DIR = Path(__file__).resolve().parents[2]
# Miso makes its local store at import (./miso-data unless told otherwise): keep it out of the checkout.
_miso_data = tempfile.TemporaryDirectory(prefix="miso-data-")
os.environ.setdefault("MISO_DATA_DIR", _miso_data.name)


def _load(engine: str, module: str):
    """A sibling engine's server, imported from its own directory under its own module name."""
    # Miso wraps structlog's get_logger and configure at import. Put them back, so this engine's other tests run
    # with the structlog they run with when this file isn't collected.
    kept = (structlog.get_logger, structlog.stdlib.get_logger, structlog.configure)
    # Servers import modules that sit beside them (miso: stt_opt_in). pytest's cwd is this engine, so that
    # directory has to be on the path for the import, the same as when the server is started from there.
    engine_dir = str(ENGINES_DIR / engine)
    sys.path.insert(0, engine_dir)
    # Every engine has its own `declared` module: import this one's, then put xtts's back.
    declared = sys.modules.pop("declared", None)
    try:
        spec = importlib.util.spec_from_file_location(module, ENGINES_DIR / engine / f"{module}.py")
        server = importlib.util.module_from_spec(spec)
        sys.modules[module] = server
        spec.loader.exec_module(server)
    finally:
        structlog.get_logger, structlog.stdlib.get_logger, structlog.configure = kept
        sys.path.remove(engine_dir)
        sys.modules.pop("declared", None)
        if declared is not None:
            sys.modules["declared"] = declared
    return server


SERVERS = {
    "xtts": xtts_server,
    "qwen": _load("qwen", "tts_server"),
    "miso": _load("miso", "miso_server"),
    "grok": _load("grok", "grok_server"),
}
# Which engines carry which helper. test_every_copy_is_covered fails when a server gains or loses one, so a new copy
# can't go untested and a renamed one can't drop out unnoticed.
COPIES = {
    "_clone_tokens": ["grok", "miso", "qwen", "xtts"],
    "_slug_id": ["qwen", "xtts"],
    "_safetensors_metadata": ["miso", "qwen", "xtts"],
    "_read_member": ["qwen", "xtts"],
    "_effective_speed": ["miso", "qwen", "xtts"],
}


def _copies(helper: str) -> dict:
    return {engine: getattr(SERVERS[engine], helper) for engine in COPIES[helper]}


def _outcome(call, *args):
    """What a copy answered: its value, or that it refused with ValueError. Any other error fails the test."""
    try:
        return ("value", call(*args))
    except ValueError:
        return ("refused", None)


def _assert_alike(outcomes: dict) -> None:
    first = next(iter(outcomes.values()))
    assert all(outcome == first for outcome in outcomes.values()), outcomes


@pytest.mark.parametrize("helper", sorted(COPIES))
def test_every_copy_is_covered(helper):
    assert sorted(engine for engine, server in SERVERS.items() if hasattr(server, helper)) == COPIES[helper]


# ── ECHO_CLONE_TOKENS ─────────────────────────────────────────────────────────

ENV_TEXT = st.characters(exclude_categories=["Cs"], exclude_characters="\x00")  # what an environment value can hold
CONSUMER_NAMES = st.from_regex(r"[a-z0-9][a-z0-9._-]{0,63}", fullmatch=True)
GOOD_TOKENS = st.text(
    st.characters(min_codepoint=33, max_codepoint=126, exclude_characters=","), min_size=16, max_size=40
)
ENTRIES = st.one_of(
    st.tuples(CONSUMER_NAMES, GOOD_TOKENS).map(":".join),
    st.tuples(
        st.one_of(
            CONSUMER_NAMES, st.sampled_from(["", "Mask", "-mask", ".x", "a" * 65]), st.text(ENV_TEXT, max_size=6)
        ),
        st.one_of(GOOD_TOKENS, st.sampled_from(["", "short", "x" * 15, "x" * 16]), st.text(ENV_TEXT, max_size=20)),
    ).map(":".join),
    CONSUMER_NAMES,
    st.text(ENV_TEXT, max_size=30),
)
SEPARATORS = st.sampled_from([",", " ", "\n", "\t", ", ", ",,", " , ", " ", " "])


@st.composite
def token_lists(draw):
    """An ECHO_CLONE_TOKENS value: good and bad entries, some given twice, between any of the separators."""
    entries = draw(st.lists(ENTRIES, max_size=6))
    if entries:
        entries += draw(st.lists(st.sampled_from(entries), max_size=3))
    return draw(SEPARATORS).join(entries) if draw(st.booleans()) else "".join(e + draw(SEPARATORS) for e in entries)


@given(value=token_lists())
@example(value="argus-mask:0123456789abcdef,agent-composer:0123456789abcdef")  # one token, two consumers
@example(value="argus-mask:0123456789abcdef:with:colons argus-mask:fedcba9876543210")  # one consumer, two tokens
@example(value=":0123456789abcdef,argus-mask,argus-mask:,Argus-Mask:0123456789abcdef")
def test_clone_tokens_are_named_long_enough_and_listed_once_in_every_engine(value):
    answers = {}
    with mock.patch.dict(os.environ, {"ECHO_CLONE_TOKENS": value}):
        for engine, clone_tokens in _copies("_clone_tokens").items():
            server = SERVERS[engine]
            pairs = clone_tokens()  # a malformed entry is skipped: nothing here raises
            listed = [entry for entry in re.split(r"[\s,]+", value) if entry]
            for name, token in pairs:
                assert server._CONSUMER_NAME_RE.fullmatch(name), (engine, name)
                assert len(token) >= server._CLONE_TOKEN_MIN_LEN, (engine, len(token))
                assert f"{name}:{token}" in listed, engine  # an entry of the value, not something made from it
            tokens = [token for _, token in pairs]
            assert len(tokens) == len(set(tokens)), engine
            answers[engine] = pairs
    _assert_alike(answers)


@given(
    pairs=st.lists(st.tuples(CONSUMER_NAMES, GOOD_TOKENS), max_size=6, unique_by=lambda pair: pair[1]), sep=SEPARATORS
)
def test_a_well_formed_token_list_comes_back_whole_and_in_order_in_every_engine(pairs, sep):
    value = sep.join(f"{name}:{token}" for name, token in pairs)
    with mock.patch.dict(os.environ, {"ECHO_CLONE_TOKENS": value}):
        for engine, clone_tokens in _copies("_clone_tokens").items():
            assert clone_tokens() == pairs, engine


# ── companion ids ─────────────────────────────────────────────────────────────

ANY_TEXT = st.one_of(
    st.text(st.characters(exclude_categories=[]), max_size=40),  # surrogates included
    st.text("aZ9 -_./éİß\n", max_size=200),
    st.sampled_from(["", " ", "---", "../../etc", "İstanbul", "a" * 64 + "-b", "-" * 70 + "a"]),
)
FALLBACK_ID = re.compile(
    r"imported-[0-9]+"
)  # what text with nothing usable in it becomes: the time, so two calls differ


@given(text=ANY_TEXT)
def test_slug_id_makes_a_valid_companion_id_and_leaves_one_alone_in_every_engine(text):
    answers = {}
    for engine, slug_id in _copies("_slug_id").items():
        slug = slug_id(text)
        assert SERVERS[engine]._COMPANION_ID_RE.fullmatch(slug), (engine, slug)
        assert slug_id(slug) == slug, engine
        answers[engine] = "the fallback" if FALLBACK_ID.fullmatch(slug) and slug != text.strip().lower() else slug
    _assert_alike(answers)


# ── prompt.safetensors headers ────────────────────────────────────────────────

# Well-formed header with a non-string metadata value. The length prefix must be len(payload): a
# shorter one (the old literal 22) truncates the JSON and only exercises the malformed-header path.
_NON_STRING_METADATA = b'{"__metadata__":{"a":1}}'


@given(data=st.one_of(malformed_prompts(), prompt_files()))
@example(data=(5000).to_bytes(8, "little") + b"[" * 5000)  # nested past the JSON parser's recursion limit
@example(data=(2).to_bytes(8, "little") + b"{}")
@example(data=len(_NON_STRING_METADATA).to_bytes(8, "little") + _NON_STRING_METADATA)
def test_safetensors_metadata_is_a_string_map_or_value_error_in_every_engine(data):
    answers = {engine: _outcome(read, data) for engine, read in _copies("_safetensors_metadata").items()}
    for kind, metadata in answers.values():
        if kind == "value":
            assert isinstance(metadata, dict)
            assert all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    _assert_alike(answers)


def test_well_formed_non_string_metadata_is_not_returned_raw():
    """A header whose metadata value is not a string is parsed whole, then refused or stringified.

    Returning ``{"a": 1}`` would fail the string-map check. A short length prefix never gets here:
    the reader stops at truncated JSON and raises for a malformed header instead.
    """
    payload = _NON_STRING_METADATA
    data = len(payload).to_bytes(8, "little") + payload
    assert json.loads(payload) == {"__metadata__": {"a": 1}}
    assert int.from_bytes(data[:8], "little") == len(payload) == len(data) - 8
    answers = {}
    for engine, read in _copies("_safetensors_metadata").items():
        try:
            metadata = read(data)
        except ValueError as exc:
            assert "malformed header" not in str(exc), (engine, exc)
            answers[engine] = ("refused", None)
        else:
            assert isinstance(metadata, dict), engine
            assert all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()), (engine, metadata)
            answers[engine] = ("value", metadata)
    _assert_alike(answers)


# ── archive members ───────────────────────────────────────────────────────────


@given(data=archives(), limit=st.sampled_from([0, 1, 64, 4096, 2**26]))
@example(data=UNREADABLE["bad CRC"], limit=2**26)
@example(data=UNREADABLE["encrypted"], limit=2**26)
@example(data=UNREADABLE["unknown compression method"], limit=2**26)
@example(data=UNREADABLE["corrupt deflate stream"], limit=2**26)
@example(data=UNREADABLE["corrupt bzip2 stream"], limit=2**26)
@example(data=UNREADABLE["corrupt lzma stream"], limit=2**26)
@example(data=UNREADABLE["truncated member"], limit=2**26)
def test_read_member_reads_a_member_whole_within_its_limit_or_refuses_in_every_engine(data, limit):
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except Exception:
        return  # not a zip at all: what the import route answers then is in each engine's test_properties.py
    for name in sorted(set(archive.namelist())):
        answers = {engine: _outcome(read, archive, name, limit) for engine, read in _copies("_read_member").items()}
        _assert_alike(answers)
        kind, content = answers["xtts"]
        if kind == "value":
            assert len(content) <= limit
            assert content == archive.read(name)  # the whole member, CRC checked


# ── speed ─────────────────────────────────────────────────────────────────────

SPEEDS = st.one_of(
    st.none(),
    st.floats(),
    st.floats(0.5, 2.0),
    st.integers(-3, 3),
    st.sampled_from([0.0, -0.0, 0.7, 1.5, float("nan"), float("inf"), float("-inf"), 5e-324, 1.7976931348623157e308]),
)


@given(speed=SPEEDS)
def test_effective_speed_is_within_the_range_and_one_for_no_usable_speed_in_every_engine(speed):
    for engine, effective_speed in _copies("_effective_speed").items():
        low, high = SERVERS[engine].SPEED_MIN, SERVERS[engine].SPEED_MAX
        assert (low, high) == (0.7, 1.5), engine  # the tts contract's range (argus_echo.contract.tts)
        rate = effective_speed(speed)
        assert low <= rate <= high, (engine, rate)
        if speed is None or not math.isfinite(speed) or speed <= 0:
            assert rate == 1.0, (engine, rate)
        else:
            assert rate == (low if speed < low else high if speed > high else speed), (engine, rate)
