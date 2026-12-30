"""Property tests (hypothesis) for what Miso reads from an uploaded clone archive and its prompt.safetensors
(smk762/argus-echo#172). The example tests pin the cases someone thought of; these generate the rest.

- ``/clones/import`` answers any upload with one of its documented statuses, and stores nothing it refuses.
- ``_prompt_from_safetensors`` raises only ``ValueError``; what it accepts is a non-empty float32 ``ref_audio`` with
  a positive sample rate; ``_prompt_to_safetensors`` round-trips.

Storage is Miso's local backend in a temporary directory, as in test_clone_pipeline.py. CI runs a fixed set of
examples (conftest.py); ``HYPOTHESIS_PROFILE=deep`` hunts.
"""

import io
import json
import shutil
import struct
import tracemalloc
import types
import warnings
import zipfile
from unittest import mock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from safetensors.numpy import save

import miso_server as srv

# A fixture set up once for every example of a test: each test below resets what an example changes.
shared_fixture = settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)


@pytest.fixture
def env(tmp_path):
    storage = srv.LocalStorage(str(tmp_path), "http://x")
    with mock.patch.object(srv, "_storage", storage):
        srv._clone_cache.clear()

        def reset():
            shutil.rmtree(tmp_path / "voice_clones", ignore_errors=True)
            srv._clone_cache.clear()

        client = TestClient(srv.app, raise_server_exceptions=False)
        yield types.SimpleNamespace(storage=storage, client=client, reset=reset)
        srv._clone_cache.clear()


def _stored(env) -> set:
    return set(env.storage.list_keys("voice_clones/"))


# ── prompt.safetensors ────────────────────────────────────────────────────────

ODD_FLOATS = st.one_of(
    st.sampled_from([0.0, 1.0, -1.0, 1e300, -1e300, 3.5e38, 1e39, float("nan"), float("inf"), float("-inf")]),
    st.floats(),
)
AUDIO_SHAPES = st.one_of(st.integers(1, 8).map(lambda n: (n,)), st.sampled_from([(0,), (), (1, 4), (2, 0)]))


def _cast_pair(dtype, fill, other, size):
    """Cast *fill* and *other* into *dtype*. An array that can hold two elements gets a different override."""
    fill = np.array(fill).astype(dtype)
    other = np.array(other).astype(dtype)
    if size > 1 and other == fill:
        if dtype.kind == "b":
            other = np.array(not bool(fill)).astype(dtype)
        elif dtype.kind in "iu":
            info = np.iinfo(dtype)
            other = np.array(info.min if int(fill) != info.min else info.max).astype(dtype)
        else:  # a float or complex dtype has no iinfo; 0 and 1 are both exact in every one
            other = np.array(0 if fill != 0 else 1).astype(dtype)
    return fill, other


def test_cast_pair_gives_a_different_override_in_every_dtype():
    """Two equal draws in a float dtype reached np.iinfo, which raises ValueError for anything but an integer."""
    for name in ("bool", "int8", "uint8", "int32", "int64", "float16", "float32", "float64", "complex64"):
        dtype = np.dtype(name)
        for value in (0, 1):
            fill, other = _cast_pair(dtype, value, value, size=4)
            assert fill.dtype == other.dtype == dtype and other != fill, (name, value)
        fill, other = _cast_pair(dtype, 1, 1, size=1)  # one element: nothing to override
        assert other == fill


@st.composite
def tensors(draw, shapes):
    """An array of one of the dtypes a safetensors file can carry, filled with one value and holding one other."""
    dtype = draw(st.sampled_from(["float32", "float32", "float64", "float16", "int16", "bool"]))
    array = np.zeros(draw(shapes), dtype)
    if not array.size:
        return array
    if array.dtype.kind == "f":
        with np.errstate(over="ignore"):  # a value past the dtype's range becomes infinity, which is the point
            array.fill(draw(ODD_FLOATS))
            array.flat[draw(st.integers(0, array.size - 1))] = draw(ODD_FLOATS)
    else:
        # int16 and bool: the same fill and one other element, cast into the dtype so they stay in range.
        if array.dtype.kind == "b":
            drawn = st.booleans()
        else:
            info = np.iinfo(array.dtype)
            drawn = st.integers(int(info.min), int(info.max))
        fill, other = _cast_pair(array.dtype, draw(drawn), draw(drawn), array.size)
        array.fill(fill)
        array.flat[draw(st.integers(0, array.size - 1))] = other
    return array


@st.composite
def prompt_files(draw):
    """A well-formed safetensors file that may or may not be a Miso prompt."""
    arrays, metadata = {}, {}
    if draw(st.integers(0, 9)):
        arrays["ref_audio"] = draw(tensors(AUDIO_SHAPES))
    if not draw(st.integers(0, 9)):
        arrays["speaker_embedding"] = draw(tensors(st.just((4,))))
    for field, values in (
        ("speaker", ["0", "1", "-1", " 2 ", "x", "999999999", "1234567890", "1e3", ""]),
        ("sample_rate", ["24000", "16000", "1", "0", "-5", "abc", "999999999", "24000.0"]),
        ("ref_text", ["", "hello there", "x" * 5000]),
        ("engine", ["miso", "xtts", "qwen-tts"]),
    ):
        if draw(st.booleans()):
            metadata[field] = draw(st.sampled_from(values))
    return save(arrays, metadata=metadata)


# Values a sidecar or a header has no business holding: an integer too large for a float, a lone surrogate (valid
# JSON, not encodable as UTF-8), numbers past their documented range, another engine's name.
ODD_JSON = st.sampled_from(
    [10**400, -(10**400), 86401, 1001, -1, float("nan"), float("inf"), "\ud800", "a\udfffb", " ", "../../etc", "miso",
     "xtts", "qwen-tts", "true"]
)  # fmt: skip
JSON_SCALARS = st.one_of(st.none(), st.booleans(), st.integers(-10, 2000), st.floats(), st.text(max_size=12), ODD_JSON)
JSON_VALUES = st.recursive(
    JSON_SCALARS,
    lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=4), inner, max_size=3)),
    max_leaves=6,
)
# JSON nested past the parser's recursion limit: json.loads raises RecursionError, not ValueError.
DEEP_JSON = st.builds(lambda opener, depth: opener * depth, st.sampled_from([b"[", b'{"a":']), st.integers(900, 60000))
TENSOR_ENTRIES = st.fixed_dictionaries(
    {
        "dtype": st.sampled_from(["F32", "F64", "F16", "I64", "BOOL", "nope"]),
        "shape": st.lists(st.integers(-1, 2**40), max_size=4),
        "data_offsets": st.lists(st.integers(-1, 2**40), min_size=1, max_size=3),
    }
)
HEADERS = st.one_of(
    st.dictionaries(
        st.one_of(st.sampled_from(["__metadata__", "ref_audio"]), st.text(max_size=4)),
        st.one_of(TENSOR_ENTRIES, JSON_VALUES),
        max_size=4,
    ).map(lambda header: json.dumps(header).encode()),
    JSON_VALUES.map(lambda value: json.dumps(value).encode()),
    DEEP_JSON,
    st.binary(max_size=40),
)


@st.composite
def malformed_prompts(draw):
    """Bytes that claim to be a safetensors file: any length prefix, any header, any body, or a real file with bytes
    changed or cut off."""
    kind = draw(st.integers(0, 3))
    if kind == 0:
        return draw(st.binary(max_size=64))
    if kind == 1:
        return struct.pack("<Q", draw(st.integers(0, 2**64 - 1))) + draw(HEADERS) + draw(st.binary(max_size=32))
    if kind == 2:
        header = draw(HEADERS)
        return struct.pack("<Q", len(header)) + header + draw(st.binary(max_size=32))
    data = bytearray(draw(prompt_files()))
    for position, value in draw(st.lists(st.tuples(st.integers(0, 400), st.integers(0, 255)), max_size=4)):
        data[position % len(data)] = value
    return bytes(data[: len(data) - draw(st.sampled_from([0, 0, 1, 7, 64]))])


def _assert_is_a_miso_prompt(prompt: dict) -> None:
    assert set(prompt) == {"ref_audio", "ref_text", "speaker", "sample_rate", "engine"}
    audio = prompt["ref_audio"]
    assert torch.is_tensor(audio) and audio.dtype == torch.float32
    assert audio.ndim >= 1 and audio.numel() > 0
    assert type(prompt["sample_rate"]) is int and prompt["sample_rate"] > 0
    assert type(prompt["speaker"]) is int
    assert isinstance(prompt["ref_text"], str)
    assert prompt["engine"] == "miso"


@given(data=st.one_of(prompt_files(), malformed_prompts()), fallback=st.one_of(st.just(""), JSON_VALUES))
@example(data=struct.pack("<Q", 5000) + b"[" * 5000, fallback="")  # nested past the JSON parser's recursion limit
def test_a_prompt_is_refused_with_value_error_or_is_a_non_empty_float32_clip(data, fallback):
    try:
        metadata = srv.safetensors_metadata(data)
    except ValueError:
        metadata = None
    else:
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    try:
        prompt = srv._prompt_from_safetensors(data, fallback)
    except ValueError:
        return
    assert metadata is not None  # the header it read is one safetensors_metadata reads too
    _assert_is_a_miso_prompt(prompt)


@given(
    samples=st.lists(st.floats(-1, 1, width=32), min_size=1, max_size=16),
    text=st.text(st.characters(exclude_categories=["Cs"]), max_size=40),
    speaker=st.integers(0, 9),
    rate=st.sampled_from([8000, 16000, 24000, 48000]),
)
def test_a_valid_prompt_round_trips(samples, text, speaker, rate):
    prompt = {"ref_audio": torch.tensor(samples), "ref_text": text, "speaker": speaker, "sample_rate": rate}
    data = srv._prompt_to_safetensors(prompt)
    assert srv.safetensors_metadata(data)["engine"] == "miso"
    loaded = srv._prompt_from_safetensors(data)
    _assert_is_a_miso_prompt(loaded)
    assert torch.equal(loaded.pop("ref_audio"), prompt.pop("ref_audio"))
    assert loaded == {**prompt, "engine": "miso"}


# ── /clones/import ────────────────────────────────────────────────────────────

VALID_PROMPT = save(
    {"ref_audio": np.linspace(-0.5, 0.5, 2400, dtype=np.float32)},
    metadata={"format": "miso-clone", "format_version": "1", "engine": "miso", "speaker": "0", "sample_rate": "24000",
              "ref_text": "hello there"},
)  # fmt: skip
SIDECAR_FIELDS = [
    "name",
    "companion_id",
    "num_clips",
    "total_seconds",
    "engine",
    "owner",
    "ref_text",
    "temperature",
    "topk",
]
SIDECARS = st.fixed_dictionaries({}, optional=dict.fromkeys(SIDECAR_FIELDS, st.one_of(ODD_JSON, JSON_VALUES)))
META_FILES = st.one_of(
    SIDECARS.map(lambda meta: json.dumps(meta).encode()),
    SIDECARS.map(lambda meta: json.dumps(meta).encode()),
    st.dictionaries(st.text(max_size=4), JSON_VALUES, max_size=3).map(lambda meta: json.dumps(meta).encode()),
    JSON_VALUES.map(lambda value: json.dumps(value).encode()),
    DEEP_JSON,
    st.binary(max_size=40),
    st.just(b"[" + b" " * (srv._MAX_META_BYTES + 1) + b"]"),
)
MEMBER_NAMES = st.sampled_from(
    ["prompt.safetensors", "prompt.safetensors", "meta.json", "meta.json", "prompt.pt", "voice/prompt.safetensors",
     "a/b/meta.json", "notes.txt"]
)  # fmt: skip
# Where a central directory entry keeps each field: (offset, struct format).
DIRECTORY_FIELDS = {
    "version": (6, "<H"), "flags": (8, "<H"), "method": (10, "<H"), "crc": (16, "<I"), "compressed": (20, "<I"),
    "size": (24, "<I"), "offset": (42, "<I"),
}  # fmt: skip
FIELD_VALUES = st.one_of(
    # flags: 1 encrypted, 8 data descriptor, 0x41 strong encryption; methods: 12 bzip2, 14 lzma, 93 zstd, 99 AES.
    st.sampled_from([0, 1, 8, 12, 14, 0x41, 93, 99, 0x800, 0xFFFF, 2**26 + 1, 2**31, 2**32 - 1]),
    st.integers(0, 2**32 - 1),
)
EDITS = st.one_of(
    st.tuples(st.sampled_from(sorted(DIRECTORY_FIELDS)), st.integers(0, 30), FIELD_VALUES),
    st.tuples(st.just("byte"), st.integers(0, 2**20), st.integers(1, 255)),
)


def _member_content(name: str):
    if name.endswith("prompt.safetensors"):
        return st.one_of(
            st.just(VALID_PROMPT), st.just(VALID_PROMPT), st.just(VALID_PROMPT), prompt_files(), malformed_prompts()
        )
    if name.endswith("meta.json"):
        return META_FILES
    return st.binary(max_size=40)


def _directory_entries(data: bytes) -> list[int]:
    """Offsets of the central directory's entries in a zip this file wrote."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        position, count = z.start_dir, len(z.infolist())
    entries = []
    for _ in range(count):
        entries.append(position)
        position += 46 + sum(struct.unpack_from("<HHH", data, position + 28))
    return entries


def _set_field(archive: bytes, entry: int, field: str, value: int) -> bytes:
    """*archive* with one field of the directory entry at offset *entry* set to *value* (cut to the field's width)."""
    data = bytearray(archive)
    offset, fmt = DIRECTORY_FIELDS[field]
    struct.pack_into(fmt, data, entry + offset, value % (1 << 8 * struct.calcsize(fmt)))
    return bytes(data)


def _rewritten(archive: bytes, field: str, value: int) -> bytes:
    """A sound *archive* with one field of its first directory entry set to *value*."""
    return _set_field(archive, _directory_entries(archive)[0], field, value)


def _far_member(archive: bytes) -> bytes:
    """A one-member *archive* whose zip64 field puts the member at offset 2**63, past what a seek can take."""
    directory, end = archive.index(b"PK\x01\x02"), archive.rindex(b"PK\x05\x06")
    entry, tail = bytearray(archive[directory:end]), bytearray(archive[end:])
    entry[30:32] = struct.pack("<H", 12)  # the extra field's length
    entry[42:46] = b"\xff" * 4  # the offset is in the zip64 field
    entry += struct.pack("<HHQ", 1, 8, 2**63)
    tail[12:16] = struct.pack("<I", len(entry))
    return archive[:directory] + bytes(entry) + bytes(tail)


@st.composite
def archives(draw):
    """A clone archive, sound or not: duplicate and nested names, extra entries, any meta.json and prompt, then
    directory fields rewritten (the encrypted flag, the compression method, the CRC, the size claims), bytes changed
    anywhere, and the end cut off."""
    methods = st.sampled_from([zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
    members = draw(
        st.one_of(
            st.tuples(st.tuples(st.just("prompt.safetensors"), methods), st.tuples(st.just("meta.json"), methods)),
            st.lists(st.tuples(MEMBER_NAMES, methods), max_size=4),
        )
    )
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns about a duplicate name, which is one of the cases
        with zipfile.ZipFile(buf, "w") as zf:
            for name, method in members:
                zf.writestr(zipfile.ZipInfo(name), draw(_member_content(name)), compress_type=method)
            for number in range(draw(st.sampled_from([0, 0, 0, 0, 12, 17]))):
                zf.writestr(f"extra-{number}", b"")
    data = buf.getvalue()
    entries = _directory_entries(data)
    for what, where, value in draw(st.one_of(st.just([]), st.lists(EDITS, max_size=3))):
        if what == "byte":
            data = data[: where % len(data)] + bytes([data[where % len(data)] ^ value]) + data[where % len(data) + 1 :]
        elif entries:
            data = _set_field(data, entries[where % len(entries)], what, value)
    return data[: len(data) - draw(st.sampled_from([0, 0, 0, 0, 0, 0, 1, 9, 30, 200]))]


FORM_TEXT = st.one_of(st.just(""), st.text(st.characters(exclude_categories=["Cs"]), max_size=80))
# What the import route answers: stored, another consumer's clone, the id is taken, too large, refused.
IMPORT_STATUSES = {200, 404, 409, 413, 422}


def _zip(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _import(env, data: bytes, **form):
    return env.client.post("/clones/import", files={"archive": ("a.zip", data, "application/zip")}, data=form)


def _assert_answered(env, response) -> None:
    assert response.status_code in IMPORT_STATUSES, (response.status_code, response.text)
    if response.status_code != 200:
        assert _stored(env) == set()
        return
    companion_id = response.json()["companion_id"]
    assert srv._COMPANION_ID_RE.fullmatch(companion_id)
    assert _stored(env) == {f"voice_clones/{companion_id}/prompt.safetensors", f"voice_clones/{companion_id}/meta.json"}
    stored = json.loads(env.storage.get(f"voice_clones/{companion_id}/meta.json"))
    assert stored["companion_id"] == companion_id
    json.dumps(stored, ensure_ascii=False, allow_nan=False).encode("utf-8")  # what any later response must carry


def _deflated(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


SOUND = _zip({"prompt.safetensors": VALID_PROMPT})
# Archives the route answered with a 500 until #172, each for another error zipfile or a decompressor raises.
UNREADABLE = {
    "bad CRC": _rewritten(SOUND, "crc", 0),
    "encrypted": _rewritten(SOUND, "flags", 1),
    "unknown compression method": _rewritten(SOUND, "method", 99),
    "corrupt deflate stream": _rewritten(SOUND, "method", zipfile.ZIP_DEFLATED),
    "corrupt bzip2 stream": _rewritten(SOUND, "method", zipfile.ZIP_BZIP2),
    "corrupt lzma stream": _rewritten(SOUND, "method", zipfile.ZIP_LZMA),
    "truncated member": _rewritten(_deflated({"prompt.safetensors": VALID_PROMPT}), "compressed", 100),
    "zip version this build can't read": _rewritten(SOUND, "version", 0xFFFF),
    "member offset too large to seek to": _far_member(SOUND),
}


@shared_fixture
@given(data=archives(), companion_id=FORM_TEXT, voice_name=FORM_TEXT, replace=st.booleans())
@example(data=UNREADABLE["bad CRC"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["encrypted"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["unknown compression method"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["corrupt deflate stream"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["corrupt bzip2 stream"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["corrupt lzma stream"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["truncated member"], companion_id="", voice_name="", replace=False)
@example(data=UNREADABLE["zip version this build can't read"], companion_id="", voice_name="", replace=False)
# Sidecar values that were a 500 until #172: a sampling default that is an integer too large for a float, and a name
# that is a lone surrogate.
@example(
    data=_zip({"prompt.safetensors": VALID_PROMPT, "meta.json": json.dumps({"name": "\ud800"})}),
    companion_id="",
    voice_name="",
    replace=False,
)
@example(
    data=_zip({"prompt.safetensors": VALID_PROMPT, "meta.json": json.dumps({"name": "a\udfffb"})}),
    companion_id="a",
    voice_name="",
    replace=True,
)
@example(
    data=_zip({"prompt.safetensors": VALID_PROMPT, "meta.json": json.dumps({"topk": 10**400})}),
    companion_id="",
    voice_name="",
    replace=False,
)
@example(
    data=_zip({"prompt.safetensors": VALID_PROMPT, "meta.json": json.dumps({"temperature": -(10**400)})}),
    companion_id="a",
    voice_name="",
    replace=False,
)
def test_import_answers_any_archive_with_a_documented_status(env, data, companion_id, voice_name, replace):
    env.reset()
    form = {"companion_id": companion_id, "voice_name": voice_name, "replace": str(replace).lower()}
    _assert_answered(env, _import(env, data, **form))


@shared_fixture
@given(data=st.binary(max_size=400))
@example(data=b"PK\x05\x06" + bytes(18))  # an empty zip
def test_import_refuses_bytes_that_are_no_clone_archive(env, data):
    env.reset()
    response = _import(env, data)
    assert response.status_code == 422, (response.status_code, response.text)
    assert _stored(env) == set()


def test_the_archive_strategy_makes_archives_that_import(env):
    """The strategies above are built around this archive: if it stopped importing, they would test nothing."""
    response = _import(env, _zip({"prompt.safetensors": VALID_PROMPT, "meta.json": json.dumps({"name": "Alice"})}))
    assert response.status_code == 200, response.text
    assert response.json()["companion_id"] == "alice"


@pytest.mark.parametrize("why", sorted(UNREADABLE))
def test_an_unreadable_archive_is_422_and_stores_nothing(env, why):
    response = _import(env, UNREADABLE[why])
    assert response.status_code == 422, (why, response.status_code, response.text)
    assert _stored(env) == set()


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_member_that_is_not_stored_or_deflated_is_refused(env, method):
    """zipfile can't bound reading a bzip2 or LZMA member, so the size caps would not hold for one. A sound archive
    in either method is refused; Miso's own downloads are deflated."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        zf.writestr("prompt.safetensors", VALID_PROMPT)
    response = _import(env, buf.getvalue())
    assert response.status_code == 422, (response.status_code, response.text)
    assert "prompt.safetensors uses an unsupported zip compression method" in response.json()["error"]
    assert _stored(env) == set()


def test_a_deflated_member_is_not_inflated_past_its_cap(env):
    """A member's declared size can be wrong. The member is read as far as its cap (meta.json's, 1 MiB), not whole."""
    members = {"meta.json": bytes(64 * 1024 * 1024), "prompt.safetensors": VALID_PROMPT}
    archive = _rewritten(_deflated(members), "size", 10)
    assert len(archive) < 1024 * 1024
    tracemalloc.start()
    try:
        response = _import(env, archive)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert response.status_code == 422, (response.status_code, response.text)
    assert peak < 16 * 1024 * 1024, peak
    assert _stored(env) == set()
