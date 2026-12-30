"""Property tests (hypothesis) for what Qwen reads from an uploaded clone archive and its prompt.safetensors
(smk762/argus-echo#172). The example tests pin the cases someone thought of; these generate the rest.

- ``/clones/import`` answers any upload with one of its documented statuses, and stores nothing it refuses.
- ``_prompt_from_safetensors`` raises only ``ValueError``; what it accepts is one valid prompt item (a finite 1-D
  speaker embedding, and for an ICL prompt 16-codebook codes in range with a transcript);
  ``_prompt_to_safetensors`` round-trips.

torch is stubbed as in test_clones.py, except that a tensor read from an archive keeps its values here, so the
finiteness and range checks see what was uploaded. CI runs a fixed set of examples (conftest.py);
``HYPOTHESIS_PROFILE=deep`` hunts.
"""

import contextlib
import io
import json
import struct
import types
import warnings
import zipfile
from unittest import mock

import numpy as np
import pytest
import test_clones
import tts_server
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from safetensors.numpy import save
from test_clones import FakeItem, FakeS3, FakeTensor, packed

# A fixture set up once for every example of a test: each test below resets what an example changes.
shared_fixture = settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)


def _from_array(array, dtype: str) -> FakeTensor:
    """tts_server._from_array for a FakeTensor that keeps the values, in the range of the torch dtype asked for."""
    if dtype == "float16":
        with np.errstate(over="ignore"):
            array = array.astype(np.float16)
    return FakeTensor(array.shape, floating=array.dtype.kind == "f", dtype=dtype, values=array)


@pytest.fixture
def env():
    s3 = FakeS3()
    with contextlib.ExitStack() as stack:
        stack.enter_context(test_clones.fake_torch())
        stack.enter_context(mock.patch.object(tts_server, "_from_array", _from_array))
        stack.enter_context(mock.patch.object(tts_server, "_get_s3_client", lambda: s3))
        stack.enter_context(mock.patch.object(tts_server, "_clone_cache", tts_server.OrderedDict()))
        yield types.SimpleNamespace(s3=s3, client=TestClient(tts_server.app, raise_server_exceptions=False))


# ── prompt.safetensors ────────────────────────────────────────────────────────

ODD_FLOATS = st.one_of(
    st.sampled_from([0.0, 1.0, -1.0, 1e300, -1e300, 3.5e38, 1e39, 70000.0, float("nan"), float("inf"), float("-inf")]),
    st.floats(),
)
SPK_SHAPES = st.one_of(st.integers(1, 6).map(lambda n: (n,)), st.sampled_from([(0,), (2, 3), (1, 4), (8193,)]))
CODE_SHAPES = st.one_of(
    st.integers(1, 3).map(lambda n: (n, 16)), st.sampled_from([(0, 16), (2, 15), (16,), (1, 1, 16)])
)
FLAGS = st.sampled_from(["true", "false", "true", "false", "True", "1", ""])


@st.composite
def tensors(draw, shapes, dtypes):
    """An array filled with one value and holding one other: floats of any size, codes in and out of the codebook."""
    array = np.zeros(draw(shapes), draw(st.sampled_from(dtypes)))
    if array.size and array.dtype.kind == "f":
        with np.errstate(over="ignore"):  # a value past the dtype's range becomes infinity, which is the point
            array.fill(draw(ODD_FLOATS))
            array.flat[draw(st.integers(0, array.size - 1))] = draw(ODD_FLOATS)
    elif array.size:
        codes = np.full(array.shape, draw(st.integers(0, 2047)), np.int64)
        codes.flat[draw(st.integers(0, array.size - 1))] = draw(st.sampled_from([0, 2047, 2048, -1, 2**31 - 1]))
        array = codes.astype(array.dtype)  # a narrower dtype wraps
    return array


@st.composite
def prompt_files(draw):
    """A well-formed safetensors file that may or may not be a Qwen prompt."""
    arrays, metadata = {}, {}
    if draw(st.integers(0, 9)):
        arrays["ref_spk_embedding"] = draw(tensors(SPK_SHAPES, ["float32", "float32", "float64", "float16", "int64"]))
    if draw(st.booleans()):
        arrays["ref_code"] = draw(tensors(CODE_SHAPES, ["int64", "int64", "int32", "uint8", "float32", "bool"]))
    if draw(st.integers(0, 9)):
        xvec = draw(FLAGS)
        metadata["x_vector_only_mode"] = xvec
        metadata["icl_mode"] = draw(st.one_of(st.just("false" if xvec == "true" else "true"), FLAGS))
    for field, values in (
        ("ref_spk_embedding_dtype", ["float32", "float16", "bfloat16", "float64", "int64", "device"]),
        ("ref_text", ["", "hello there", "x" * (tts_server._MAX_REF_TEXT_CHARS + 1)]),
        ("engine", ["qwen-tts", " Qwen ", "xtts", "miso"]),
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
        st.one_of(st.sampled_from(["__metadata__", "ref_spk_embedding", "ref_code"]), st.text(max_size=4)),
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


def _assert_is_a_qwen_prompt(items) -> None:
    assert isinstance(items, list) and len(items) == 1 and isinstance(items[0], FakeItem)
    item = items[0]
    spk = item.ref_spk_embedding
    assert spk.floating and len(spk.shape) == 1 and 0 < spk.shape[0] <= tts_server._MAX_SPK_EMBEDDING
    assert spk.dtype in tts_server._ARCHIVE_SPK_DTYPES
    assert np.isfinite(test_clones._to_array(spk)[0]).all()
    assert isinstance(item.x_vector_only_mode, bool) and isinstance(item.icl_mode, bool)
    assert item.x_vector_only_mode != item.icl_mode
    assert item.ref_text is None or len(item.ref_text) <= tts_server._MAX_REF_TEXT_CHARS
    if not item.icl_mode:
        assert item.ref_code is None
        return
    code = item.ref_code
    assert not code.floating and len(code.shape) == 2 and code.shape[1] == tts_server._CODEC_CODEBOOKS
    assert 0 < code.numel() <= tts_server._MAX_REF_CODE_NUMEL
    values = test_clones._to_array(code)[0]
    assert values.min() >= 0 and values.max() < tts_server._CODEC_CODEBOOK_SIZE
    assert item.ref_text


def test_prompt_assertion_checks_every_embedding_value():
    spk = FakeTensor((2,), values=np.array([0.0, np.nan], np.float32))
    item = FakeItem(None, spk, True, False)

    with pytest.raises(AssertionError):
        _assert_is_a_qwen_prompt([item])


def test_prompt_assertion_checks_every_code_frame():
    spk = FakeTensor((2,), values=np.array([0.0, 1.0], np.float32))
    code = FakeTensor((2, 16), floating=False, values=np.array([[0] * 16, [2048] * 16], np.int64))
    item = FakeItem(code, spk, False, True, "reference")

    with pytest.raises(AssertionError):
        _assert_is_a_qwen_prompt([item])


@shared_fixture
@given(data=st.one_of(prompt_files(), malformed_prompts()))
@example(data=struct.pack("<Q", 5000) + b"[" * 5000)  # a header nested past the JSON parser's recursion limit
def test_a_prompt_is_refused_with_value_error_or_is_one_valid_prompt_item(env, data):
    try:
        metadata = tts_server.safetensors_metadata(data)
    except ValueError:
        metadata = None
    else:
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    try:
        items = tts_server._prompt_from_safetensors(data)
    except ValueError:
        return
    assert metadata is not None  # the header it read is one safetensors_metadata reads too
    _assert_is_a_qwen_prompt(items)


# Halves of -100..100 hold at most 8 significant bits, the narrowest of the three: exact in float16 (11 bits),
# bfloat16 (8 bits) and float32. A width=16 float such as 75.25 is not exact in bfloat16.
SMALL_FLOATS = st.integers(-100, 100).map(lambda n: n / 2)
REF_TEXT = st.text(st.characters(exclude_categories=["Cs"]), max_size=40)


@st.composite
def prompt_items(draw):
    """What /clone-voice stores: an x-vector prompt, or an ICL prompt with codes and a transcript."""
    size = draw(st.integers(1, 6))
    spk = FakeTensor(
        (size,),
        dtype=draw(st.sampled_from(tts_server._ARCHIVE_SPK_DTYPES)),
        values=np.array(draw(st.lists(SMALL_FLOATS, min_size=size, max_size=size)), np.float32),
    )
    if draw(st.booleans()):
        return FakeItem(None, spk, True, False, draw(st.one_of(st.none(), REF_TEXT)))
    frames = draw(st.integers(1, 3))
    codes = draw(st.lists(st.integers(0, 2047), min_size=frames * 16, max_size=frames * 16))
    code = FakeTensor((frames, 16), floating=False, values=np.array(codes, np.int64).reshape(frames, 16))
    return FakeItem(code, spk, False, True, draw(REF_TEXT.filter(bool)))


@shared_fixture
@given(values=st.lists(SMALL_FLOATS, min_size=1, max_size=6))
def test_the_small_float_strategy_is_exact_in_every_archive_dtype(env, values):
    """bfloat16 keeps 8 significant bits: a value drawn for a bfloat16 round trip must survive one without rounding,
    or test_a_valid_prompt_round_trips asserts equality on a value that changed."""
    assert tts_server._ARCHIVE_SPK_DTYPES == ("float32", "float16", "bfloat16")
    for dtype, keep in (("float16", np.float16), ("bfloat16", None)):
        original = np.array(values, np.float32)
        if keep is None:  # numpy has no bfloat16: round to 8 significant bits, as a cast would
            bits = original.view(np.uint32)
            half = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
            narrowed = ((bits + half) & np.uint32(0xFFFF0000)).view(np.float32)
        else:
            with np.errstate(over="ignore"):
                narrowed = original.astype(keep).astype(np.float32)
        assert np.array_equal(narrowed, original), (dtype, values)


@shared_fixture
@given(item=prompt_items())
def test_a_valid_prompt_round_trips(env, item):
    data = packed([item])
    assert tts_server.safetensors_metadata(data)["engine"] == tts_server._ENGINE
    items = tts_server._prompt_from_safetensors(data)
    _assert_is_a_qwen_prompt(items)
    assert items == [item]


# ── /clones/import ────────────────────────────────────────────────────────────

VALID_PROMPT = save(
    {"ref_spk_embedding": np.ones(8, np.float32)},
    metadata={"format": "qwen-clone", "format_version": "1", "engine": "qwen-tts", "x_vector_only_mode": "true",
              "icl_mode": "false", "ref_spk_embedding_dtype": "float32"},
)  # fmt: skip
SIDECAR_FIELDS = ["name", "companion_id", "num_clips", "total_seconds", "engine", "owner", "ref_text"]
SIDECARS = st.fixed_dictionaries({}, optional=dict.fromkeys(SIDECAR_FIELDS, st.one_of(ODD_JSON, JSON_VALUES)))
META_FILES = st.one_of(
    SIDECARS.map(lambda meta: json.dumps(meta).encode()),
    SIDECARS.map(lambda meta: json.dumps(meta).encode()),
    st.dictionaries(st.text(max_size=4), JSON_VALUES, max_size=3).map(lambda meta: json.dumps(meta).encode()),
    JSON_VALUES.map(lambda value: json.dumps(value).encode()),
    DEEP_JSON,
    st.binary(max_size=40),
    st.just(b"[" + b" " * (tts_server._MAX_META_BYTES + 1) + b"]"),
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


def _import(env, data: bytes, **form):
    return env.client.post("/clones/import", files={"archive": ("a.zip", data, "application/zip")}, data=form)


def _assert_answered(env, response) -> None:
    assert response.status_code in IMPORT_STATUSES, (response.status_code, response.text)
    if response.status_code != 200:
        assert env.s3.objects == {}
        return
    companion_id = response.json()["companion_id"]
    assert tts_server._COMPANION_ID_RE.fullmatch(companion_id)
    assert set(env.s3.objects) == {
        f"voice_clones/{companion_id}/prompt.safetensors",
        f"voice_clones/{companion_id}/meta.json",
    }
    stored = json.loads(env.s3.objects[f"voice_clones/{companion_id}/meta.json"])
    assert stored["companion_id"] == companion_id
    json.dumps(stored, ensure_ascii=False, allow_nan=False).encode("utf-8")  # what any later response must carry


def _deflated(members: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


SOUND = test_clones.archive(VALID_PROMPT)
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
# Sidecar values that were a 500 until #172: an integer too large for a float, and a name that is a lone surrogate.
@example(data=test_clones.archive(VALID_PROMPT, {"num_clips": 10**400}), companion_id="", voice_name="", replace=False)
@example(
    data=test_clones.archive(VALID_PROMPT, {"total_seconds": -(10**400)}),
    companion_id="a",
    voice_name="",
    replace=False,
)
@example(data=test_clones.archive(VALID_PROMPT, {"name": "\ud800"}), companion_id="", voice_name="", replace=False)
@example(data=test_clones.archive(VALID_PROMPT, {"name": "a\udfffb"}), companion_id="a", voice_name="", replace=True)
def test_import_answers_any_archive_with_a_documented_status(env, data, companion_id, voice_name, replace):
    env.s3.objects.clear()
    tts_server._clone_cache.clear()
    form = {"companion_id": companion_id, "voice_name": voice_name, "replace": str(replace).lower()}
    _assert_answered(env, _import(env, data, **form))


@shared_fixture
@given(data=st.binary(max_size=400))
@example(data=b"PK\x05\x06" + bytes(18))  # an empty zip
def test_import_refuses_bytes_that_are_no_clone_archive(env, data):
    env.s3.objects.clear()
    response = _import(env, data)
    assert response.status_code == 422, (response.status_code, response.text)
    assert env.s3.objects == {}


def test_the_archive_strategy_makes_archives_that_import(env):
    """The strategies above are built around this archive: if it stopped importing, they would test nothing."""
    response = _import(env, test_clones.archive(VALID_PROMPT, {"name": "Alice"}))
    assert response.status_code == 200, response.text
    assert response.json()["companion_id"] == "alice"


@pytest.mark.parametrize("why", sorted(UNREADABLE))
def test_an_unreadable_archive_is_422_and_stores_nothing(env, why):
    response = _import(env, UNREADABLE[why])
    assert response.status_code == 422, (why, response.status_code, response.text)
    assert env.s3.objects == {}


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_member_that_is_not_stored_or_deflated_is_refused(env, method):
    """zipfile can't bound reading a bzip2 or LZMA member, so the size caps would not hold for one. A sound archive
    in either method is refused; Qwen's own downloads are deflated."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        zf.writestr("prompt.safetensors", VALID_PROMPT)
    response = _import(env, buf.getvalue())
    assert response.status_code == 422, (response.status_code, response.text)
    assert "prompt.safetensors uses an unsupported zip compression method" in response.json()["error"]
    assert env.s3.objects == {}
