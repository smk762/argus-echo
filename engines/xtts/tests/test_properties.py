"""Property tests (hypothesis) for what XTTS reads from a caller: an uploaded clone archive, its prompt.safetensors,
and the VAD timestamps a reference clip is cut by (smk762/argus-echo#172). The example tests pin the cases someone
thought of; these generate the rest.

- ``/clones/import`` answers any upload with one of its documented statuses, and stores nothing it refuses.
- ``_prompt_from_safetensors`` raises only ``ValueError``; what it accepts is finite float32 of XTTS-v2's shapes;
  ``_prompt_to_safetensors`` round-trips.
- ``_padded_spans`` returns sorted, non-empty ranges inside the clip that don't overlap, and loses no padded speech.

Runs without torch, as test_clone_archive.py does: numpy arrays play the latents. CI runs a fixed set of examples
(conftest.py); ``HYPOTHESIS_PROFILE=deep`` hunts.
"""

import io
import json
import struct
import warnings
import zipfile

import numpy as np
import pytest
import xtts_server as xs
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from safetensors.numpy import save
from test_clone_archive import _import, _zip, env  # noqa: F401  (env is a fixture)

# A fixture set up once for every example of a test: each test below resets what an example changes.
shared_fixture = settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)

# ── prompt.safetensors ────────────────────────────────────────────────────────

ODD_FLOATS = st.one_of(
    st.sampled_from([0.0, 1.0, -1.0, 1e300, -1e300, 3.5e38, 1e39, float("nan"), float("inf"), float("-inf")]),
    st.floats(),
)
GPT_SHAPES = st.one_of(
    st.integers(1, 3).map(lambda t: (1, t, 1024)),
    st.sampled_from([(1, 1025, 1024), (2, 1, 1024), (1, 1, 512), (1, 1024), (1024,), (0,), (1, 0, 1024)]),
)
SPK_SHAPES = st.sampled_from([(1, 512, 1), (1, 512, 1), (1, 512, 1), (512,), (1, 256, 1), (1, 512, 2), (0,)])
ENGINE_METADATA = st.sampled_from([None, {"engine": "xtts"}, {"engine": " XTTS "}, {"engine": "miso"}, {"format": "x"}])


@st.composite
def tensors(draw, shapes):
    """An array of one of the dtypes a safetensors file can carry, filled with one value and holding one other."""
    array = np.zeros(draw(shapes), draw(st.sampled_from(["float32", "float32", "float64", "float16", "int32"])))
    if array.size and array.dtype.kind == "f":
        with np.errstate(over="ignore"):  # a value past the dtype's range becomes infinity, which is the point
            array.fill(draw(ODD_FLOATS))
            array.flat[draw(st.integers(0, array.size - 1))] = draw(ODD_FLOATS)
    elif array.size and array.dtype.kind == "i":
        info = np.iinfo(array.dtype)
        values = st.integers(int(info.min), int(info.max))
        fill = draw(values)
        array.fill(fill)
        array.flat[draw(st.integers(0, array.size - 1))] = draw(values.filter(lambda v: v != fill))
    return array


@shared_fixture
@given(array=tensors(st.just((8,))).filter(lambda a: a.dtype.kind == "i"))
def test_integer_tensors_hold_one_value_and_one_other(array):
    """Integer dtypes get the same uniform fill plus one differing element as float dtypes (the int32 draw was dead).

    Only integer arrays reach the body: the assertion used to sit under an `if`, so a strategy that stopped drawing
    them would have passed. Now it fails the filter's health check instead."""
    assert array.dtype.kind == "i"
    assert len(np.unique(array)) == 2


@st.composite
def prompt_files(draw):
    """A well-formed safetensors file that may or may not be an XTTS prompt."""
    arrays = {}
    if draw(st.integers(0, 9)):
        arrays["gpt_cond_latent"] = draw(tensors(GPT_SHAPES))
    if draw(st.integers(0, 9)):
        arrays["speaker_embedding"] = draw(tensors(SPK_SHAPES))
    if not draw(st.integers(0, 9)):
        arrays["ref_audio"] = draw(tensors(st.just((4,))))
    return save(arrays, metadata=draw(ENGINE_METADATA))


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
        st.one_of(st.sampled_from(["__metadata__", "gpt_cond_latent", "speaker_embedding"]), st.text(max_size=4)),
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


def _assert_is_an_xtts_prompt(prompt: dict) -> None:
    assert set(prompt) == set(xs._LATENT_KEYS)
    gpt, spk = prompt["gpt_cond_latent"], prompt["speaker_embedding"]
    assert spk.shape == (1, xs._SPEAKER_EMBEDDING_DIM, 1)
    assert gpt.ndim == 3 and gpt.shape[0] == 1 and gpt.shape[2] == xs._GPT_LATENT_DIM
    assert 1 <= gpt.shape[1] <= xs._MAX_GPT_LATENT_LEN
    for array in (gpt, spk):
        assert array.dtype == np.float32
        assert np.isfinite(array).all()


def _prompt_file(gpt, spk) -> bytes:
    return save({"gpt_cond_latent": gpt, "speaker_embedding": spk}, metadata={"engine": "xtts"})


@shared_fixture
@given(data=st.one_of(prompt_files(), malformed_prompts()))
# A float64 latent past float32's range: finite as uploaded, infinity once stored. It was accepted until #172.
@example(data=_prompt_file(np.zeros((1, 1, 1024), np.float32), np.full((1, 512, 1), 1e300, np.float64)))
@example(data=_prompt_file(np.full((1, 1, 1024), -1e39, np.float64), np.zeros((1, 512, 1), np.float32)))
@example(data=struct.pack("<Q", 5000) + b"[" * 5000)  # a header nested past the JSON parser's recursion limit
def test_a_prompt_is_refused_with_value_error_or_is_finite_float32_of_the_exact_shape(env, data):  # noqa: F811
    try:
        metadata = xs.safetensors_metadata(data)
    except ValueError:
        metadata = None
    else:
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    try:
        prompt = xs._prompt_from_safetensors(data)
    except ValueError:
        return
    assert metadata is not None  # the header it read is one safetensors_metadata reads too
    _assert_is_an_xtts_prompt(prompt)


@shared_fixture
@given(
    length=st.integers(1, 3),
    fill=st.floats(-1e6, 1e6, width=32),
    spot=st.floats(-1e6, 1e6, width=32),
    at=st.integers(0, 511),
)
def test_a_valid_prompt_round_trips(env, length, fill, spot, at):  # noqa: F811
    gpt = np.full((1, length, xs._GPT_LATENT_DIM), fill, np.float32)
    spk = np.full((1, xs._SPEAKER_EMBEDDING_DIM, 1), spot, np.float32)
    gpt[0, length - 1, at], spk[0, at, 0] = spot, fill
    data = xs._prompt_to_safetensors({"gpt_cond_latent": gpt, "speaker_embedding": spk})
    assert xs.safetensors_metadata(data)["engine"] == "xtts"
    prompt = xs._prompt_from_safetensors(data)
    _assert_is_an_xtts_prompt(prompt)
    assert np.array_equal(prompt["gpt_cond_latent"], gpt) and np.array_equal(prompt["speaker_embedding"], spk)


# ── /clones/import ────────────────────────────────────────────────────────────

VALID_PROMPT = save(
    {"gpt_cond_latent": np.ones((1, 2, 1024), np.float32), "speaker_embedding": np.ones((1, 512, 1), np.float32)},
    metadata={"format": "xtts-clone", "format_version": "1", "engine": "xtts"},
)
SIDECAR_FIELDS = ["name", "companion_id", "num_clips", "total_seconds", "engine", "owner", "ref_text"]
SIDECARS = st.fixed_dictionaries({}, optional=dict.fromkeys(SIDECAR_FIELDS, st.one_of(ODD_JSON, JSON_VALUES)))
META_FILES = st.one_of(
    SIDECARS.map(lambda meta: json.dumps(meta).encode()),
    SIDECARS.map(lambda meta: json.dumps(meta).encode()),
    st.dictionaries(st.text(max_size=4), JSON_VALUES, max_size=3).map(lambda meta: json.dumps(meta).encode()),
    JSON_VALUES.map(lambda value: json.dumps(value).encode()),
    DEEP_JSON,
    st.binary(max_size=40),
    st.just(b"[" + b" " * (xs._MAX_META_BYTES + 1) + b"]"),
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


def _assert_answered(env, response) -> None:  # noqa: F811
    assert response.status_code in IMPORT_STATUSES, (response.status_code, response.text)
    if response.status_code != 200:
        assert env.s3.objects == {}
        return
    companion_id = response.json()["companion_id"]
    assert xs._COMPANION_ID_RE.fullmatch(companion_id)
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
def test_import_answers_any_archive_with_a_documented_status(env, data, companion_id, voice_name, replace):  # noqa: F811
    env.s3.objects.clear()
    xs._clone_cache.clear()
    form = {"companion_id": companion_id, "voice_name": voice_name, "replace": str(replace).lower()}
    _assert_answered(env, _import(env, data, **form))


@shared_fixture
@given(data=st.binary(max_size=400))
@example(data=b"PK\x05\x06" + bytes(18))  # an empty zip
def test_import_refuses_bytes_that_are_no_clone_archive(env, data):  # noqa: F811
    env.s3.objects.clear()
    response = _import(env, data)
    assert response.status_code == 422, (response.status_code, response.text)
    assert env.s3.objects == {}


def test_the_archive_strategy_makes_archives_that_import(env):  # noqa: F811
    """The strategies above are built around this archive: if it stopped importing, they would test nothing."""
    response = _import(env, _zip({"prompt.safetensors": VALID_PROMPT, "meta.json": json.dumps({"name": "Alice"})}))
    assert response.status_code == 200, response.text
    assert response.json()["companion_id"] == "alice"


@pytest.mark.parametrize("why", sorted(UNREADABLE))
def test_an_unreadable_archive_is_422_and_stores_nothing(env, why):  # noqa: F811
    response = _import(env, UNREADABLE[why])
    assert response.status_code == 422, (why, response.status_code, response.text)
    assert env.s3.objects == {}


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_a_member_that_is_not_stored_or_deflated_is_refused(env, method):  # noqa: F811
    """zipfile can't bound reading a bzip2 or LZMA member, so the size caps would not hold for one. A sound archive
    in either method is refused; XTTS's own downloads are deflated."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        zf.writestr("prompt.safetensors", VALID_PROMPT)
    response = _import(env, buf.getvalue())
    assert response.status_code == 422, (response.status_code, response.text)
    assert "prompt.safetensors uses an unsupported zip compression method" in response.json()["error"]
    assert env.s3.objects == {}


# ── reference-clip speech spans ───────────────────────────────────────────────

SECONDS = st.floats(-2, 30)


@given(
    stamps=st.lists(st.tuples(SECONDS, SECONDS), max_size=8),
    pad=st.floats(0, 3),
    rate=st.sampled_from([1, 7, 100, 16000, 24000]),
    total=st.integers(0, 24000 * 30),
)
def test_padded_spans_are_sorted_non_empty_inside_the_clip_and_do_not_overlap(stamps, pad, rate, total):
    spans = xs._padded_spans([{"start": start, "end": end} for start, end in stamps], pad, rate, total)
    last_end = 0
    for start, end in spans:
        assert last_end <= start < end <= total
        last_end = end


@given(
    stamps=st.lists(st.tuples(SECONDS, st.floats(0, 5)), max_size=6),
    pad=st.floats(0, 3),
    rate=st.sampled_from([1, 7, 100]),
    total=st.integers(0, 3000),
)
def test_padded_spans_keep_every_padded_sample_once(stamps, pad, rate, total):
    """VAD timestamps come in order. Each one's padded range, cut to the clip, is in the output exactly once."""
    ordered = sorted((start, start + length) for start, length in stamps)
    spans = xs._padded_spans([{"start": start, "end": end} for start, end in ordered], pad, rate, total)
    wanted: set[int] = set()
    for start, end in ordered:
        wanted.update(range(max(0, int((start - pad) * rate)), min(total, int((end + pad) * rate))))
    emitted = [sample for start, end in spans for sample in range(start, end)]
    assert len(emitted) == len(set(emitted))
    assert set(emitted) == wanted
