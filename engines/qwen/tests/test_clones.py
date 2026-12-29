"""Clone management (/clones, download, delete, import), /clone-voice's meta.json and upload cap,
the prompt.pt validation, and /analyze-clips.

torch is stubbed: its load/save become JSON, and tensors are FakeTensor, so _load_prompt and
_validate_prompt run for real against a stand-in VoiceClonePromptItem. S3 is an in-memory fake.
"""

import asyncio
import contextlib
import datetime
import io
import json
import os
import sys
import threading
import types
import unittest
import zipfile
from dataclasses import dataclass
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import migrate_clones  # noqa: E402
import numpy as np  # noqa: E402
import safetensors.numpy  # noqa: E402
import soundfile as sf  # noqa: E402
import tts_server  # noqa: E402
from argus_cortex import ModelState  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from tts_server import TTSModelManager  # noqa: E402

# ── torch / qwen_tts stand-ins ────────────────────────────────────────────────


class FakeTensor:
    def __init__(self, shape, floating=True, dtype=None, values=None):
        self.shape = tuple(shape)
        self.floating = floating
        self.dtype = dtype or ("float32" if floating else "int64")
        self.values = values  # what _to_array reads; zeros when None

    def is_floating_point(self):
        return self.floating

    def is_complex(self):
        return False

    def dim(self):
        return len(self.shape)

    def numel(self):
        return int(np.prod(self.shape)) if self.shape else 1

    def detach(self):
        return self

    def cpu(self):
        return self

    def _array(self):
        return np.zeros(self.shape) if self.values is None else np.asarray(self.values, dtype=float).reshape(self.shape)

    def __eq__(self, other):
        return (
            isinstance(other, FakeTensor)
            and (self.shape, self.dtype) == (other.shape, other.dtype)
            and np.array_equal(self._array(), other._array())
        )


@dataclass
class FakeItem:  # the shape of qwen_tts's VoiceClonePromptItem
    ref_code: FakeTensor | None
    ref_spk_embedding: FakeTensor
    x_vector_only_mode: bool
    icl_mode: bool
    ref_text: str | None = None


def icl_item(text="hello there"):
    return FakeItem(FakeTensor((120, 16), floating=False), FakeTensor((1024,)), False, True, text)


def xvec_item():
    return FakeItem(None, FakeTensor((1024,)), True, False, None)


def _encode_fake(obj):
    if isinstance(obj, FakeTensor):
        return {
            "__fake__": "tensor",
            "shape": list(obj.shape),
            "floating": bool(obj.floating),
            "dtype": obj.dtype,
            "values": obj.values,
        }
    if isinstance(obj, FakeItem):
        return {
            "__fake__": "item",
            "ref_code": obj.ref_code,
            "ref_spk_embedding": obj.ref_spk_embedding,
            "x_vector_only_mode": obj.x_vector_only_mode,
            "icl_mode": obj.icl_mode,
            "ref_text": obj.ref_text,
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot serialize {type(obj).__name__}")


def _decode_fake(d: dict):
    tag = d.get("__fake__")
    if tag == "tensor":
        return FakeTensor(d["shape"], floating=d["floating"], dtype=d["dtype"], values=d["values"])
    if tag == "item":
        return FakeItem(
            ref_code=d["ref_code"],
            ref_spk_embedding=d["ref_spk_embedding"],
            x_vector_only_mode=d["x_vector_only_mode"],
            icl_mode=d["icl_mode"],
            ref_text=d["ref_text"],
        )
    return d


def _fake_load(buf, map_location=None, weights_only=False):
    assert weights_only, "prompt.pt must be loaded with weights_only=True"
    data = buf.read()
    if not data.startswith(b"PT"):
        raise RuntimeError("not a torch archive")
    return json.loads(data[2:].decode("utf-8"), object_hook=_decode_fake)


def _fake_save(obj, buf):
    buf.write(b"PT" + json.dumps(obj, default=_encode_fake).encode("utf-8"))


def saved(obj) -> bytes:
    buf = io.BytesIO()
    _fake_save(obj, buf)
    return buf.getvalue()


def _to_array(t: FakeTensor):
    """tts_server._to_array for a FakeTensor: its values (zeros if none), float32 or int64, and its dtype name."""
    kind = np.float32 if t.floating else np.int64
    values = np.zeros(t.shape) if t.values is None else np.asarray(t.values).reshape(t.shape)
    return values.astype(kind), t.dtype


def _from_array(a: np.ndarray, dtype: str) -> FakeTensor:
    return FakeTensor(a.shape, floating=a.dtype.kind == "f", dtype=dtype)


@contextlib.contextmanager
def fake_torch():
    torch = sys.modules["torch"]
    serialization = types.SimpleNamespace(safe_globals=lambda classes: contextlib.nullcontext())
    with contextlib.ExitStack() as stack:
        for name, value in (
            ("load", _fake_load),
            ("save", _fake_save),
            ("is_tensor", lambda x: isinstance(x, FakeTensor)),
            ("bool", "bool"),
            ("serialization", serialization),
        ):
            stack.enter_context(mock.patch.object(torch, name, value, create=True))
        stack.enter_context(mock.patch.object(tts_server, "_prompt_item_cls", lambda: FakeItem))
        stack.enter_context(mock.patch.object(tts_server, "_to_array", _to_array))
        stack.enter_context(mock.patch.object(tts_server, "_from_array", _from_array))
        yield


def packed(items) -> bytes:
    """An archive's prompt.safetensors for these prompt items (call inside fake_torch)."""
    return tts_server._prompt_to_safetensors(items)


# ── S3 stand-in ───────────────────────────────────────────────────────────────


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.modified: dict[str, datetime.datetime] = {}
        self.refuse_delete: set[str] = set()

    def _missing(self, op):
        return ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, op)

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[Key] = Body
        self.modified[Key] = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC) + datetime.timedelta(
            seconds=len(self.modified)
        )

    def download_fileobj(self, Bucket, Key, buf):
        if Key not in self.objects:
            raise self._missing("GetObject")
        buf.write(self.objects[Key])

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self._missing("HeadObject")
        return {"LastModified": self.modified[Key]}

    def get_paginator(self, name):
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                yield {"Contents": [{"Key": k, "LastModified": s3.modified[k]} for k in keys]}

        return Paginator()

    def delete_objects(self, Bucket, Delete):
        deleted, errors = [], []
        for obj in Delete["Objects"]:
            if obj["Key"] in self.refuse_delete:
                errors.append({"Key": obj["Key"], "Code": "AccessDenied"})
            else:
                self.objects.pop(obj["Key"], None)
                deleted.append(obj)
        return {"Deleted": deleted, "Errors": errors}


def archive(prompt: bytes | None = None, meta: dict | None = None, extra: dict | None = None) -> bytes:
    """A clone archive: *prompt* is its prompt.safetensors."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        if prompt is not None:
            zf.writestr("prompt.safetensors", prompt)
        if meta is not None:
            zf.writestr("meta.json", json.dumps(meta))
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return buf.getvalue()


class _Base(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(fake_torch())
        stack.enter_context(mock.patch.object(tts_server, "_get_s3_client", lambda: self.s3))
        stack.enter_context(mock.patch.object(tts_server, "_clone_cache", tts_server.OrderedDict()))
        self.client = TestClient(tts_server.app)

    def store(self, companion_id, items, meta=None):
        self.s3.put_object(None, f"voice_clones/{companion_id}/prompt.safetensors", packed(items))
        if meta is not None:
            self.s3.put_object(None, f"voice_clones/{companion_id}/meta.json", json.dumps(meta).encode())


# ── prompt.pt validation ──────────────────────────────────────────────────────


class LoadPromptTests(_Base):
    def test_accepts_what_clone_voice_stores(self):
        for items in ([icl_item()], [xvec_item()]):
            out = migrate_clones.load_pickle(saved(items))
            self.assertEqual(len(out), 1)
            self.assertIsInstance(out[0], FakeItem)
            self.assertEqual(out[0].icl_mode, items[0].icl_mode)
            self.assertEqual(out[0].ref_text, items[0].ref_text)

    def test_fake_torch_stub_uses_json_not_pickle(self):
        """The torch.load/save test stub serializes as JSON and never calls pickle."""
        item = icl_item("hello")
        item.ref_code = FakeTensor((2, 16), floating=False, values=[0] * 16 + [2047] * 16)
        with (
            mock.patch("pickle.dumps", side_effect=AssertionError("pickle.dumps must not be called")),
            mock.patch("pickle.loads", side_effect=AssertionError("pickle.loads must not be called")),
        ):
            blob = saved([item])
            self.assertTrue(blob.startswith(b"PT"))
            self.assertIsInstance(json.loads(blob[2:].decode("utf-8")), list)
            loaded = migrate_clones.load_pickle(blob)
        self.assertEqual(loaded, [item])
        for pickle_payload in (b"PT\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00\x8c\x01x\x94.", b"PTVhello\n."):
            with self.assertRaises(ValueError):
                _fake_load(io.BytesIO(pickle_payload), weights_only=True)

    def test_accepts_codes_at_both_ends_of_the_codebook(self):
        item = icl_item()
        item.ref_code = FakeTensor((2, 16), floating=False, values=[0] * 16 + [2047] * 16)
        self.assertEqual(migrate_clones.load_pickle(saved([item]))[0].ref_code.shape, (2, 16))

    def test_xvector_prompt_drops_any_ref_code(self):
        item = xvec_item()
        item.ref_code = FakeTensor((3, 16), floating=False)
        self.assertIsNone(migrate_clones.load_pickle(saved([item]))[0].ref_code)

    def test_refuses_other_engines_and_malformed_prompts(self):
        bad = {
            "xtts": {"gpt_cond_latent": FakeTensor((1, 32, 1024)), "speaker_embedding": FakeTensor((1, 512, 1))},
            "miso": {"ref_audio": FakeTensor((24000,)), "ref_text": "hi", "sample_rate": 24000, "engine": "miso"},
            "two items": [icl_item(), xvec_item()],
            "bare item": icl_item(),
            "icl without text": [icl_item(text="")],
            "float ref_code": [FakeItem(FakeTensor((5, 16)), FakeTensor((8,)), False, True, "x")],
            "bool ref_code": [
                FakeItem(FakeTensor((5, 16), floating=False, dtype="bool"), FakeTensor((8,)), False, True, "x")
            ],
            "no ref_code": [FakeItem(None, FakeTensor((8,)), False, True, "x")],
            # Valid as x-vector-only and as ICL; only the two flags conflict. A missing
            # ref_code or ref_text would already be refused and would not test exclusivity.
            "both modes": [FakeItem(FakeTensor((5, 16), floating=False), FakeTensor((8,)), True, True, "x")],
            "neither mode": [FakeItem(None, FakeTensor((8,)), False, False, None)],
            "int mode": [FakeItem(None, FakeTensor((8,)), 1, False, None)],
            "2-D embedding": [FakeItem(None, FakeTensor((2, 8)), True, False, None)],
            "int embedding": [FakeItem(None, FakeTensor((8,), floating=False), True, False, None)],
            "huge embedding": [FakeItem(None, FakeTensor((100_000,)), True, False, None)],
            "text not str": [FakeItem(None, FakeTensor((8,)), True, False, 42)],
            "1-D ref_code": [FakeItem(FakeTensor((80,), floating=False), FakeTensor((8,)), False, True, "x")],
            "ref_code with 8 codebooks": [
                FakeItem(FakeTensor((5, 8), floating=False), FakeTensor((8,)), False, True, "x")
            ],
            "negative code": [
                FakeItem(
                    FakeTensor((1, 16), floating=False, values=[-1] + [0] * 15), FakeTensor((8,)), False, True, "x"
                )
            ],
            "code past the codebook": [
                FakeItem(
                    FakeTensor((1, 16), floating=False, values=[0] * 15 + [2048]), FakeTensor((8,)), False, True, "x"
                )
            ],
            "NaN embedding": [FakeItem(None, FakeTensor((2,), values=[0.1, float("nan")]), True, False, None)],
            "infinite embedding": [FakeItem(None, FakeTensor((2,), values=[float("inf"), 0.1]), True, False, None)],
        }
        for name, obj in bad.items():
            with self.assertRaises(ValueError, msg=name):
                migrate_clones.load_pickle(saved(obj))
        with self.assertRaises(RuntimeError):
            migrate_clones.load_pickle(b"garbage")

    def test_both_modes_is_refused_only_for_the_mode_conflict(self):
        """Refusal must be the mode conflict, not a missing ICL field.

        The payload loads as x-vector-only and as ICL. If the exclusivity check were
        removed, both modes set would load too, and this test would fail.
        """
        code = FakeTensor((5, 16), floating=False)
        embedding = FakeTensor((8,))
        with self.assertRaisesRegex(ValueError, "exactly one of x_vector_only_mode and icl_mode"):
            migrate_clones.load_pickle(saved([FakeItem(code, embedding, True, True, "x")]))
        xvec = migrate_clones.load_pickle(saved([FakeItem(code, embedding, True, False, "x")]))[0]
        icl = migrate_clones.load_pickle(saved([FakeItem(code, embedding, False, True, "x")]))[0]
        self.assertEqual((xvec.x_vector_only_mode, xvec.icl_mode, xvec.ref_code), (True, False, None))
        self.assertEqual((icl.x_vector_only_mode, icl.icl_mode, icl.ref_text), (False, True, "x"))
        self.assertEqual(icl.ref_code.shape, (5, 16))

    def test_prompt_is_not_unpickled_without_scoped_safe_globals(self):
        """A torch without the safe_globals context manager would need add_safe_globals, which widens the
        weights_only allowlist for the whole process: refuse rather than unpickle."""
        torch = sys.modules["torch"]
        added = []
        serialization = types.SimpleNamespace(add_safe_globals=added.extend)
        with (
            mock.patch.object(torch, "serialization", serialization),
            mock.patch.object(torch, "load", side_effect=AssertionError("unpickled without safe_globals")),
            self.assertRaises(ValueError),
        ):
            migrate_clones.load_pickle(saved([xvec_item()]))
        self.assertEqual(added, [])

    def test_stored_clone_loads_for_synthesis_and_is_cached(self):
        self.store("alice", [icl_item()])
        key = "voice_clones/alice/prompt.pt"
        prompt = tts_server._get_clone_prompt(key)
        self.assertIsInstance(prompt[0], FakeItem)
        self.s3.objects.clear()
        self.assertIs(tts_server._get_clone_prompt(key), prompt)

    def test_invalid_stored_clone_is_a_value_error(self):
        self.s3.put_object(None, "voice_clones/x/prompt.safetensors", b"another engine's clone")
        with self.assertRaisesRegex(ValueError, "not a valid Qwen clone"):
            tts_server._get_clone_prompt("voice_clones/x/prompt.pt")
        with self.assertRaisesRegex(ValueError, "not found"):
            tts_server._get_clone_prompt("voice_clones/nobody/prompt.pt")

    def test_a_stored_pickle_is_never_read(self):
        self.s3.put_object(None, "voice_clones/old/prompt.pt", saved([icl_item()]))
        read = []
        real = self.s3.download_fileobj
        with (
            mock.patch.object(sys.modules["torch"], "load", side_effect=AssertionError("the server unpickled a clone")),
            mock.patch.object(
                self.s3, "download_fileobj", lambda b, key, buf: (read.append(key), real(b, key, buf))[1]
            ),
        ):
            with self.assertRaisesRegex(tts_server.RequestRefused, "migrate_clones.py"):
                tts_server._load_clone_for("voice_clones/old/prompt.pt", None)
            r = self.client.get("/clones/old/download")
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("migrate_clones.py", r.json()["error"])
        self.assertNotIn("voice_clones/old/prompt.pt", read)
        # It is still listed, and still holds its id.
        self.assertEqual([c["companion_id"] for c in self.client.get("/clones").json()["clones"]], ["old"])
        files = {"archive": ("a.zip", archive(packed([xvec_item()])), "application/zip")}
        self.assertEqual(self.client.post("/clones/import", files=files, data={"companion_id": "old"}).status_code, 409)

    def test_only_not_found_s3_errors_are_reported_as_missing_clone(self):
        for code in ("404", "NoSuchKey", "NotFound"):
            err = ClientError({"Error": {"Code": code, "Message": "Not Found"}}, "GetObject")
            with (
                mock.patch.object(self.s3, "download_fileobj", side_effect=err),
                self.assertRaisesRegex(tts_server.RequestRefused, "not found", msg=code),
            ):
                tts_server._get_clone_prompt("voice_clones/nobody/prompt.pt")

        for code in ("AccessDenied", "SlowDown", "503", "InternalError", "NoSuchBucket"):
            err = ClientError({"Error": {"Code": code, "Message": "storage error"}}, "GetObject")
            with (
                mock.patch.object(self.s3, "download_fileobj", side_effect=err),
                self.assertRaises(ClientError, msg=code),
            ):
                tts_server._get_clone_prompt("voice_clones/alice/prompt.pt")

        req = tts_server.SynthesiseRequest(text="hi", voice_clone_id="voice_clones/alice/prompt.pt")
        with mock.patch.object(tts_server, "_mgr", mock.Mock(base_model=mock.Mock())):
            err = ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject")
            with mock.patch.object(self.s3, "download_fileobj", side_effect=err):
                resp = asyncio.run(tts_server._plan_generation(req, "req-1"))
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("not found", json.loads(resp.body)["error"].lower())

            err = ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
            with mock.patch.object(self.s3, "download_fileobj", side_effect=err):
                resp = asyncio.run(tts_server._plan_generation(req, "req-2"))
            self.assertEqual(resp.status_code, 422)
            self.assertIn("not found", json.loads(resp.body)["error"].lower())

    def test_refuse_unmigrated_ignores_non_botocore_exceptions(self):
        self.s3.put_object(None, "voice_clones/old/prompt.pt", b"a pickle")
        for non_client_exc in (OSError("connection reset"), ValueError("corrupt stream")):
            self.assertIsNone(tts_server._refuse_unmigrated("voice_clones/old/prompt.pt", non_client_exc))
        with self.assertRaises(tts_server.CloneNotMigratedError):
            tts_server._refuse_unmigrated(
                "voice_clones/old/prompt.pt",
                ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject"),
            )


TRUSTED = "--storage-is-trusted"  # a real run refuses to unpickle without it


class MigrateTests(_Base):
    """migrate_clones.py: stored pickles become prompt.safetensors, and nothing is lost when one can't."""

    KEY = "voice_clones/old/prompt.pt"  # also the voice_clone_id clients hold

    def setUp(self):
        super().setUp()
        self.item = icl_item("old words")
        self.s3.put_object(None, self.KEY, saved([self.item]))

    def test_a_migrated_clone_loads_and_keeps_its_id(self):
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(sorted(self.s3.objects), ["voice_clones/old/prompt.safetensors"])
        self.assertEqual(tts_server._load_clone_for(self.KEY, None), [self.item])
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)  # again: nothing to do

    def test_dry_run_changes_nothing_and_keep_leaves_the_pickle(self):
        before = dict(self.s3.objects)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
        self.assertIn("pickle would be deleted", out.getvalue())
        self.assertEqual(self.s3.objects, before)
        self.assertEqual(migrate_clones.main(["--keep", TRUSTED]), 0)
        self.assertEqual(sorted(self.s3.objects), [self.KEY, "voice_clones/old/prompt.safetensors"])
        self.assertEqual([c["companion_id"] for c in self.client.get("/clones").json()["clones"]], ["old"])  # once

    def test_a_dry_run_never_opens_a_pickle(self):
        with (
            mock.patch.object(sys.modules["torch"], "load", side_effect=AssertionError("a dry run unpickled a clone")),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
        self.assertIn("not opened, so it may still fail", out.getvalue())

    def test_a_real_run_needs_the_storage_to_be_called_trusted(self):
        before = dict(self.s3.objects)
        for args in ([], ["--keep"]):
            with (
                self.subTest(args=args),
                mock.patch.object(sys.modules["torch"], "load", side_effect=AssertionError("unpickled")),
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as stop,
            ):
                migrate_clones.main(args)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--storage-is-trusted", err.getvalue())
        self.assertEqual(self.s3.objects, before)

    def test_a_clone_made_again_since_is_not_overwritten_by_its_old_pickle(self):
        newer = packed([xvec_item()])
        self.s3.put_object(None, "voice_clones/old/prompt.safetensors", newer)
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(self.s3.objects, {"voice_clones/old/prompt.safetensors": newer})

    def test_a_clone_made_again_by_an_older_version_replaces_the_kept_copy(self):
        # --keep, back to an older version, the clone made again there, then the upgrade a second time.
        self.assertEqual(migrate_clones.main(["--keep", TRUSTED]), 0)
        self.s3.put_object(None, self.KEY, saved([icl_item("made again")]))
        self.s3.modified[self.KEY] = max(self.s3.modified.values()) + datetime.timedelta(seconds=1)
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(tts_server._load_clone_for(self.KEY, None), [icl_item("made again")])
        self.assertNotIn(self.KEY, self.s3.objects)

    def test_a_run_says_where_it_looked_and_how_many_it_found(self):
        self.s3.objects.clear()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertIn(f"0 stored pickle(s) in bucket {tts_server.S3_BUCKET_NAME} at ", out.getvalue())

    def test_what_cannot_be_converted_is_left_and_fails_the_run(self):
        self.s3.put_object(None, "voice_clones/bad/prompt.pt", saved({"ref_audio": FakeTensor((8,))}))
        self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.assertEqual(sorted(self.s3.objects), ["voice_clones/bad/prompt.pt", "voice_clones/old/prompt.safetensors"])

    def test_a_refused_delete_is_reported_and_finished_by_the_next_run(self):
        self.s3.refuse_delete.add(self.KEY)
        self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.s3.refuse_delete.clear()
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertNotIn(self.KEY, self.s3.objects)

    TARGET = "voice_clones/old/prompt.safetensors"

    def test_a_target_the_server_cannot_read_is_made_again_from_the_pickle(self):
        self.s3.put_object(None, self.TARGET, b"corrupt, and newer than the pickle")
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(tts_server._load_clone_for(self.KEY, None), [self.item])
        self.assertNotIn(self.KEY, self.s3.objects)

    def test_a_failure_that_is_not_the_files_leaves_both(self):
        # The stored clone is good and the newer of the two: taking it for corrupt would replace it with the old pickle.
        self.s3.put_object(None, self.TARGET, packed([xvec_item()]))
        before = dict(self.s3.objects)
        for owner, name in ((tts_server, "_prompt_from_safetensors"), (safetensors.numpy, "load")):
            real, calls = getattr(owner, name), []

            def fails_once(data, real=real, calls=calls):  # as when memory is short for a moment
                calls.append(data)
                if len(calls) == 1:
                    raise MemoryError("out of memory")
                return real(data)

            with (
                self.subTest(fails=name),
                mock.patch.object(owner, name, fails_once),
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                self.assertEqual(migrate_clones.main([TRUSTED]), 1)
            self.assertIn("out of memory", err.getvalue())
            self.assertEqual(self.s3.objects, before)

    def test_a_copy_that_does_not_read_back_is_not_left_for_the_next_run(self):
        # Nor is the older clone it replaced: put back, it would be the newer file, and win over the pickle.
        for before in (None, packed([xvec_item()])):
            with self.subTest(before=before and "an older clone"):
                if before is not None:
                    self.s3.put_object(None, self.TARGET, before)
                    self.s3.modified[self.KEY] = self.s3.modified[self.TARGET] + datetime.timedelta(seconds=1)
                real, written = migrate_clones.write, []

                def corrupt(key, data, real=real, written=written):
                    written.append(key)
                    real(key, packed([xvec_item()]) if len(written) == 1 else data)

                with mock.patch.object(migrate_clones, "write", corrupt):
                    self.assertEqual(migrate_clones.main([TRUSTED]), 1)
                self.assertEqual(list(self.s3.objects), [self.KEY])
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(tts_server._load_clone_for(self.KEY, None), [self.item])

    def test_a_bad_copy_that_cannot_be_removed_is_reported(self):
        real = migrate_clones.write
        with (
            mock.patch.object(migrate_clones, "write", lambda key, data: real(key, packed([xvec_item()]))),
            mock.patch.object(migrate_clones, "delete", side_effect=RuntimeError("denied")),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.assertIn(f"{self.TARGET} did not read back as written and could not be removed", err.getvalue())
        self.assertIn(self.KEY, self.s3.objects)

    def test_two_files_with_the_same_date_are_both_left(self):
        # A copy or a restore can give both one date. Picking either could delete the clone.
        self.s3.put_object(None, self.TARGET, packed([xvec_item()]))
        self.s3.modified[self.TARGET] = self.s3.modified[self.KEY]
        before = dict(self.s3.objects)
        for args in (["--dry-run"], [TRUSTED]):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(migrate_clones.main(args), 1)
            self.assertIn("same date", err.getvalue())
            self.assertEqual(self.s3.objects, before)

    def test_a_dry_run_says_which_of_two_files_it_would_keep_and_their_dates(self):
        self.s3.put_object(None, self.TARGET, packed([xvec_item()]))
        noon = datetime.datetime(2026, 1, 1, 12, tzinfo=datetime.UTC)
        self.s3.modified[self.KEY] = noon
        for minutes, clone in ((1, "prompt.safetensors"), (-1, "prompt.pt")):
            self.s3.modified[self.TARGET] = noon + datetime.timedelta(minutes=minutes)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
            self.assertIn(f"{clone} is the clone by its date (prompt.pt 2026-01-01T12:00:00+00:00", out.getvalue())


# ── GET /clones ───────────────────────────────────────────────────────────────


class ListClonesTests(_Base):
    def test_lists_meta_and_legacy_clones_newest_first(self):
        self.store("old", [xvec_item()])  # cloned before Qwen wrote meta.json
        self.store("alice", [icl_item()], {"companion_id": "alice", "name": "Alice", "created_at": 2e9})
        self.s3.put_object(None, "voice_clones/orphan/meta.json", b'{"name": "no prompt"}')
        self.s3.put_object(None, "voice_clones/bad id!/prompt.pt", b"x")
        self.s3.put_object(None, "generated/voice/a.wav", b"x")

        r = self.client.get("/clones")
        self.assertEqual(r.status_code, 200, r.text)
        clones = r.json()["clones"]
        self.assertEqual([c["companion_id"] for c in clones], ["alice", "old"])
        self.assertEqual(clones[0]["name"], "Alice")
        self.assertEqual(clones[0]["voice_clone_id"], "voice_clones/alice/prompt.pt")
        legacy = clones[1]
        self.assertEqual(
            (legacy["voice_clone_id"], legacy["name"], legacy["engine"]),
            ("voice_clones/old/prompt.pt", "old", "qwen-tts"),
        )
        self.assertIsInstance(legacy["created_at"], float)

    def test_unreadable_meta_falls_back_to_the_prompt(self):
        self.store("bob", [xvec_item()])
        self.s3.put_object(None, "voice_clones/bob/meta.json", b"[1, 2]")
        clones = self.client.get("/clones").json()["clones"]
        self.assertEqual([c["companion_id"] for c in clones], ["bob"])

    def test_storage_failure_is_500_without_internals(self):
        def boom():
            raise RuntimeError("endpoint http://minio.internal:9000 refused")

        with mock.patch.object(tts_server, "_get_s3_client", boom):
            r = self.client.get("/clones")
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("minio.internal", r.text)
        self.assertIn("request_id", r.json())


# ── download / delete ─────────────────────────────────────────────────────────


class MetaSizeCapTests(_Base):
    """_read_meta bounds what it downloads. It used to read the whole object and then compare the buffer's position
    with the cap, which is not the object's size once a transfer writes its parts out of order."""

    BODY = json.dumps({"companion_id": "big", "pad": "x" * (2 * tts_server._MAX_META_BYTES)}).encode()

    def setUp(self):
        super().setUp()
        self.s3.put_object(None, "voice_clones/big/meta.json", self.BODY)
        self.written = 0

    def _in_order(self, Bucket, Key, buf):
        for start in range(0, len(self.BODY), 8192):
            buf.write(self.BODY[start : start + 8192])
            self.written += 8192

    def _last_part_first(self, Bucket, Key, buf):
        head = 1024
        buf.seek(head)
        buf.write(self.BODY[head:])
        buf.seek(0)
        buf.write(self.BODY[:head])  # the position is now 1024, far under the cap; the buffer holds all of it

    def test_an_oversized_meta_is_refused_whatever_order_its_parts_arrive_in(self):
        for download in (self._in_order, self._last_part_first):
            with mock.patch.object(self.s3, "download_fileobj", side_effect=download):
                self.assertIsNone(tts_server._read_meta(self.s3, "big"), download.__name__)

    def test_the_download_stops_at_the_cap(self):
        with mock.patch.object(self.s3, "download_fileobj", side_effect=self._in_order):
            self.assertIsNone(tts_server._read_meta(self.s3, "big"))
        self.assertLessEqual(self.written, tts_server._MAX_META_BYTES + 8192)

    def test_owner_check_does_not_read_an_oversized_meta(self):
        body = json.dumps({"owner": "other", "pad": "x" * (2 * tts_server._MAX_META_BYTES)}).encode()
        self.s3.put_object(None, "voice_clones/big/meta.json", body)
        with self.assertRaises(RuntimeError):
            tts_server._owned_by_another("big", "me")

    def test_a_meta_at_the_cap_is_read(self):
        body = json.dumps({"companion_id": "ok", "pad": ""}).encode()
        body = body[:-2] + b"x" * (tts_server._MAX_META_BYTES - len(body)) + b'"}'
        self.assertEqual(len(body), tts_server._MAX_META_BYTES)
        self.s3.put_object(None, "voice_clones/ok/meta.json", body)
        self.assertEqual(tts_server._read_meta(self.s3, "ok")["companion_id"], "ok")


class DownloadDeleteTests(_Base):
    def test_download_zips_prompt_and_meta(self):
        self.store("alice", [icl_item()], {"companion_id": "alice", "name": "Alice", "engine": "qwen-tts"})
        r = self.client.get("/clones/alice/download")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "application/zip")
        self.assertIn('filename="alice.zip"', r.headers["content-disposition"])
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        self.assertEqual(sorted(zf.namelist()), ["meta.json", "prompt.safetensors"])
        meta = tts_server._safetensors_metadata(zf.read("prompt.safetensors"))
        self.assertEqual(
            meta,
            {
                "format": "qwen-clone",
                "format_version": "1",
                "engine": "qwen-tts",
                "x_vector_only_mode": "false",
                "icl_mode": "true",
                "ref_spk_embedding_dtype": "float32",
                "ref_text": "hello there",
            },
        )
        self.assertEqual(json.loads(zf.read("meta.json"))["name"], "Alice")

    def test_download_of_a_legacy_clone_carries_generated_meta(self):
        self.store("old", [xvec_item()])
        zf = zipfile.ZipFile(io.BytesIO(self.client.get("/clones/old/download").content))
        self.assertEqual(json.loads(zf.read("meta.json"))["engine"], "qwen-tts")

    def test_download_and_delete_validate_the_id_and_404(self):
        for method in ("get", "delete"):
            path = "/clones/{}/download" if method == "get" else "/clones/{}"
            self.assertEqual(getattr(self.client, method)(path.format("nobody")).status_code, 404)
            self.assertEqual(getattr(self.client, method)(path.format("a.b")).status_code, 422)
            self.assertEqual(getattr(self.client, method)(path.format("x" * 65)).status_code, 422)

    def test_delete_removes_everything_and_evicts_the_cache(self):
        self.store("alice", [icl_item()], {"name": "Alice"})
        self.store("alice2", [icl_item()])
        tts_server._get_clone_prompt("voice_clones/alice/prompt.pt")
        r = self.client.delete("/clones/alice")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"status": "deleted", "companion_id": "alice", "objects": 2})
        self.assertEqual(sorted(self.s3.objects), ["voice_clones/alice2/prompt.safetensors"])  # the prefix is exact
        self.assertNotIn("voice_clones/alice/prompt.pt", tts_server._clone_cache)

    def test_delete_clone_rejects_empty_or_path_widening_companion_id(self):
        self.store("alice", [icl_item()], {"name": "Alice"})
        self.store("bob", [icl_item()], {"name": "Bob"})
        expected_keys = sorted(self.s3.objects)
        tts_server._get_clone_prompt("voice_clones/alice/prompt.pt")

        self.assertIn(self.client.delete("/clones/").status_code, (404, 405))
        self.assertEqual(self.client.delete("/clones/alice/bob").status_code, 404)
        for bad_id in ("", "alice/..", "../alice", "alice/bob", "a..b"):
            with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                tts_server._delete_clone(bad_id)

        self.assertEqual(sorted(self.s3.objects), expected_keys)
        self.assertIn("voice_clones/alice/prompt.pt", tts_server._clone_cache)

    def test_deleting_a_clone_that_is_already_gone_still_evicts_its_cached_prompt(self):
        # The objects were removed without this server's delete (a lifecycle rule, another process). The 404 used to
        # be raised before the eviction, so synthesis went on using the cached prompt of a clone that was gone.
        self.store("alice", [icl_item()], {"name": "Alice"})
        tts_server._get_clone_prompt("voice_clones/alice/prompt.pt")
        self.s3.objects.clear()
        self.assertIn("voice_clones/alice/prompt.pt", tts_server._clone_cache)
        self.assertEqual(self.client.delete("/clones/alice").status_code, 404)
        self.assertNotIn("voice_clones/alice/prompt.pt", tts_server._clone_cache)

    def test_partial_delete_is_500(self):
        self.store("alice", [icl_item()], {"name": "Alice"})
        self.s3.refuse_delete.add("voice_clones/alice/meta.json")
        r = self.client.delete("/clones/alice")
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("deleted", r.json().get("status", ""))

    def test_delete_clone_raises_runtime_error_on_batch_exception(self):
        self.store("alice", [icl_item()], {"name": "Alice"})
        with mock.patch.object(
            self.s3,
            "delete_objects",
            side_effect=ClientError({"Error": {"Code": "SlowDown", "Message": "Rate exceeded"}}, "DeleteObjects"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tts_server._delete_clone("alice")
            self.assertEqual(ctx.exception.deleted, 0)
            self.assertIn("objects were not deleted", str(ctx.exception))

    def test_delete_clone_preserves_partial_deleted_count_on_mid_run_exception(self):
        for i in range(1001):
            self.s3.objects[f"voice_clones/alice/file_{i}.bin"] = b"data"
            self.s3.modified[f"voice_clones/alice/file_{i}.bin"] = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        original_delete = self.s3.delete_objects
        calls = 0

        def mid_run_delete(Bucket, Delete):
            nonlocal calls
            calls += 1
            if calls == 1:
                return original_delete(Bucket, Delete)
            raise ClientError({"Error": {"Code": "InternalError", "Message": "S3 failure"}}, "DeleteObjects")

        with mock.patch.object(self.s3, "delete_objects", side_effect=mid_run_delete):
            with self.assertRaises(RuntimeError) as ctx:
                tts_server._delete_clone("alice")
            self.assertEqual(ctx.exception.deleted, 1000)
            self.assertIn("1 of 1001 objects were not deleted", str(ctx.exception))

    def test_in_flight_reload_does_not_repopulate_cache_after_delete(self):
        self.store("alice", [icl_item()], {"name": "Alice"})
        downloaded = threading.Event()
        deleted = threading.Event()
        real_download = self.s3.download_fileobj

        def paused_download(bucket, key, buf):
            real_download(bucket, key, buf)
            if key == "voice_clones/alice/prompt.safetensors" and not downloaded.is_set():
                downloaded.set()
                self.assertTrue(deleted.wait(timeout=2.0))

        errors: list[BaseException] = []

        def reload_worker():
            try:
                tts_server._get_clone_prompt("voice_clones/alice/prompt.pt")
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        with mock.patch.object(self.s3, "download_fileobj", side_effect=paused_download):
            worker = threading.Thread(target=reload_worker)
            worker.start()
            self.assertTrue(downloaded.wait(timeout=2.0))
            r = self.client.delete("/clones/alice")
            self.assertEqual(r.status_code, 200, r.text)
            deleted.set()
            worker.join(timeout=2.0)

        self.assertEqual(errors, [])
        self.assertNotIn("voice_clones/alice/prompt.pt", tts_server._clone_cache)
        with self.assertRaises(tts_server.RequestRefused):
            tts_server._load_clone_for("alice", None)


# ── POST /clones/import ───────────────────────────────────────────────────────


class ImportTests(_Base):
    def _import(self, data: bytes, **form):
        return self.client.post("/clones/import", files={"archive": ("a.zip", data, "application/zip")}, data=form)

    def test_round_trip_through_download(self):
        self.store(
            "alice",
            [icl_item()],
            {"companion_id": "alice", "name": "Alice", "num_clips": 1, "total_seconds": 7.5, "engine": "qwen-tts"},
        )
        data = self.client.get("/clones/alice/download").content
        r = self._import(data, companion_id="alice-copy")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["voice_clone_id"], "voice_clones/alice-copy/prompt.pt")
        self.assertEqual((body["name"], body["total_seconds"], body["duration"]), ("Alice", 7.5, 7.5))
        self.assertTrue(body["imported"])
        self.assertTrue(body["has_transcript"])
        self.assertEqual(body["engine"], "qwen-tts")
        stored = tts_server._prompt_from_safetensors(self.s3.objects["voice_clones/alice-copy/prompt.safetensors"])
        self.assertEqual(stored[0].ref_text, "hello there")
        meta = json.loads(self.s3.objects["voice_clones/alice-copy/meta.json"])
        self.assertEqual(meta["companion_id"], "alice-copy")
        # It is usable for synthesis straight away.
        self.assertIs(
            tts_server._get_clone_prompt(body["voice_clone_id"]), tts_server._clone_cache[body["voice_clone_id"]]
        )

    def test_the_importing_consumer_is_the_owner_whatever_the_archive_says(self):
        data = archive(packed([xvec_item()]), {"companion_id": "dave", "owner": "someone-else"})
        with mock.patch.dict("os.environ", {"ECHO_CLONE_TOKENS": "agent-composer:composer-token-0123456789abcdef"}):
            r = self.client.post(
                "/clones/import",
                files={"archive": ("a.zip", data, "application/zip")},
                headers={"Authorization": "Bearer composer-token-0123456789abcdef"},
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["owner"], "agent-composer")
        self.assertEqual(json.loads(self.s3.objects["voice_clones/dave/meta.json"])["owner"], "agent-composer")

    def test_non_finite_numbers_in_the_archive_meta_are_dropped(self):
        meta = {"companion_id": "inf", "num_clips": float("nan"), "total_seconds": float("inf")}
        r = self._import(archive(packed([xvec_item()]), meta))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["num_clips"], r.json()["total_seconds"], r.json()["duration"]), (1, 0, 0))
        stored = json.loads(self.s3.objects["voice_clones/inf/meta.json"])
        self.assertEqual((stored["num_clips"], stored["total_seconds"]), (1, 0))
        listed = self.client.get("/clones")
        self.assertEqual(listed.status_code, 200, listed.text)

    def test_target_id_comes_from_override_then_meta_then_name(self):
        prompt = packed([xvec_item()])
        r = self._import(archive(prompt, {"companion_id": "From Meta"}))
        self.assertEqual(r.json()["companion_id"], "from-meta")
        r = self._import(archive(prompt), voice_name="My Voice!")
        self.assertEqual((r.json()["companion_id"], r.json()["name"]), ("my-voice", "My Voice!"))
        r = self._import(archive(prompt, {"companion_id": "../../etc"}))
        self.assertEqual(r.json()["companion_id"], "etc")

    def test_a_caller_supplied_name_is_utf8_and_at_most_200_chars(self):
        """voice_name is stored as the clone's name. The archive name is already stripped of lone surrogates and
        capped; the caller-supplied name was not, so a later UTF-8 response naming the clone failed, and the
        name could be arbitrarily long."""
        prompt = packed([xvec_item()])
        r = self._import(archive(prompt), voice_name="N" * 250, companion_id="capped")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["name"], "N" * 200)
        stored = json.loads(self.s3.objects["voice_clones/capped/meta.json"])
        self.assertEqual(stored["name"], "N" * 200)
        json.dumps(stored, ensure_ascii=False, allow_nan=False).encode("utf-8")

        # A form body is UTF-8, so it cannot carry a lone surrogate. POST /clones/import passes voice_name
        # straight through to _store_imported_clone, which is what writes meta["name"].
        raw = "Voice\ud800" + ("B" * 250)
        expected = raw.encode("utf-8", "ignore").decode("utf-8").strip()[:200]
        meta = tts_server._store_imported_clone("named", [xvec_item()], {"name": "From Archive"}, raw, False)
        self.assertEqual(meta["name"], expected)
        self.assertNotIn("\ud800", meta["name"])
        self.assertLessEqual(len(meta["name"]), 200)
        stored = json.loads(self.s3.objects["voice_clones/named/meta.json"])
        self.assertEqual(stored["name"], expected)
        json.dumps(stored, ensure_ascii=False, allow_nan=False).encode("utf-8")
        listed = self.client.get("/clones")
        self.assertEqual(listed.status_code, 200, listed.text)
        names = {c["companion_id"]: c["name"] for c in listed.json()["clones"]}
        self.assertEqual(names["named"], expected)
        downloaded = self.client.get("/clones/named/download")
        self.assertEqual(downloaded.status_code, 200, downloaded.text)

    def test_existing_id_is_409_unless_replace(self):
        self.store("alice", [icl_item()])
        data = archive(packed([xvec_item()]), {"companion_id": "alice"})
        self.assertEqual(self._import(data).status_code, 409)
        self.assertTrue(
            tts_server._prompt_from_safetensors(self.s3.objects["voice_clones/alice/prompt.safetensors"])[0].icl_mode
        )
        r = self._import(data, replace="true")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(
            tts_server._prompt_from_safetensors(self.s3.objects["voice_clones/alice/prompt.safetensors"])[
                0
            ].x_vector_only_mode
        )

    def test_other_engines_archives_are_refused(self):
        from safetensors.numpy import save

        latents = {
            "gpt_cond_latent": np.zeros((1, 32, 1024), np.float32),
            "speaker_embedding": np.zeros(512, np.float32),
        }
        xtts = archive(save(latents, metadata={"engine": "xtts"}), {"companion_id": "x", "name": "X"})
        xtts_unlabelled = archive(save(latents), {"companion_id": "x"})
        miso = archive(packed([xvec_item()]), {"companion_id": "m", "engine": "miso"})
        for data, needle in ((xtts, "'xtts' clone"), (xtts_unlabelled, "ref_spk_embedding"), (miso, "miso")):
            r = self._import(data)
            self.assertEqual(r.status_code, 422, r.text)
            self.assertIn(needle, r.json()["error"])
        self.assertEqual(self.s3.objects, {})

    def test_bad_archives_are_422(self):
        cases = {
            "not a zip": b"PK not really",
            "no prompt": archive(None, {"name": "x"}),
            "garbage prompt": archive(b"not safetensors"),
            "too many entries": archive(packed([xvec_item()]), extra={f"f{i}": b"" for i in range(20)}),
            "huge meta": archive(packed([xvec_item()]), extra={"meta.json": b" " * (tts_server._MAX_META_BYTES + 1)}),
        }
        for name, data in cases.items():
            self.assertEqual(self._import(data).status_code, 422, name)
        self.assertEqual(self.s3.objects, {})

    def test_oversized_archive_is_413(self):
        with mock.patch.object(tts_server, "_MAX_ARCHIVE_BYTES", 100):
            r = self._import(archive(packed([xvec_item()]), {"name": "x" * 200}))
        self.assertEqual(r.status_code, 413)
        self.assertEqual(self.s3.objects, {})

    def test_a_legacy_prompt_pt_is_refused_unread(self):
        """GHSA-63cw-57p8-fm3p: torch.load(weights_only=True) on an upload can run code on torch < 2.10, whatever
        the allowlist."""
        legacy = io.BytesIO()
        with zipfile.ZipFile(legacy, "w") as zf:
            zf.writestr("prompt.pt", saved([xvec_item()]))
            zf.writestr("meta.json", json.dumps({"companion_id": "old"}))
        with mock.patch.object(sys.modules["torch"], "load", side_effect=AssertionError("unpickled an upload")):
            r = self._import(legacy.getvalue())
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("legacy prompt.pt", r.json()["error"])
        self.assertEqual(self.s3.objects, {})

    def test_the_speaker_embedding_keeps_its_dtype(self):
        """numpy has no bfloat16: the archive carries float32 and names the dtype, and import casts it back."""
        item = icl_item()
        item.ref_spk_embedding = FakeTensor((1024,), dtype="bfloat16")
        self.store("bf", [item], {"companion_id": "bf"})
        r = self._import(self.client.get("/clones/bf/download").content, companion_id="bf2")
        self.assertEqual(r.status_code, 200, r.text)
        stored = tts_server._prompt_from_safetensors(self.s3.objects["voice_clones/bf2/prompt.safetensors"])[0]
        self.assertEqual(stored.ref_spk_embedding, FakeTensor((1024,), dtype="bfloat16"))
        self.assertEqual(stored.ref_code, FakeTensor((120, 16), floating=False))

    def test_bad_prompt_metadata_and_tensors_are_422(self):
        from safetensors.numpy import save

        spk = np.zeros(1024, np.float32)
        flags = {"x_vector_only_mode": "true", "icl_mode": "false"}
        cases = {
            "no flags": save({"ref_spk_embedding": spk}),
            "bad flag": save({"ref_spk_embedding": spk}, metadata={**flags, "icl_mode": "yes"}),
            # Valid as x-vector-only (embedding only) and as ICL (code + text); only both flags conflict.
            "both modes": save(
                {"ref_spk_embedding": spk, "ref_code": np.zeros((5, 16), np.int64)},
                metadata={"x_vector_only_mode": "true", "icl_mode": "true", "ref_text": "x"},
            ),
            "nan": save({"ref_spk_embedding": np.full(1024, np.nan, np.float32)}, metadata=flags),
            "int embedding": save({"ref_spk_embedding": spk.astype(np.int32)}, metadata=flags),
            "odd dtype": save({"ref_spk_embedding": spk}, metadata={**flags, "ref_spk_embedding_dtype": "complex64"}),
            "icl without code": save(
                {"ref_spk_embedding": spk},
                metadata={"x_vector_only_mode": "false", "icl_mode": "true", "ref_text": "hi"},
            ),
            "float code": save(
                {"ref_spk_embedding": spk, "ref_code": np.zeros((4, 16), np.float32)},
                metadata={"x_vector_only_mode": "false", "icl_mode": "true", "ref_text": "hi"},
            ),
        }
        for name, prompt in cases.items():
            r = self._import(archive(prompt, {"companion_id": "bad"}))
            self.assertEqual(r.status_code, 422, (name, r.text))
            if name == "both modes":
                self.assertIn("exactly one of x_vector_only_mode and icl_mode", r.text)
        self.assertEqual(self.s3.objects, {})

    def test_failed_upload_rolls_back_meta_and_preserves_consistency(self):
        # Failed meta upload on a new import leaves no orphan prompt.
        data = archive(packed([xvec_item()]), {"companion_id": "bob", "name": "Bob"})
        with mock.patch.object(tts_server, "_put_meta", side_effect=RuntimeError("meta boom")):
            r = self._import(data)
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects, {})

        # Failed prompt upload on a replace rolls back meta.json and evicts _clone_cache.
        self.store(
            "alice", [icl_item("old text")], {"companion_id": "alice", "name": "Old Alice", "engine": "qwen-tts"}
        )
        key = "voice_clones/alice/prompt.pt"
        tts_server._get_clone_prompt(key)
        before_prompt = self.s3.objects[tts_server._prompt_object(key)]
        before_meta = self.s3.objects["voice_clones/alice/meta.json"]
        real_put = self.s3.put_object

        def fail_prompt(Bucket, Key, Body, ContentType=None):
            if Key == tts_server._prompt_object(key):
                raise RuntimeError("prompt boom")
            return real_put(Bucket, Key, Body, ContentType=ContentType)

        replace_data = archive(packed([xvec_item()]), {"companion_id": "alice", "name": "New Alice"})
        with mock.patch.object(self.s3, "put_object", side_effect=fail_prompt):
            r = self._import(replace_data, replace="true")
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects[tts_server._prompt_object(key)], before_prompt)
        self.assertEqual(self.s3.objects["voice_clones/alice/meta.json"], before_meta)
        self.assertNotIn(key, tts_server._clone_cache)

    def test_prompt_write_that_commits_then_fails_is_rolled_back(self):
        # A timeout after S3 stored prompt.safetensors must neither leave an orphan prompt on a new clone
        # nor leave new prompt bytes paired with restored old meta.json on replace.
        real_put = self.s3.put_object
        prompt_puts = 0

        def commit_then_fail_once(Bucket, Key, Body, ContentType=None):
            nonlocal prompt_puts
            real_put(Bucket, Key, Body, ContentType=ContentType)
            if Key.endswith("/prompt.safetensors") and prompt_puts == 0:
                prompt_puts += 1
                raise RuntimeError("prompt write timed out after commit")

        with mock.patch.object(self.s3, "put_object", side_effect=commit_then_fail_once):
            r = self._import(archive(packed([xvec_item()]), {"companion_id": "newbie", "name": "Newbie"}))
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects, {})

        self.store(
            "carol", [icl_item("old words")], {"companion_id": "carol", "name": "Old Carol", "engine": "qwen-tts"}
        )
        key = "voice_clones/carol/prompt.pt"
        tts_server._get_clone_prompt(key)
        before_prompt = self.s3.objects[tts_server._prompt_object(key)]
        before_meta = self.s3.objects["voice_clones/carol/meta.json"]
        prompt_puts = 0

        with mock.patch.object(self.s3, "put_object", side_effect=commit_then_fail_once):
            r = self._import(
                archive(packed([xvec_item()]), {"companion_id": "carol", "name": "New Carol"}), replace="true"
            )
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects[tts_server._prompt_object(key)], before_prompt)
        self.assertEqual(self.s3.objects["voice_clones/carol/meta.json"], before_meta)
        self.assertNotIn(key, tts_server._clone_cache)
        self.assertTrue(tts_server._get_clone_prompt(key)[0].icl_mode)

    def test_rollback_retries_transient_s3_error_and_raises_on_persistent_failure(self):
        real_put = self.s3.put_object
        real_delete = self.s3.delete_objects
        prompt_puts = 0
        delete_calls = 0

        def commit_then_fail_prompt(Bucket, Key, Body, ContentType=None):
            nonlocal prompt_puts
            real_put(Bucket, Key, Body, ContentType=ContentType)
            if Key.endswith("/prompt.safetensors") and prompt_puts == 0:
                prompt_puts += 1
                raise RuntimeError("prompt write timed out after commit")

        def transient_delete_failure(Bucket, Delete):
            nonlocal delete_calls
            delete_calls += 1
            if delete_calls == 1:
                raise ClientError({"Error": {"Code": "SlowDown", "Message": "Rate exceeded"}}, "DeleteObjects")
            return real_delete(Bucket, Delete)

        with (
            mock.patch.object(self.s3, "put_object", side_effect=commit_then_fail_prompt),
            mock.patch.object(self.s3, "delete_objects", side_effect=transient_delete_failure),
        ):
            r = self._import(archive(packed([xvec_item()]), {"companion_id": "transient", "name": "Transient"}))
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects, {})
        self.assertGreaterEqual(delete_calls, 2)

        prompt_puts = 0
        self.s3.refuse_delete.add("voice_clones/stuck/prompt.safetensors")
        with (
            mock.patch.object(self.s3, "put_object", side_effect=commit_then_fail_prompt),
            mock.patch.object(tts_server.logger, "error") as log_error,
            self.assertRaises(tts_server.CloneRollbackError),
        ):
            tts_server._store_imported_clone("stuck", [xvec_item()], {}, "", False)
        events = [call.args[0] for call in log_error.call_args_list if call.args]
        self.assertIn("clone_prompt_rollback_failed", events)


# ── /clone-voice: meta.json and the upload cap ────────────────────────────────


def wav_bytes(seconds=4.0, sr=24000, tone=True) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    audio = (0.3 * np.sin(2 * np.pi * 220 * t) if tone else np.zeros_like(t)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


class CloneVoiceMetaTests(_Base):
    def setUp(self):
        super().setUp()
        self.base = mock.Mock()
        self.base.create_voice_clone_prompt.return_value = [icl_item("the transcript")]
        mgr = TTSModelManager()
        mgr.keep_alive_gpu = mgr.keep_alive_cpu = -1
        mgr._base_model, mgr._state = self.base, ModelState.GPU
        p = mock.patch.object(tts_server, "_mgr", mgr)
        p.start()
        self.addCleanup(p.stop)

    def test_clone_writes_meta_json_and_lists(self):
        r = self.client.post(
            "/clone-voice",
            files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
            data={"companion_id": "carol", "reference_text": "the transcript", "voice_name": "Carol"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["voice_clone_id"], "voice_clones/carol/prompt.pt")
        self.assertAlmostEqual(body["duration"], 4.0, places=2)
        meta = json.loads(self.s3.objects["voice_clones/carol/meta.json"])
        self.assertEqual((meta["name"], meta["has_transcript"], meta["engine"]), ("Carol", True, "qwen-tts"))
        self.assertEqual([c["name"] for c in self.client.get("/clones").json()["clones"]], ["Carol"])

    def test_the_calling_consumer_is_the_clones_owner(self):
        with mock.patch.dict("os.environ", {"ECHO_CLONE_TOKENS": "argus-mask:mask-token-0123456789abcdef"}):
            r = self.client.post(
                "/clone-voice",
                files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                data={"companion_id": "carol", "reference_text": "the transcript"},
                headers={"Authorization": "Bearer mask-token-0123456789abcdef"},
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["owner"], "argus-mask")
        self.assertEqual(json.loads(self.s3.objects["voice_clones/carol/meta.json"])["owner"], "argus-mask")

    def test_oversized_clip_is_413_before_the_model(self):
        with mock.patch.object(tts_server, "CLIP_MAX_BYTES", 1000):
            r = self.client.post(
                "/clone-voice", files={"audio": ("a.wav", wav_bytes(), "audio/wav")}, data={"companion_id": "carol"}
            )
        self.assertEqual(r.status_code, 413)
        self.base.create_voice_clone_prompt.assert_not_called()
        self.assertEqual(self.s3.objects, {})

    def test_undecodable_audio_is_400_before_the_model(self):
        # A corrupt WAV (libsndfile raises a RuntimeError subclass on it) and something that isn't audio were a 500.
        for name, data in (("corrupt.wav", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 40), ("x.mp4", b"not audio")):
            with self.subTest(name=name):
                r = self.client.post(
                    "/clone-voice", files={"audio": (name, data, "audio/wav")}, data={"companion_id": "carol"}
                )
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn("error", r.json())
        self.base.create_voice_clone_prompt.assert_not_called()
        self.assertEqual(tts_server._mgr._in_use, 0)
        self.assertEqual(self.s3.objects, {})

    def test_a_clip_over_the_duration_cap_is_413_and_never_decoded_whole(self):
        # Ten minutes of silence is a small FLAC; decoded whole it was 58 MB of float32 per channel.
        buf = io.BytesIO()
        sf.write(buf, np.zeros(600 * 24000, dtype="float32"), 24000, format="FLAC")
        self.assertLess(len(buf.getvalue()), tts_server.CLIP_MAX_BYTES)
        reads = []
        real_read = sf.SoundFile.read

        def counting_read(f, frames=-1, *args, **kwargs):
            reads.append(frames)
            return real_read(f, frames, *args, **kwargs)

        with mock.patch.object(sf.SoundFile, "read", counting_read):
            r = self.client.post(
                "/clone-voice",
                files={"audio": ("long.flac", buf.getvalue(), "audio/flac")},
                data={"companion_id": "carol"},
            )
        self.assertEqual(r.status_code, 413, r.text)
        self.assertNotIn(-1, reads)  # nothing read to the end of the stream
        self.base.create_voice_clone_prompt.assert_not_called()

    def test_the_model_gets_the_decoded_clip_not_a_file(self):
        r = self.client.post(
            "/clone-voice",
            files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
            data={"companion_id": "carol", "reference_text": "the transcript"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        (audio,), kwargs = self.base.create_voice_clone_prompt.call_args
        wav, sr = audio
        self.assertEqual((wav.dtype, wav.ndim, len(wav), sr), (np.float32, 1, 4 * 24000, 24000))
        self.assertEqual((kwargs["ref_text"], kwargs["x_vector_only_mode"]), ("the transcript", False))

    def test_failed_meta_upload_leaves_no_orphan_prompt_on_new_clone(self):
        client = TestClient(tts_server.app, raise_server_exceptions=False)
        with mock.patch.object(tts_server, "_put_meta", side_effect=RuntimeError("meta write failed")):
            r = client.post(
                "/clone-voice",
                files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                data={"companion_id": "carol", "reference_text": "the transcript", "voice_name": "Carol"},
            )
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects, {})
        self.assertEqual(self.client.get("/clones").json()["clones"], [])
        self.assertNotIn("voice_clones/carol/prompt.pt", tts_server._clone_cache)
        self.assertEqual(tts_server._mgr._in_use, 0)

    def test_failed_meta_upload_on_replace_preserves_old_prompt_meta_and_cache(self):
        self.store("carol", [xvec_item()], {"companion_id": "carol", "name": "Old Carol", "engine": "qwen-tts"})
        key = "voice_clones/carol/prompt.pt"
        cached = tts_server._get_clone_prompt(key)
        self.assertTrue(cached[0].x_vector_only_mode)
        before_prompt = self.s3.objects[tts_server._prompt_object(key)]
        before_meta = self.s3.objects["voice_clones/carol/meta.json"]

        client = TestClient(tts_server.app, raise_server_exceptions=False)
        with mock.patch.object(tts_server, "_put_meta", side_effect=RuntimeError("meta write failed")):
            r = client.post(
                "/clone-voice",
                files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                data={
                    "companion_id": "carol",
                    "reference_text": "the transcript",
                    "voice_name": "New Carol",
                    "replace": "true",
                },
            )
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects[tts_server._prompt_object(key)], before_prompt)
        self.assertEqual(self.s3.objects["voice_clones/carol/meta.json"], before_meta)
        self.assertIs(tts_server._clone_cache[key], cached)
        self.assertTrue(
            tts_server._prompt_from_safetensors(self.s3.objects[tts_server._prompt_object(key)])[0].x_vector_only_mode
        )

    def test_meta_write_that_commits_then_fails_is_rolled_back_on_replace(self):
        # A timeout after S3 stored the new meta.json must not leave meta describing a prompt that was never replaced.
        self.store("carol", [xvec_item()], {"companion_id": "carol", "name": "Old Carol", "engine": "qwen-tts"})
        key = "voice_clones/carol/prompt.pt"
        before_prompt = self.s3.objects[tts_server._prompt_object(key)]
        before_meta = self.s3.objects["voice_clones/carol/meta.json"]
        real_put = tts_server._put_meta

        def commit_then_fail(companion_id, meta):
            real_put(companion_id, meta)
            raise RuntimeError("meta write timed out")

        client = TestClient(tts_server.app, raise_server_exceptions=False)
        with mock.patch.object(tts_server, "_put_meta", side_effect=commit_then_fail):
            r = client.post(
                "/clone-voice",
                files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                data={
                    "companion_id": "carol",
                    "reference_text": "the transcript",
                    "voice_name": "New Carol",
                    "replace": "true",
                },
            )
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects[tts_server._prompt_object(key)], before_prompt)
        self.assertEqual(self.s3.objects["voice_clones/carol/meta.json"], before_meta)

    def test_failed_prompt_upload_rolls_back_meta_on_new_clone(self):
        real_put = self.s3.put_object

        def fail_prompt(Bucket, Key, Body, ContentType=None):
            if Key == "voice_clones/carol/prompt.safetensors":
                raise RuntimeError("prompt write failed")
            return real_put(Bucket, Key, Body, ContentType=ContentType)

        client = TestClient(tts_server.app, raise_server_exceptions=False)
        with mock.patch.object(self.s3, "put_object", side_effect=fail_prompt):
            r = client.post(
                "/clone-voice",
                files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                data={"companion_id": "carol", "reference_text": "the transcript", "voice_name": "Carol"},
            )
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects, {})
        self.assertEqual(self.client.get("/clones").json()["clones"], [])
        self.assertNotIn("voice_clones/carol/prompt.pt", tts_server._clone_cache)

    def test_failed_prompt_upload_rolls_back_meta_and_evicts_cache_on_replace(self):
        self.store("carol", [xvec_item()], {"companion_id": "carol", "name": "Old Carol", "engine": "qwen-tts"})
        key = "voice_clones/carol/prompt.pt"
        tts_server._get_clone_prompt(key)
        before_prompt = self.s3.objects[tts_server._prompt_object(key)]
        before_meta = self.s3.objects["voice_clones/carol/meta.json"]
        real_put = self.s3.put_object

        def fail_prompt(Bucket, Key, Body, ContentType=None):
            if Key == tts_server._prompt_object(key):
                raise RuntimeError("prompt write failed")
            return real_put(Bucket, Key, Body, ContentType=ContentType)

        client = TestClient(tts_server.app, raise_server_exceptions=False)
        with mock.patch.object(self.s3, "put_object", side_effect=fail_prompt):
            r = client.post(
                "/clone-voice",
                files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                data={
                    "companion_id": "carol",
                    "reference_text": "the transcript",
                    "voice_name": "New Carol",
                    "replace": "true",
                },
            )
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.s3.objects[tts_server._prompt_object(key)], before_prompt)
        self.assertEqual(self.s3.objects["voice_clones/carol/meta.json"], before_meta)
        self.assertNotIn(key, tts_server._clone_cache)
        self.assertTrue(tts_server._get_clone_prompt(key)[0].x_vector_only_mode)


# ── /analyze-clips ────────────────────────────────────────────────────────────


def speechy(sr=24000, bursts=8, amp=0.3, noise=0.001, freq=220.0, seed=0) -> np.ndarray:
    """0.5 s tone bursts separated by 0.3 s of faint noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(bursts):
        t = np.arange(int(0.5 * sr)) / sr
        parts.append(amp * np.sin(2 * np.pi * freq * t))
        parts.append(rng.normal(0, noise, int(0.3 * sr)))
    return np.concatenate(parts).astype("float32")


def encode(audio, sr=24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


class ClipMetricsTests(unittest.TestCase):
    def test_speech_with_pauses(self):
        m = tts_server._quick_clip_metrics(speechy(), 24000)
        self.assertAlmostEqual(m["raw_seconds"], 6.4, places=1)
        self.assertAlmostEqual(m["speech_seconds"], 4.0, delta=0.3)
        self.assertGreater(m["snr_db"], 40)
        self.assertLess(m["noise_floor_dbfs"], -50)
        self.assertEqual(m["flags"], [])

    def test_silence_has_no_speech(self):
        m = tts_server._quick_clip_metrics(np.zeros(24000 * 2, dtype="float32"), 24000)
        self.assertEqual((m["speech_seconds"], m["flags"]), (0.0, ["vad_no_speech"]))

    def test_continuous_signal_counts_as_speech_without_snr(self):
        t = np.arange(24000 * 3) / 24000
        m = tts_server._quick_clip_metrics((0.3 * np.sin(2 * np.pi * 200 * t)).astype("float32"), 24000)
        self.assertAlmostEqual(m["speech_seconds"], 3.0, places=1)
        self.assertIsNone(m["snr_db"])

    def test_clipping_is_measured(self):
        audio = np.clip(speechy(amp=3.0), -1, 1)
        m = tts_server._quick_clip_metrics(audio, 24000)
        self.assertGreater(m["clip_ratio"], 0.1)
        self.assertEqual(m["peak"], 1.0)


class ScoreClipsTests(unittest.TestCase):
    def _scored(self, **metrics):
        item = {"flags": [], "snr_db": 40.0, "clip_ratio": 0.0, "consistency": 0.95, **metrics}
        tts_server._score_clips([item])
        return item

    def test_a_clip_too_short_to_clone_is_never_recommended(self):
        item = self._scored(speech_seconds=2.9)  # clean and consistent: scores over the threshold
        self.assertGreaterEqual(item["score"], tts_server.ANALYZE_SCORE_THRESHOLD)
        self.assertIn("very_short", item["flags"])
        self.assertFalse(item["recommended"])

    def test_a_clip_with_no_speech_is_very_short(self):
        for metrics in ({"speech_seconds": 0.0}, {}):
            self.assertIn("very_short", self._scored(**metrics)["flags"])

    def test_a_clip_whose_snr_could_not_be_measured_scores_lowest_on_it(self):
        # argus_cortex.clamp01(nan) is 0.0; the old _clamp01 gave 1.0, so the clip scored as the cleanest one.
        clean = self._scored(speech_seconds=6.0)
        unmeasured = self._scored(speech_seconds=6.0, snr_db=float("nan"))
        self.assertLess(unmeasured["score"], clean["score"])
        self.assertEqual(unmeasured["score"], self._scored(speech_seconds=6.0, snr_db=10.0)["score"])

    def test_a_long_clean_clip_is_recommended(self):
        item = self._scored(speech_seconds=6.0)
        self.assertNotIn("very_short", item["flags"])
        self.assertTrue(item["recommended"])


class AnalyzeClipsTests(unittest.TestCase):
    def setUp(self):
        self.base = mock.Mock()
        self.embeddings = []
        # (x_vector_only_mode, samples, sample rate) per call, checked in the test body: /analyze-clips turns an
        # exception from the embedding into a clip's embed_failed flag, so an assertion in here would be swallowed.
        self.embed_calls = []

        def prompt(audio, x_vector_only_mode):
            wav, sr = audio
            self.embed_calls.append((x_vector_only_mode, len(wav), sr))
            return [types.SimpleNamespace(ref_spk_embedding=np.asarray(self.embeddings.pop(0)))]

        self.base.create_voice_clone_prompt.side_effect = prompt
        self.mgr = TTSModelManager()
        self.mgr.keep_alive_gpu = self.mgr.keep_alive_cpu = -1
        self.mgr._base_model, self.mgr._state = self.base, ModelState.GPU
        p = mock.patch.object(tts_server, "_mgr", self.mgr)
        p.start()
        self.addCleanup(p.stop)
        self.client = TestClient(tts_server.app)

    def _post(self, clips):
        return self.client.post("/analyze-clips", files=[("audio", (n, d, "audio/wav")) for n, d in clips])

    def test_ranks_clips_and_flags_the_odd_one_out(self):
        self.embeddings = [[1, 0, 0], [0.98, 0.2, 0], [0, 0, 1]]  # the third is another voice
        clips = [
            ("good.wav", encode(speechy(seed=1))),
            ("good2.wav", encode(speechy(seed=2))),
            ("other.wav", encode(speechy(seed=3, freq=330))),
            ("silent.wav", encode(np.zeros(48000))),
            ("junk.wav", b"not audio at all"),
        ]
        r = self._post(clips)
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual((body["engine"], body["threshold"]), ("qwen-tts", tts_server.ANALYZE_SCORE_THRESHOLD))
        self.assertIn("gpt_cond_len", body)
        by = {c["name"]: c for c in body["clips"]}
        self.assertTrue(by["good.wav"]["recommended"])
        self.assertIn("outlier", by["other.wav"]["flags"])
        self.assertFalse(by["other.wav"]["recommended"])
        self.assertIn("vad_no_speech", by["silent.wav"]["flags"])
        self.assertIsNone(by["silent.wav"]["consistency"])
        self.assertTrue(any(f.startswith("unreadable") for f in by["junk.wav"]["flags"]))
        self.assertEqual(by["junk.wav"]["score"], 0)
        self.assertEqual(sorted(body["order"]), list(range(5)))
        self.assertIn(body["order"][0], (0, 1))
        self.assertEqual(body["order"][-1], 4)  # unreadable sorts last
        self.assertEqual([body["clips"][i]["rank"] for i in body["order"]], list(range(5)))
        self.assertEqual(self.base.create_voice_clone_prompt.call_count, 3)  # not for silence or junk
        self.assertEqual(self.mgr._in_use, 0)
        self.assertEqual([c[0] for c in self.embed_calls], [True] * 3)
        self.assertFalse([c for c in body["clips"] if any(f.startswith("embed_failed") for f in c["flags"])])

    def test_only_the_first_seconds_of_a_clip_are_embedded(self):
        self.embeddings = [[1, 0, 0]]
        with mock.patch.object(tts_server, "_ANALYZE_EMBED_SECONDS", 2.0):
            r = self._post([("long.wav", encode(speechy(bursts=8)))])  # 6.4 s
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotIn("embed_failed", " ".join(r.json()["clips"][0]["flags"]))
        self.assertEqual(self.embed_calls, [(True, 2 * 24000, 24000)])

    def test_a_clip_over_the_duration_cap_is_flagged_not_decoded(self):
        with mock.patch.object(tts_server, "CLIP_MAX_SECONDS", 3.0):
            r = self._post([("long.wav", encode(speechy(bursts=8)))])  # 6.4 s
        self.assertEqual(r.status_code, 200, r.text)
        clip = r.json()["clips"][0]
        self.assertTrue(any(f.startswith("unreadable:") for f in clip["flags"]), clip["flags"])
        self.base.create_voice_clone_prompt.assert_not_called()

    def test_limits(self):
        with mock.patch.object(tts_server, "MAX_CLIPS", 2):
            self.assertEqual(self._post([(f"{i}.wav", b"x") for i in range(3)]).status_code, 413)
        with mock.patch.object(tts_server, "CLIP_MAX_BYTES", 10):
            self.assertEqual(self._post([("a.wav", encode(speechy()))]).status_code, 413)
        self.assertEqual(self.client.post("/analyze-clips").status_code, 422)
        self.base.create_voice_clone_prompt.assert_not_called()

    def test_needs_the_base_model(self):
        self.mgr._base_model = None
        r = self._post([("a.wav", encode(speechy()))])
        self.assertEqual(r.status_code, 503)
        self.assertEqual(self.mgr._in_use, 0)

    def test_embedding_oom_is_503(self):
        self.base.create_voice_clone_prompt.side_effect = RuntimeError("CUDA out of memory")
        with mock.patch.object(
            tts_server,
            "_gpu_memory_info",
            return_value={"allocated_mb": 512.0, "reserved_mb": 1024.0, "total_mb": 24576.0},
        ):
            r = self._post([("a.wav", encode(speechy()))])
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json(), {"error": "GPU OOM"})
        self.assertNotIn("gpu", r.json())
        self.assertEqual(self.mgr._in_use, 0)

    def test_a_cuda_error_that_is_not_oom_is_not_reported_as_oom(self):
        self.base.create_voice_clone_prompt.side_effect = RuntimeError("CUDA error: device-side assert triggered")
        r = self._post([("a.wav", encode(speechy()))])
        self.assertEqual(r.status_code, 200, r.text)
        clip = r.json()["clips"][0]
        self.assertTrue(any(f.startswith("embed_failed:") for f in clip["flags"]), clip["flags"])
        self.assertNotIn("GPU OOM", r.text)

    def test_other_embedding_failure_is_a_flag(self):
        self.base.create_voice_clone_prompt.side_effect = ValueError("bad audio")
        r = self._post([("a.wav", encode(speechy()))])
        self.assertEqual(r.status_code, 200)
        clip = r.json()["clips"][0]
        self.assertIn("embed_failed:bad audio", clip["flags"])
        self.assertIsNone(clip["consistency"])


class ConcurrencyTests(_Base):
    def test_concurrent_imports_of_one_id_are_serialised(self):
        # import holds the id's clone lock across its existence check and upload,
        # like /clone-voice: two replace=false imports to one id give 200 and 409.
        data = archive(packed([xvec_item()]), {"companion_id": "dup"})

        async def run():
            import httpx

            transport = httpx.ASGITransport(app=tts_server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                return await asyncio.gather(
                    *(c.post("/clones/import", files={"archive": ("a.zip", data, "application/zip")}) for _ in range(2))
                )

        real_exists = tts_server._s3_object_exists

        def slow_exists(key):
            import time

            found = real_exists(key)
            time.sleep(0.05)  # the window in which another import could slip in
            return found

        with mock.patch.object(tts_server, "_s3_object_exists", slow_exists):
            codes = sorted(r.status_code for r in asyncio.run(run()))
        self.assertEqual(codes, [200, 409])

    def test_clone_voice_does_not_overwrite_clone_created_while_rendering(self):
        # _clone_voice_lock is an asyncio lock that /clones/import does not take, so an import can land while
        # create_voice_clone_prompt renders off-lock. _store_checked must re-check replace and _clone_stored under
        # _clone_lock instead of overwriting the imported clone and its metadata.
        import httpx

        mask, composer = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
        tokens = f"argus-mask:{mask},agent-composer:{composer}"

        def race(cid, *, replace, import_token):
            rendering, imported = threading.Event(), threading.Event()
            base = mock.Mock()

            def slow_prompt(*_args, **_kwargs):
                rendering.set()
                self.assertTrue(imported.wait(5))
                return [icl_item("from clone")]

            base.create_voice_clone_prompt.side_effect = slow_prompt
            mgr = TTSModelManager()
            mgr.keep_alive_gpu = mgr.keep_alive_cpu = -1
            mgr._base_model, mgr._state = base, ModelState.GPU
            zip_bytes = archive(packed([xvec_item()]), {"companion_id": cid, "name": "Imported"})
            form = {
                "companion_id": cid,
                "reference_text": "from clone",
                "consent_id": "consent:clone",
                "replace": str(replace).lower(),
            }

            async def run():
                transport = httpx.ASGITransport(app=tts_server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    coro = c.post(
                        "/clone-voice",
                        files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                        data=form,
                        headers={"Authorization": f"Bearer {mask}"},
                    )
                    clone_task = asyncio.create_task(coro)
                    self.assertTrue(await asyncio.to_thread(rendering.wait, 5))
                    imp_resp = await c.post(
                        "/clones/import",
                        files={"archive": ("a.zip", zip_bytes, "application/zip")},
                        headers={"Authorization": f"Bearer {import_token}"},
                    )
                    imported.set()
                    clone_resp = await clone_task
                    return imp_resp, clone_resp

            with (
                mock.patch.object(tts_server, "_mgr", mgr),
                mock.patch.dict("os.environ", {"ECHO_CLONE_TOKENS": tokens}),
            ):
                return asyncio.run(run())

        # replace=false + same consumer imports during render -> 409, imported prompt and meta preserved.
        imp_resp, clone_resp = race("no-repl", replace=False, import_token=mask)
        self.assertEqual(imp_resp.status_code, 200, imp_resp.text)
        self.assertEqual(clone_resp.status_code, 409, clone_resp.text)
        meta = json.loads(self.s3.objects["voice_clones/no-repl/meta.json"])
        self.assertEqual(meta["name"], "Imported")
        self.assertIs(meta.get("imported"), True)
        self.assertIsNone(meta.get("consent_id"))
        prompt = tts_server._prompt_from_safetensors(self.s3.objects["voice_clones/no-repl/prompt.safetensors"])
        self.assertTrue(prompt[0].x_vector_only_mode)

        # replace=true + same consumer imports during render -> 200, rendered clone replaces the import.
        imp_resp, clone_resp = race("do-repl", replace=True, import_token=mask)
        self.assertEqual(imp_resp.status_code, 200, imp_resp.text)
        self.assertEqual(clone_resp.status_code, 200, clone_resp.text)
        meta = json.loads(self.s3.objects["voice_clones/do-repl/meta.json"])
        self.assertEqual(meta["name"], "do-repl")
        self.assertNotIn("imported", meta)
        self.assertEqual(meta["consent_id"], "consent:clone")
        prompt = tts_server._prompt_from_safetensors(self.s3.objects["voice_clones/do-repl/prompt.safetensors"])
        self.assertTrue(prompt[0].icl_mode)

        # replace=false + another consumer imports during render -> 404 (not 409), other consumer's clone untouched.
        imp_resp, clone_resp = race("other", replace=False, import_token=composer)
        self.assertEqual(imp_resp.status_code, 200, imp_resp.text)
        self.assertEqual(clone_resp.status_code, 404, clone_resp.text)
        meta = json.loads(self.s3.objects["voice_clones/other/meta.json"])
        self.assertEqual((meta["owner"], meta["name"]), ("agent-composer", "Imported"))


# ── Owned clones (#141, docs/api.md#clone-owners) ─────────────────────────────

MASK, COMPOSER = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"


class OwnerTests(_Base):
    """An owned clone answers 404 to every other consumer on download, replace and delete; one with no recorded
    owner stays open to every consumer. The check runs under the clone's lock."""

    def setUp(self):
        super().setUp()
        base = mock.Mock()
        base.create_voice_clone_prompt.return_value = [icl_item("the transcript")]
        mgr = TTSModelManager()
        mgr.keep_alive_gpu = mgr.keep_alive_cpu = -1
        mgr._base_model, mgr._state = base, ModelState.GPU
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(tts_server, "_mgr", mgr))
        tokens = f"argus-mask:{MASK},agent-composer:{COMPOSER}"
        stack.enter_context(mock.patch.dict("os.environ", {"ECHO_CLONE_TOKENS": tokens}))

    def own(self, companion_id, owner="argus-mask"):
        meta = {"companion_id": companion_id, "name": companion_id}
        if owner != "-":
            meta["owner"] = owner
        self.store(companion_id, [icl_item()], meta)

    def meta(self, companion_id="alice"):
        return json.loads(self.s3.objects[f"voice_clones/{companion_id}/meta.json"])

    @staticmethod
    def auth(token):
        return {"Authorization": f"Bearer {token}"} if token else {}

    def download(self, token, cid="alice"):
        return self.client.get(f"/clones/{cid}/download", headers=self.auth(token))

    def delete(self, token, cid="alice"):
        return self.client.delete(f"/clones/{cid}", headers=self.auth(token))

    def import_(self, token, cid="alice", replace=True):
        data = archive(packed([xvec_item()]), {"name": "Imported"})
        return self.client.post(
            "/clones/import",
            files={"archive": ("a.zip", data, "application/zip")},
            data={"companion_id": cid, "replace": str(replace).lower()},
            headers=self.auth(token),
        )

    def clone(self, token, cid="alice", replace=True):
        return self.client.post(
            "/clone-voice",
            files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
            data={"companion_id": cid, "reference_text": "the transcript", "replace": str(replace).lower()},
            headers=self.auth(token),
        )

    def speak(self, path, token, clone_id="voice_clones/alice/prompt.pt"):
        r = self.client.post(path, json={"text": "Hello.", "voice_clone_id": clone_id}, headers=self.auth(token))
        self.assertEqual(r.status_code, 422, r.text)
        return r.json()["error"]

    def test_the_listing_never_names_the_consumer_that_owns_a_clone(self):
        # GET /clones takes no token, and the clone ids it lists are the lookup keys for the gated download,
        # delete, replace and synthesis routes: who owns a clone is behind those, not in the listing.
        self.own("alice")
        r = self.client.get("/clones")
        self.assertEqual(r.status_code, 200, r.text)
        (listed,) = r.json()["clones"]
        self.assertNotIn("owner", listed)
        self.assertNotIn("argus-mask", r.text)
        self.assertEqual(self.meta()["owner"], "argus-mask")  # the stored file is untouched

    def test_only_the_owner_synthesises_in_an_owned_clones_voice(self):
        self.own("alice")
        self.own("bob", "-")
        base = tts_server._mgr._base_model
        # Synthesis that gets past the clone stops here, with a text of its own.
        base.generate_voice_clone.side_effect = tts_server.RequestRefused("reached generation")
        refused = "Voice clone prompt not found: voice_clones/alice/prompt.pt"
        for path in ("/synthesise", "/synthesise/stream"):
            with self.subTest(path=path):
                tts_server._clone_cache.clear()
                base.generate_voice_clone.reset_mock()
                for token in (None, COMPOSER, "not-a-token-0123456789"):
                    self.assertEqual(self.speak(path, token), refused)
                missing = "voice_clones/nobody/prompt.pt"
                self.assertEqual(self.speak(path, None, missing), f"Voice clone prompt not found: {missing}")
                base.generate_voice_clone.assert_not_called()
                self.assertEqual(self.speak(path, MASK), "reached generation")
                # Cached by its owner's request, it is still the owner's alone.
                self.assertIn("voice_clones/alice/prompt.pt", tts_server._clone_cache)
                self.assertEqual(self.speak(path, COMPOSER), refused)
                self.assertEqual(self.speak(path, None, "voice_clones/bob/prompt.pt"), "reached generation")

    def test_corrupt_meta_is_not_read_as_no_owner(self):
        self.own("alice")
        for bad in (b"{truncated", b"\xff\xfe", b"[]", b"null"):
            self.s3.objects["voice_clones/alice/meta.json"] = bad
            with self.subTest(meta=bad), self.assertRaises(RuntimeError):
                tts_server._load_clone_for("voice_clones/alice/prompt.pt", None)

    def test_a_half_deleted_clone_keeps_its_owner(self):
        self.own("alice")
        prompt = next(k for k in self.s3.objects if k.startswith("voice_clones/alice/prompt."))
        self.s3.refuse_delete.add(prompt)
        with self.assertRaisesRegex(RuntimeError, "records the owner"):
            tts_server._delete_clone("alice")
        self.assertTrue(tts_server._owned_by_another("alice", None))
        self.s3.refuse_delete.clear()
        self.assertEqual(tts_server._delete_clone("alice"), 2)

    def test_a_bare_companion_id_is_the_same_clone_with_the_same_owner(self):
        self.own("alice")
        base = tts_server._mgr._base_model
        base.generate_voice_clone.side_effect = tts_server.RequestRefused("reached generation")
        refused = "Voice clone prompt not found: voice_clones/{}/prompt.pt"
        for path in ("/synthesise", "/synthesise/stream"):
            with self.subTest(path=path):
                tts_server._clone_cache.clear()
                base.generate_voice_clone.reset_mock()
                for token in (None, COMPOSER, "not-a-token-0123456789"):
                    # The same words as for a clone that isn't there, so a refusal doesn't say this one exists.
                    self.assertEqual(self.speak(path, token, "alice"), refused.format("alice"))
                    self.assertEqual(self.speak(path, token, "nobody"), refused.format("nobody"))
                base.generate_voice_clone.assert_not_called()
                self.assertEqual(self.speak(path, MASK, "alice"), "reached generation")
                # Cached under the clone's key only: a replace or delete evicts that one.
                self.assertEqual(list(tts_server._clone_cache), ["voice_clones/alice/prompt.pt"])
                self.assertEqual(self.speak(path, COMPOSER, "alice"), refused.format("alice"))

    def test_only_a_clones_own_key_or_id_is_a_voice_clone_id(self):
        # Any other spelling would be looked up without knowing whose clone it is.
        self.own("alice")
        prompt = self.s3.objects["voice_clones/alice/prompt.safetensors"]
        for key in (
            "voice_clones//alice/prompt.pt",
            "/voice_clones/alice/prompt.pt",
            "voice_clones/alice/prompt.pt\n",
            "voice_clones/alice",
            "alice/prompt.pt",
            "../alice",
            "alice\n",
            " alice",
            "a" * 65,
        ):
            self.s3.objects[key] = self.s3.objects[tts_server._prompt_object(key)] = prompt
            for consumer in (None, "argus-mask"):
                with self.assertRaisesRegex(tts_server.RequestRefused, "not found", msg=repr(key)):
                    tts_server._load_clone_for(key, consumer)

    def test_the_owner_check_and_the_load_hold_the_clones_lock(self):
        self.own("alice")
        lock = tts_server._clone_lock("alice")  # kept referenced: the registry is weak
        held = []
        with contextlib.ExitStack() as stack:
            for name in ("_owned_by_another", "_get_clone_prompt"):
                real = getattr(tts_server, name)

                def recording(*args, real=real):
                    held.append(lock.locked())
                    return real(*args)

                stack.enter_context(mock.patch.object(tts_server, name, recording))
            tts_server._load_clone_for("voice_clones/alice/prompt.pt", "argus-mask")
        self.assertEqual(held, [True, True])

    def test_another_consumer_gets_404_and_changes_nothing(self):
        self.own("alice")
        before = dict(self.s3.objects)
        self.assertEqual(self.download(COMPOSER).status_code, 404)
        for replace in (True, False):
            self.assertEqual(self.import_(COMPOSER, replace=replace).status_code, 404)
            self.assertEqual(self.clone(COMPOSER, replace=replace).status_code, 404)
        self.assertEqual(self.delete(COMPOSER).status_code, 404)
        self.assertEqual(self.s3.objects, before)  # not overwritten, not taken over, not deleted
        self.assertEqual(self.meta()["owner"], "argus-mask")

    def test_the_owner_downloads_replaces_and_deletes(self):
        self.own("alice")
        self.assertEqual(self.download(MASK).status_code, 200)
        r = self.import_(MASK)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((self.meta()["owner"], self.meta()["name"]), ("argus-mask", "Imported"))
        r = self.clone(MASK)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.meta()["owner"], "argus-mask")
        self.assertEqual(self.delete(MASK).status_code, 200)
        self.assertEqual(self.s3.objects, {})

    def test_a_clone_with_no_recorded_owner_stays_open_to_every_consumer(self):
        for owner in ("-", None):
            with self.subTest(owner=owner):
                for cid in ("legacy", "legacy-clone", "legacy-gone"):
                    self.own(cid, owner)
                self.assertEqual(self.download(COMPOSER, "legacy").status_code, 200)
                r = self.import_(COMPOSER, "legacy")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(self.meta("legacy")["owner"], "agent-composer")  # re-created: now it has one
                self.assertEqual(self.clone(MASK, "legacy-clone").status_code, 200)
                self.assertEqual(self.meta("legacy-clone")["owner"], "argus-mask")
                self.assertEqual(self.delete(MASK, "legacy-gone").status_code, 200)

    def test_without_tokens_an_owned_clone_stays_closed_and_an_unowned_one_open(self):
        # ECHO_CLONE_INSECURE names no consumer, so it records no owner and is nobody's owner.
        self.own("alice")
        self.own("bob", "-")
        with mock.patch.dict("os.environ", {"ECHO_CLONE_TOKENS": "", "ECHO_CLONE_INSECURE": "1"}):
            self.assertEqual(self.download(None).status_code, 404)
            self.assertEqual(self.delete(None).status_code, 404)
            self.assertEqual(self.download(None, "bob").status_code, 200)
            r = self.import_(None, "bob")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIsNone(self.meta("bob")["owner"])
            self.assertEqual(self.delete(None, "bob").status_code, 200)

    def test_the_owner_check_runs_under_the_clones_lock(self):
        real, held = tts_server._owned_by_another, []

        def checked(companion_id, consumer):
            lock = tts_server._clone_locks.get(companion_id)
            held.append(lock is not None and lock.locked())
            return real(companion_id, consumer)

        self.own("alice")
        with mock.patch.object(tts_server, "_owned_by_another", checked):
            for call in (self.download, self.import_, self.clone, self.delete):
                self.assertEqual(call(COMPOSER).status_code, 404)
        self.assertEqual(held, [True] * 4)

    def test_cancelling_request_does_not_release_clone_lock_while_worker_thread_runs(self):
        import asyncio
        import threading

        entered, release = threading.Event(), threading.Event()
        real_owned = tts_server._owned_by_another

        def blocking_owned(companion_id, consumer):
            entered.set()
            release.wait(5)
            return real_owned(companion_id, consumer)

        self.own("alice")

        async def scenario():
            task = asyncio.create_task(tts_server.delete_clone("alice", consumer="argus-mask"))
            await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            lock = tts_server._clone_locks.get("alice")
            still_held = lock is not None and lock.locked()
            release.set()
            # Give the worker thread a moment to finish and release the lock.
            for _ in range(50):
                if lock is None or not lock.locked():
                    break
                await asyncio.sleep(0.02)
            return still_held, (lock is None or not lock.locked())

        with mock.patch.object(tts_server, "_owned_by_another", blocking_owned):
            still_held, released_after = asyncio.run(scenario())
        self.assertTrue(still_held, "cancelling the request released the clone lock while the worker thread still ran")
        self.assertTrue(released_after)


class FakeTensorEqualityTests(unittest.TestCase):
    def test_equality_compares_values_not_just_shape_and_dtype(self):
        self.assertNotEqual(FakeTensor((2,), values=[0.0, 1.0]), FakeTensor((2,), values=[5.0, 6.0]))
        self.assertEqual(FakeTensor((2,), values=[0.0, 1.0]), FakeTensor((2,), values=[0.0, 1.0]))
        self.assertEqual(FakeTensor((2,)), FakeTensor((2,), values=[0.0, 0.0]))  # None reads as zeros


if __name__ == "__main__":
    unittest.main()
