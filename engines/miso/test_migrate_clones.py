"""migrate_clones.py: stored pickles become prompt.safetensors, and nothing is lost when one can't."""

import contextlib
import datetime
import io
import json
import os
import pickle
import tempfile
import unittest
from unittest import mock

import safetensors.torch
import torch

import migrate_clones
import miso_server as srv

AUDIO = torch.linspace(-0.5, 0.5, 2400)
TRUSTED = "--storage-is-trusted"  # a real run refuses to unpickle without it


_PAYLOAD_RAN: list[str] = []


def _payload(marker: str) -> str:
    # Pickle records os.system as posix.system, so patching os.system could never see the payload run. The unpickler
    # looks this one up by name, and it records that it ran.
    _PAYLOAD_RAN.append(marker)
    return marker


class _Boom:
    def __reduce__(self):
        return (_payload, ("pwned",))


def _pickled(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _fails_once(exc: Exception, real):
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise exc
        return real(*args, **kwargs)

    return fake


class MigrateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.storage = srv.LocalStorage(tmp.name, "http://x")
        patcher = mock.patch.object(srv, "_storage", self.storage)
        patcher.start()
        self.addCleanup(patcher.stop)
        srv._clone_cache.clear()
        # As an earlier version stored it: no sample_rate field.
        self.old = _pickled({"ref_audio": AUDIO, "ref_text": "old words", "speaker": 3})
        self.storage.put("voice_clones/old/prompt.pt", self.old)
        self.storage.put("voice_clones/old/meta.json", json.dumps({"companion_id": "old", "owner": "argus-mask"}).encode())

    def keys(self):
        return sorted(self.storage.list_keys("voice_clones/"))

    def test_a_migrated_clone_loads_and_keeps_its_id_and_owner(self):
        with self.assertRaises(srv.CloneNotMigratedError):
            srv._load_clone("voice_clones/old/prompt.pt")
        meta = self.storage.get("voice_clones/old/meta.json")
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(self.keys(), ["voice_clones/old/meta.json", "voice_clones/old/prompt.safetensors"])
        self.assertEqual(self.storage.get("voice_clones/old/meta.json"), meta)
        prompt = srv._load_clone("voice_clones/old/prompt.pt")  # the id clients hold
        self.assertTrue(torch.equal(prompt["ref_audio"], AUDIO))
        self.assertEqual((prompt["ref_text"], prompt["speaker"], prompt["sample_rate"]), ("old words", 3, srv.SAMPLE_RATE))
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)  # again: nothing to do

    def test_dry_run_changes_nothing_and_keep_leaves_the_pickle(self):
        before = self.keys()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
        self.assertIn("pickle would be deleted", out.getvalue())
        self.assertEqual(self.keys(), before)
        self.assertEqual(migrate_clones.main(["--keep", TRUSTED]), 0)
        self.assertEqual(self.keys(), sorted([*before, "voice_clones/old/prompt.safetensors"]))
        self.assertEqual(self.storage.get("voice_clones/old/prompt.pt"), self.old)

    def test_a_dry_run_never_opens_a_pickle(self):
        with (
            mock.patch.object(torch, "load", side_effect=AssertionError("a dry run unpickled a clone")),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
        self.assertIn("not opened, so it may still fail", out.getvalue())

    def test_a_real_run_needs_the_storage_to_be_called_trusted(self):
        before = self.keys()
        for args in ([], ["--keep"]):
            with (
                self.subTest(args=args),
                mock.patch.object(torch, "load", side_effect=AssertionError("unpickled")),
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as stop,
            ):
                migrate_clones.main(args)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--storage-is-trusted", err.getvalue())
        self.assertEqual(self.keys(), before)

    def test_a_clone_made_again_since_is_not_overwritten_by_its_old_pickle(self):
        newer = srv._prompt_to_safetensors({"ref_audio": AUDIO * 0.5, "ref_text": "new", "speaker": 0})
        self.storage.put("voice_clones/old/prompt.safetensors", newer)
        os.utime(self.storage._path("voice_clones/old/prompt.pt"), (1, 1))  # not the same clock tick
        with mock.patch.object(torch, "load", side_effect=AssertionError("unpickled for nothing")):
            self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(self.storage.get("voice_clones/old/prompt.safetensors"), newer)
        self.assertNotIn("voice_clones/old/prompt.pt", self.keys())

    def test_a_clone_made_again_by_an_older_version_replaces_the_kept_copy(self):
        # --keep, back to an older version, the clone made again there, then the upgrade a second time.
        self.assertEqual(migrate_clones.main(["--keep", TRUSTED]), 0)
        self.storage.put("voice_clones/old/prompt.pt", _pickled({"ref_audio": AUDIO * 0.5, "ref_text": "new", "speaker": 0}))
        os.utime(self.storage._path("voice_clones/old/prompt.safetensors"), (1, 1))  # not the same clock tick
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(srv._load_clone("voice_clones/old/prompt.pt")["ref_text"], "new")
        self.assertNotIn("voice_clones/old/prompt.pt", self.keys())

    def test_s3_storage_compares_the_objects_dates(self):
        env = {"S3_ENDPOINT_URL": "http://minio:9000", "S3_ACCESS_KEY_ID": "id", "S3_SECRET_ACCESS_KEY": "s", "S3_BUCKET_NAME": "v"}
        with mock.patch.dict(os.environ, env):
            store = srv.S3Storage()
        store._client = mock.Mock()
        store._client.head_object.return_value = {"LastModified": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)}
        with mock.patch.object(srv, "_storage", store):
            self.assertEqual(migrate_clones.modified("voice_clones/old/prompt.pt"), 1767225600.0)
            self.assertEqual(migrate_clones.where(), "bucket v at http://minio:9000")
        store._client.head_object.assert_called_once_with(Bucket="v", Key="voice_clones/old/prompt.pt")

    def test_a_run_says_where_it_looked_and_how_many_it_found(self):
        self.storage.delete("voice_clones/old/prompt.pt")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertIn(f"0 stored pickle(s) in {self.storage.root}", out.getvalue())

    def test_what_cannot_be_converted_is_left_and_fails_the_run(self):
        evil = pickle.dumps({"ref_audio": _Boom()})  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it does not run
        self.storage.put("voice_clones/evil/prompt.pt", evil)
        self.storage.put("voice_clones/other/prompt.pt", _pickled({"gpt_cond_latent": AUDIO}))
        _PAYLOAD_RAN.clear()
        self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.assertEqual(_PAYLOAD_RAN, [])
        pickle.loads(evil)  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the control: an unrestricted load does run it
        self.assertEqual(_PAYLOAD_RAN, ["pwned"])
        self.assertEqual(
            self.keys(),
            [
                "voice_clones/evil/prompt.pt",
                "voice_clones/old/meta.json",
                "voice_clones/old/prompt.safetensors",  # one failure doesn't stop the rest
                "voice_clones/other/prompt.pt",
            ],
        )

    def test_the_pickle_stays_when_the_copy_does_not_read_back(self):
        real_get = self.storage.get
        truncated = lambda key: real_get(key)[:-4] if key.endswith(".safetensors") else real_get(key)  # noqa: E731
        with mock.patch.object(self.storage, "get", side_effect=truncated):
            self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.assertEqual(real_get("voice_clones/old/prompt.pt"), self.old)
        self.assertNotIn("voice_clones/old/prompt.safetensors", self.keys())  # newer than the pickle: not left there

    def test_a_bad_copy_that_cannot_be_removed_is_reported(self):
        real_get = self.storage.get
        truncated = lambda key: real_get(key)[:-4] if key.endswith("safetensors") else real_get(key)  # noqa: E731
        with (
            mock.patch.object(self.storage, "get", side_effect=truncated),
            mock.patch.object(self.storage, "delete", side_effect=OSError("denied")),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.assertIn("prompt.safetensors did not read back as written and could not be removed", err.getvalue())
        self.assertIn("voice_clones/old/prompt.pt", self.keys())

    def test_a_target_the_server_cannot_read_is_made_again_from_the_pickle(self):
        self.storage.put("voice_clones/old/prompt.safetensors", b"corrupt, and newer than the pickle")
        self.assertEqual(migrate_clones.main([TRUSTED]), 0)
        self.assertEqual(srv._load_clone("voice_clones/old/prompt.pt")["ref_text"], "old words")
        self.assertNotIn("voice_clones/old/prompt.pt", self.keys())

    def test_a_failure_that_is_not_the_files_leaves_both(self):
        # The stored clone is good and the newer of the two: taking it for corrupt would replace it with the old pickle.
        newer = srv._prompt_to_safetensors({"ref_audio": AUDIO * 0.5, "ref_text": "new", "speaker": 0})
        self.storage.put("voice_clones/old/prompt.safetensors", newer)
        os.utime(self.storage._path("voice_clones/old/prompt.pt"), (1, 1))
        real_read, real_load = srv._prompt_from_safetensors, safetensors.torch.load
        for owner, name, real in (
            (srv, "_prompt_from_safetensors", real_read),
            (safetensors.torch, "load", real_load),
        ):
            # Only the first read fails, as when memory is short for a moment.
            with (
                self.subTest(fails=name),
                mock.patch.object(owner, name, side_effect=_fails_once(MemoryError("out of memory"), real)),
                contextlib.redirect_stderr(io.StringIO()) as err,
            ):
                self.assertEqual(migrate_clones.main([TRUSTED]), 1)
            self.assertIn("out of memory", err.getvalue())
            self.assertEqual(self.storage.get("voice_clones/old/prompt.safetensors"), newer)
            self.assertEqual(self.storage.get("voice_clones/old/prompt.pt"), self.old)

    def test_a_wrapped_import_error_leaves_both_files(self):
        newer = srv._prompt_to_safetensors({"ref_audio": AUDIO * 0.5, "ref_text": "new", "speaker": 0})
        self.storage.put("voice_clones/old/prompt.safetensors", newer)
        os.utime(self.storage._path("voice_clones/old/prompt.pt"), (1, 1))
        real_load = safetensors.torch.load
        with (
            mock.patch.object(safetensors.torch, "load", side_effect=_fails_once(ImportError("missing package"), real_load)),
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            self.assertEqual(migrate_clones.main([TRUSTED]), 1)
        self.assertIn("missing package", err.getvalue())
        self.assertEqual(self.storage.get("voice_clones/old/prompt.safetensors"), newer)
        self.assertEqual(self.storage.get("voice_clones/old/prompt.pt"), self.old)

    def test_two_files_with_the_same_date_are_both_left(self):
        # A copy or a restore can give both one date. Picking either could delete the clone.
        self.storage.put("voice_clones/old/prompt.safetensors", srv._prompt_to_safetensors({"ref_audio": AUDIO, "ref_text": "new", "speaker": 0}))
        for name in ("prompt.pt", "prompt.safetensors"):
            os.utime(self.storage._path(f"voice_clones/old/{name}"), (3600, 3600))
        before = self.keys()
        for args in (["--dry-run"], [TRUSTED]):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(migrate_clones.main(args), 1)
            self.assertIn("same date", err.getvalue())
            self.assertEqual(self.keys(), before)

    def test_a_dry_run_says_which_of_two_files_it_would_keep_and_their_dates(self):
        kept = srv._prompt_to_safetensors({"ref_audio": AUDIO, "ref_text": "new", "speaker": 0})
        self.storage.put("voice_clones/old/prompt.safetensors", kept)
        for seconds, clone in ((86400, "prompt.safetensors"), (0, "prompt.pt")):
            os.utime(self.storage._path("voice_clones/old/prompt.safetensors"), (seconds, seconds))
            os.utime(self.storage._path("voice_clones/old/prompt.pt"), (3600, 3600))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
            self.assertIn(f"{clone} is the clone by its date (prompt.pt 1970-01-01T01:00:00+00:00", out.getvalue())


if __name__ == "__main__":
    unittest.main()
