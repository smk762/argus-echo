"""migrate_clones.py: stored pickles become prompt.safetensors, and nothing is lost when one can't."""

import io
import json
import os
import pickle
import tempfile
import unittest
from unittest import mock

import torch

import migrate_clones
import miso_server as srv

AUDIO = torch.linspace(-0.5, 0.5, 2400)


class _Boom:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def _pickled(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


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
        self.assertEqual(migrate_clones.main([]), 0)
        self.assertEqual(self.keys(), ["voice_clones/old/meta.json", "voice_clones/old/prompt.safetensors"])
        self.assertEqual(self.storage.get("voice_clones/old/meta.json"), meta)
        prompt = srv._load_clone("voice_clones/old/prompt.pt")  # the id clients hold
        self.assertTrue(torch.equal(prompt["ref_audio"], AUDIO))
        self.assertEqual((prompt["ref_text"], prompt["speaker"], prompt["sample_rate"]), ("old words", 3, srv.SAMPLE_RATE))
        self.assertEqual(migrate_clones.main([]), 0)  # again: nothing to do

    def test_dry_run_changes_nothing_and_keep_leaves_the_pickle(self):
        before = self.keys()
        self.assertEqual(migrate_clones.main(["--dry-run"]), 0)
        self.assertEqual(self.keys(), before)
        self.assertEqual(migrate_clones.main(["--keep"]), 0)
        self.assertEqual(self.keys(), sorted([*before, "voice_clones/old/prompt.safetensors"]))
        self.assertEqual(self.storage.get("voice_clones/old/prompt.pt"), self.old)

    def test_a_clone_made_again_since_is_not_overwritten_by_its_old_pickle(self):
        newer = srv._prompt_to_safetensors({"ref_audio": AUDIO * 0.5, "ref_text": "new", "speaker": 0})
        self.storage.put("voice_clones/old/prompt.safetensors", newer)
        with mock.patch.object(torch, "load", side_effect=AssertionError("unpickled for nothing")):
            self.assertEqual(migrate_clones.main([]), 0)
        self.assertEqual(self.storage.get("voice_clones/old/prompt.safetensors"), newer)
        self.assertNotIn("voice_clones/old/prompt.pt", self.keys())

    def test_what_cannot_be_converted_is_left_and_fails_the_run(self):
        evil = pickle.dumps({"ref_audio": _Boom()})  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it does not run
        self.storage.put("voice_clones/evil/prompt.pt", evil)
        self.storage.put("voice_clones/other/prompt.pt", _pickled({"gpt_cond_latent": AUDIO}))
        with mock.patch("os.system") as system:
            self.assertEqual(migrate_clones.main([]), 1)
        system.assert_not_called()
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
            self.assertEqual(migrate_clones.main([]), 1)
        self.assertEqual(real_get("voice_clones/old/prompt.pt"), self.old)


if __name__ == "__main__":
    unittest.main()
