"""Clone storage safety: companion ids can't escape `voice_clones/{id}/`, and
stored prompt.pt blobs are never unpickled with code execution."""

import asyncio
import io
import json
import pickle
import tempfile
import unittest
from unittest import mock

import torch

import miso_server as srv


_PAYLOAD_RAN: list[str] = []


def _payload(marker: str) -> str:
    # A module-level callable this test controls. Pickle records os.system as posix.system, so patching os.system
    # could never see the payload run; this hook is what the unpickler would call, and it records that it ran.
    _PAYLOAD_RAN.append(marker)
    return marker


class _Boom:
    def __reduce__(self):
        return (_payload, ("pwned",))


def _prompt_bytes(**extra) -> bytes:
    buf = io.BytesIO()
    torch.save({"ref_audio": torch.zeros(10), "ref_text": "hi", "speaker": 0, **extra}, buf)
    return buf.getvalue()


class CloneIdSafetyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.storage = srv.LocalStorage(self.tmp.name, "http://x")
        for cid in ("alice", "bob"):
            self.storage.put(f"voice_clones/{cid}/prompt.pt", _prompt_bytes())
            self.storage.put(f"voice_clones/{cid}/meta.json", b'{"companion_id": "%s"}' % cid.encode())
        self.storage.put("media/keep.wav", b"x")
        patcher = mock.patch.object(srv, "_storage", self.storage)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        srv._clone_cache.clear()

    def test_companion_id_allowlist(self):
        for ok in ("alice", "A_b-9", "x" * 64):
            self.assertTrue(srv._is_valid_companion_id(ok), ok)
        for bad in ("", ".", "..", "a/b", "a\\b", "../x", "a.b", "x" * 65, None):
            self.assertFalse(srv._is_valid_companion_id(bad), bad)

    def test_clone_prompt_key_rejects_arbitrary_keys(self):
        self.assertEqual(srv._clone_prompt_key("alice"), "voice_clones/alice/prompt.pt")
        self.assertEqual(srv._clone_prompt_key("voice_clones/alice/prompt.pt"), "voice_clones/alice/prompt.pt")
        for bad in ("media/keep.wav", "voice_clones/../media/keep.wav", "voice_clones//prompt.pt", "..", "a b"):
            with self.assertRaises(ValueError, msg=bad):
                srv._clone_prompt_key(bad)

    def test_resolve_rejects_traversal_and_empty_segments(self):
        for bad in ("voice_clones/../x", "voice_clones//x", "voice_clones/", "voice_clones/..",
                    "voice_clones/nope", "voice_clones/alice/../bob"):
            self.assertIsNone(srv._resolve_clone_companion_id(bad), bad)
        self.assertEqual(srv._resolve_clone_companion_id("voice_clones/alice"), "alice")
        self.assertEqual(srv._resolve_clone_companion_id("voice_clones/alice/prompt.pt"), "alice")

    def test_delete_traversal_removes_nothing(self):
        for bad in ("voice_clones/../x", "voice_clones//x", "..", "voice_clones/.."):
            self.assertFalse(srv._delete_clone(bad), bad)
        self.assertTrue(self.storage.exists("voice_clones/alice/prompt.pt"))
        self.assertTrue(self.storage.exists("voice_clones/bob/prompt.pt"))
        self.assertTrue(self.storage.exists("media/keep.wav"))
        self.assertTrue(srv._delete_clone("alice"))
        self.assertFalse(self.storage.exists("voice_clones/alice/prompt.pt"))
        self.assertTrue(self.storage.exists("voice_clones/bob/prompt.pt"))

    def _plant(self, cid, name=None, created_at=0):
        meta = {"companion_id": cid, "created_at": created_at}
        if name is not None:
            meta["name"] = name
        self.storage.put(f"voice_clones/{cid}/prompt.pt", _prompt_bytes())
        self.storage.put(f"voice_clones/{cid}/meta.json", json.dumps(meta).encode())

    def test_resolve_exact_name_beats_earlier_slug_match(self):
        # Newer clone is listed first and its id is the query's slug. The older
        # clone's display name is the query. Exact name must win.
        self._plant("alice-smith", name="Something Else", created_at=20)
        self._plant("bob", name="Alice Smith", created_at=1)
        order = [c["companion_id"] for c in srv._list_clones()]
        self.assertLess(order.index("alice-smith"), order.index("bob"))
        self.assertEqual(srv._resolve_clone_companion_id("Alice Smith"), "bob")
        self.assertTrue(srv._delete_clone("Alice Smith"))
        self.assertFalse(self.storage.exists("voice_clones/bob/prompt.pt"))
        self.assertTrue(self.storage.exists("voice_clones/alice-smith/prompt.pt"))
        self.assertTrue(self.storage.exists("voice_clones/alice/prompt.pt"))

    def test_resolve_ambiguous_slug_deletes_nothing(self):
        self._plant("alpha", name="Cool Voice", created_at=10)
        self._plant("beta", name="Cool  Voice", created_at=5)
        self.assertIsNone(srv._resolve_clone_companion_id("cool-voice"))
        self.assertFalse(srv._delete_clone("cool-voice"))
        resp = asyncio.run(srv.delete_clone("cool-voice", None))
        self.assertEqual(resp.status_code, 404)
        for cid in ("alpha", "beta", "alice", "bob"):
            self.assertTrue(self.storage.exists(f"voice_clones/{cid}/prompt.pt"), cid)

    def test_resolve_ambiguous_exact_name_returns_none(self):
        self._plant("alpha", name="Twin", created_at=10)
        self._plant("beta", name="twin", created_at=5)
        self.assertIsNone(srv._resolve_clone_companion_id("Twin"))
        self.assertFalse(srv._delete_clone("Twin"))
        self.assertTrue(self.storage.exists("voice_clones/alpha/prompt.pt"))
        self.assertTrue(self.storage.exists("voice_clones/beta/prompt.pt"))

    def test_resolve_unique_slug_when_no_exact_match(self):
        self._plant("alpha", name="Cool Voice", created_at=3)
        self.assertEqual(srv._resolve_clone_companion_id("cool-voice"), "alpha")
        self.assertEqual(srv._resolve_clone_companion_id("Cool Voice!"), "alpha")
        # A stored id that equals the slug still resolves when it is the only match.
        self._plant("my-voice", name="Other", created_at=1)
        self.assertEqual(srv._resolve_clone_companion_id("My Voice"), "my-voice")

    def test_download_rejects_invalid_id(self):
        with self.assertRaises(ValueError):
            srv._build_clone_zip("../media")
        resp = asyncio.run(srv.download_clone("a.b"))
        self.assertEqual(resp.status_code, 422)

    def test_clone_voice_rejects_invalid_companion_id(self):
        for bad in ("../../media/x", "other/../victim", "", "a.b"):
            resp = asyncio.run(
                srv.clone_voice(audio=[mock.Mock()], reference_text="", companion_id=bad, voice_name="", consent_id="")
            )
            self.assertEqual(resp.status_code, 422, bad)

    def test_load_clone_uses_weights_only(self):
        self.storage.put("voice_clones/evil/prompt.pt", pickle.dumps({"ref_audio": _Boom()}))  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it is never loaded
        _PAYLOAD_RAN.clear()
        with mock.patch.object(torch, "load", wraps=torch.load) as load:
            with self.assertRaises(ValueError):
                srv._load_clone("evil")
        self.assertEqual(_PAYLOAD_RAN, [], "the stored pickle's payload ran")
        self.assertTrue(load.called)
        for call in load.call_args_list:
            self.assertIs(call.kwargs.get("weights_only"), True)
        self.assertNotIn("voice_clones/evil/prompt.pt", srv._clone_cache)

    def test_load_clone_validates_structure(self):
        buf = io.BytesIO()
        torch.save({"ref_text": "no audio"}, buf)
        self.storage.put("voice_clones/bad/prompt.pt", buf.getvalue())
        with self.assertRaises(ValueError):
            srv._load_clone("bad")
        prompt = srv._load_clone("alice")
        self.assertTrue(torch.is_tensor(prompt["ref_audio"]))


if __name__ == "__main__":
    unittest.main()
