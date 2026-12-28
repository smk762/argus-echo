"""Clone storage safety: companion ids can't escape `voice_clones/{id}/`, and
a stored prompt.pt (an older version's pickle) is never read."""

import asyncio
import json
import pickle
import tempfile
import threading
import unittest
from collections import OrderedDict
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
    return srv._prompt_to_safetensors({"ref_audio": torch.zeros(10), "ref_text": "hi", "speaker": 0, **extra})


class CloneIdSafetyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.storage = srv.LocalStorage(self.tmp.name, "http://x")
        for cid in ("alice", "bob"):
            self.storage.put(f"voice_clones/{cid}/prompt.safetensors", _prompt_bytes())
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
        self.assertTrue(self.storage.exists("voice_clones/alice/prompt.safetensors"))
        self.assertTrue(self.storage.exists("voice_clones/bob/prompt.safetensors"))
        self.assertTrue(self.storage.exists("media/keep.wav"))
        self.assertTrue(srv._delete_clone("alice"))

    def test_delete_failure_hides_the_exception_text(self):
        with mock.patch.object(srv, "_delete_clone", side_effect=OSError("/data/voice_clones/alice/prompt.safetensors")):
            resp = asyncio.run(srv.delete_clone("alice", None))
        self.assertEqual(resp.status_code, 500)
        body = json.loads(resp.body)
        self.assertEqual(body["error"], "Failed to delete clone")
        self.assertTrue(body.get("request_id"))
        self.assertNotIn("/data/", resp.body.decode())
        self.assertTrue(self.storage.exists("voice_clones/alice/prompt.safetensors"))
        self.assertTrue(self.storage.exists("voice_clones/bob/prompt.safetensors"))

    def _plant(self, cid, name=None, created_at=0):
        meta = {"companion_id": cid, "created_at": created_at}
        if name is not None:
            meta["name"] = name
        self.storage.put(f"voice_clones/{cid}/prompt.safetensors", _prompt_bytes())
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
        self.assertFalse(self.storage.exists("voice_clones/bob/prompt.safetensors"))
        self.assertTrue(self.storage.exists("voice_clones/alice-smith/prompt.safetensors"))
        self.assertTrue(self.storage.exists("voice_clones/alice/prompt.safetensors"))

    def test_resolve_ambiguous_slug_deletes_nothing(self):
        self._plant("alpha", name="Cool Voice", created_at=10)
        self._plant("beta", name="Cool  Voice", created_at=5)
        self.assertIsNone(srv._resolve_clone_companion_id("cool-voice"))
        self.assertFalse(srv._delete_clone("cool-voice"))
        resp = asyncio.run(srv.delete_clone("cool-voice", None))
        self.assertEqual(resp.status_code, 404)
        for cid in ("alpha", "beta", "alice", "bob"):
            self.assertTrue(self.storage.exists(f"voice_clones/{cid}/prompt.safetensors"), cid)

    def test_resolve_ambiguous_exact_name_returns_none(self):
        self._plant("alpha", name="Twin", created_at=10)
        self._plant("beta", name="twin", created_at=5)
        self.assertIsNone(srv._resolve_clone_companion_id("Twin"))
        self.assertFalse(srv._delete_clone("Twin"))
        self.assertTrue(self.storage.exists("voice_clones/alpha/prompt.safetensors"))
        self.assertTrue(self.storage.exists("voice_clones/beta/prompt.safetensors"))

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

    def test_a_stored_pickle_is_never_read(self):
        evil = pickle.dumps({"ref_audio": _Boom()})  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle -- the attack payload; the test proves it is never loaded
        self.storage.put("voice_clones/evil/prompt.pt", evil)
        _PAYLOAD_RAN.clear()
        read = []
        real_get = self.storage.get
        with (
            mock.patch.object(self.storage, "get", side_effect=lambda key: read.append(key) or real_get(key)),
            mock.patch.object(torch, "load", side_effect=AssertionError("a server unpickled a stored clone")),
        ):
            with self.assertRaisesRegex(srv.CloneNotMigratedError, "migrate_clones.py"):
                srv._load_clone("evil")
            resp = asyncio.run(srv.download_clone("evil", None))
        self.assertEqual(resp.status_code, 422)
        self.assertIn("migrate_clones.py", json.loads(resp.body)["error"])
        self.assertNotIn("voice_clones/evil/prompt.pt", read)
        self.assertEqual(_PAYLOAD_RAN, [])
        self.assertNotIn("voice_clones/evil/prompt.pt", srv._clone_cache)

    def test_an_unmigrated_clone_still_takes_its_id_and_can_be_deleted(self):
        self.storage.put("voice_clones/old/prompt.pt", b"a pickle")
        self.assertTrue(srv._clone_stored("voice_clones/old/prompt.pt"))
        self.assertEqual(srv._resolve_clone_companion_id("old"), "old")
        self.assertTrue(srv._delete_clone("old"))
        self.assertEqual(self.storage.list_keys("voice_clones/old/"), [])

    def test_concurrent_load_clone_eviction_is_serialized(self):
        armed = threading.Event()
        entered_move = threading.Event()
        allow_continue = threading.Event()

        class _CoordinatedCache(OrderedDict):
            def move_to_end(self, key, last=True):
                super().move_to_end(key, last=last)
                if armed.is_set() and key == "voice_clones/alice/prompt.pt" and not entered_move.is_set():
                    entered_move.set()
                    allow_continue.wait(timeout=0.05)

            def popitem(self, last=True):
                item = super().popitem(last=last)
                if armed.is_set():
                    allow_continue.set()
                return item

        cache = _CoordinatedCache()
        errors: list[BaseException] = []

        with (
            mock.patch.object(srv, "_clone_cache", cache),
            mock.patch.object(srv, "_CLONE_CACHE_MAX", 1),
        ):
            srv._load_clone("alice")
            armed.set()

            def hit_alice():
                try:
                    prompt = srv._load_clone("alice")
                    self.assertEqual(prompt["ref_text"], "hi")
                except BaseException as exc:  # pragma: no cover - captured on unguarded dev
                    errors.append(exc)

            def load_bob():
                try:
                    prompt = srv._load_clone("bob")
                    self.assertEqual(prompt["ref_text"], "hi")
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            t1 = threading.Thread(target=hit_alice)
            t2 = threading.Thread(target=load_bob)
            t1.start()
            self.assertTrue(entered_move.wait(timeout=1.0))
            t2.start()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)

        self.assertEqual(errors, [])

    def test_load_clone_validates_structure(self):
        from safetensors.torch import save

        self.storage.put("voice_clones/bad/prompt.safetensors", save({"other": torch.zeros(1)}))
        with self.assertRaisesRegex(ValueError, "malformed"):
            srv._load_clone("bad")
        prompt = srv._load_clone("alice")
        self.assertTrue(torch.is_tensor(prompt["ref_audio"]))

    def test_load_clone_maps_parser_errors_to_malformed(self):
        self.storage.put("voice_clones/bad/prompt.safetensors", b"not-safetensors")
        with mock.patch.object(srv, "_prompt_from_safetensors", side_effect=TypeError("missing field")):
            with self.assertRaisesRegex(ValueError, "malformed"):
                srv._load_clone("bad")


class StorageOutageTest(unittest.TestCase):
    """Only a clone that isn't there is "not found": a client told that may drop the voice or make it again."""

    KEY = "voice_clones/alice/prompt.pt"

    def setUp(self):
        self.store = mock.Mock(spec=srv.Storage)
        patcher = mock.patch.object(srv, "_storage", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        srv._clone_cache.clear()

    def test_storage_that_is_down_is_not_a_missing_clone(self):
        self.store.get.side_effect = self.store.exists.side_effect = ConnectionError("storage is down")
        with self.assertRaises(ConnectionError):
            srv._load_clone(self.KEY)

    def test_a_stored_clone_that_could_not_be_read_is_not_missing(self):
        self.store.get.side_effect = TimeoutError("read timed out")
        self.store.exists.return_value = True
        with self.assertRaises(TimeoutError):
            srv._load_clone(self.KEY)

    def test_a_missing_clone_is_still_not_found(self):
        self.store.get.side_effect = FileNotFoundError()
        self.store.exists.return_value = False
        with self.assertRaisesRegex(ValueError, "not found"):
            srv._load_clone(self.KEY)

    def test_synthesis_answers_an_outage_with_a_500(self):
        self.store.get.side_effect = self.store.exists.side_effect = ConnectionError("storage is down")
        with (
            mock.patch.object(srv, "_owned_by_another", return_value=False),
            mock.patch.object(srv._mgr, "ensure_ready", mock.AsyncMock()),
        ):
            r = asyncio.run(srv.synthesise(srv.SynthesiseRequest(text="hi", voice_clone_id=self.KEY)))
        self.assertEqual(r.status_code, 500)


if __name__ == "__main__":
    unittest.main()
