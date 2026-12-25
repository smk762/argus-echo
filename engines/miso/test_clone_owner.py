"""An owned clone answers 404 to every other consumer on download, replace and delete; a clone with no recorded owner
stays open to every consumer (smk762/argus-echo#141, docs/api.md#clone-owners). The check runs under the clone's
write lock, so a re-clone or replace can't overwrite another consumer's clone or take it over."""

import io
import json
import os
from unittest import mock

import httpx
import torch
from fastapi.testclient import TestClient

import miso_server as srv
import test_clone_pipeline as pipeline
from test_clone_pipeline import SR, _archive, _LocalStorageCase

MASK, COMPOSER = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
TOKENS = f"argus-mask:{MASK},agent-composer:{COMPOSER}"


class CloneOwnerTest(_LocalStorageCase):
    def setUp(self):
        super().setUp()
        self.client = TestClient(srv.app)
        pipeline.CloneVoiceTest._preprocess(self, torch.full((3 * SR,), 0.25))
        pipeline.CloneVoiceTest._stt(self, lambda req, i: httpx.Response(500))
        env = mock.patch.dict(os.environ, {"ECHO_CLONE_TOKENS": TOKENS})
        env.start()
        self.addCleanup(env.stop)

    def own(self, cid, owner="argus-mask"):
        prompt = srv._prompt_to_safetensors({"ref_audio": torch.zeros(SR), "ref_text": "hi", "speaker": 0, "sample_rate": SR})
        self.storage.put(f"voice_clones/{cid}/prompt.safetensors", prompt, "application/octet-stream")
        meta = {"companion_id": cid, "name": cid, **({"owner": owner} if owner != "-" else {})}
        self.storage.put(f"voice_clones/{cid}/meta.json", json.dumps(meta).encode(), "application/json")

    def stored(self):
        return {k: self.storage.get(k) for k in self.storage.list_keys("voice_clones/")}

    def meta(self, cid="alice"):
        return json.loads(self.storage.get(f"voice_clones/{cid}/meta.json"))

    @staticmethod
    def auth(token):
        return {"Authorization": f"Bearer {token}"} if token else {}

    def download(self, token, cid="alice"):
        return self.client.get(f"/clones/{cid}/download", headers=self.auth(token))

    def delete(self, token, cid="alice"):
        return self.client.delete(f"/clones/{cid}", headers=self.auth(token))

    def import_(self, token, cid="alice", replace=True):
        data = _archive({"ref_audio": torch.zeros(SR)}, {"name": "Imported"})
        return self.client.post(
            "/clones/import",
            files={"archive": ("a.zip", data, "application/zip")},
            data={"companion_id": cid, "replace": str(replace).lower()},
            headers=self.auth(token),
        )

    def clone(self, token, cid="alice"):
        return self.client.post(
            "/clone-voice",
            files=[("audio", ("a.wav", b"clip-0", "audio/wav"))],
            data={"companion_id": cid, "reference_text": "my own words"},
            headers=self.auth(token),
        )

    def test_another_consumer_gets_404_and_changes_nothing(self):
        self.own("alice")
        before = self.stored()
        self.assertEqual(self.download(COMPOSER).status_code, 404)
        for replace in (True, False):
            self.assertEqual(self.import_(COMPOSER, replace=replace).status_code, 404)
        self.assertEqual(self.clone(COMPOSER).status_code, 404)
        self.assertEqual(self.delete(COMPOSER).status_code, 404)
        self.assertEqual(self.client.delete("/clones/ALICE", headers=self.auth(COMPOSER)).status_code, 404)
        self.assertEqual(self.stored(), before)  # not overwritten, not taken over, not deleted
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
        self.assertEqual(self.stored(), {})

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
        with mock.patch.dict(os.environ, {"ECHO_CLONE_TOKENS": "", "ECHO_CLONE_INSECURE": "1"}):
            self.assertEqual(self.download(None).status_code, 404)
            self.assertEqual(self.delete(None).status_code, 404)
            self.assertEqual(self.download(None, "bob").status_code, 200)
            r = self.import_(None, "bob")
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIsNone(self.meta("bob")["owner"])
            self.assertEqual(self.delete(None, "bob").status_code, 200)

    def test_the_owner_check_runs_under_the_clones_write_lock(self):
        real, held = srv._owned_by_another, []

        def checked(companion_id, consumer):
            held.append(srv._clone_write_lock(companion_id).locked())
            return real(companion_id, consumer)

        self.own("alice")
        with mock.patch.object(srv, "_owned_by_another", checked):
            for call in (self.download, self.import_, self.clone, self.delete):
                self.assertEqual(call(COMPOSER).status_code, 404)
        self.assertEqual(held, [True] * 4)

    def _fail_put_for(self, target_key):
        real_put = self.storage.put

        def failing_put(key, data, content_type="application/octet-stream"):
            if key == target_key:
                raise RuntimeError(f"boom on {key}")
            return real_put(key, data, content_type)

        return mock.patch.object(self.storage, "put", side_effect=failing_put)

    def _clone_raw(self, client, token, cid="alice"):
        return client.post(
            "/clone-voice",
            files=[("audio", ("a.wav", b"clip-0", "audio/wav"))],
            data={"companion_id": cid, "reference_text": "my own words"},
            headers=self.auth(token),
        )

    def test_failed_meta_write_leaves_no_unowned_clone_on_create_or_import(self):
        client = TestClient(srv.app, raise_server_exceptions=False)
        with self._fail_put_for("voice_clones/new-clone/meta.json"):
            r = self._clone_raw(client, MASK, "new-clone")
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.download(COMPOSER, "new-clone").status_code, 404)
        self.assertNotIn("voice_clones/new-clone/prompt.pt", srv._clone_cache)

        with self._fail_put_for("voice_clones/new-import/meta.json"):
            r = self.import_(MASK, "new-import", replace=False)
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.download(COMPOSER, "new-import").status_code, 404)
        self.assertNotIn("voice_clones/new-import/prompt.pt", srv._clone_cache)

    def test_failed_prompt_write_rolls_back_meta_on_new_clone_and_import(self):
        client = TestClient(srv.app, raise_server_exceptions=False)
        with self._fail_put_for("voice_clones/new-clone/prompt.safetensors"):
            r = self._clone_raw(client, MASK, "new-clone")
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.client.get("/clones").json()["clones"], [])
        self.assertNotIn("voice_clones/new-clone/prompt.pt", srv._clone_cache)

        with self._fail_put_for("voice_clones/new-import/prompt.safetensors"):
            r = self.import_(MASK, "new-import", replace=False)
        self.assertEqual(r.status_code, 500)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.client.get("/clones").json()["clones"], [])
        self.assertNotIn("voice_clones/new-import/prompt.pt", srv._clone_cache)

    def test_a_file_missing_from_storage_is_not_reported_as_another_consumers_clone(self):
        # 404 on import means "that id is someone else's". LocalStorage raises FileNotFoundError when its directory
        # goes away under a write: the server's fault, so a 500.
        gone = FileNotFoundError(2, "No such file or directory", "/data/voice_clones/new-import")
        with mock.patch.object(self.storage, "put", side_effect=gone):
            r = self.import_(MASK, "new-import", replace=False)
        self.assertEqual(r.status_code, 500, r.text)
        self.own("alice")
        self.assertEqual(self.import_(COMPOSER, "alice").status_code, 404)

    def test_failed_write_on_replace_preserves_existing_clone_and_owner(self):
        self.own("alice")
        key = "voice_clones/alice/prompt.pt"
        cached = srv._load_clone("alice")
        before = self.stored()
        client = TestClient(srv.app, raise_server_exceptions=False)

        # Failed meta.json write leaves the existing prompt, meta.json and cache untouched.
        for call in (
            lambda: self._clone_raw(client, MASK, "alice"),
            lambda: self.import_(MASK, "alice", replace=True),
        ):
            with self._fail_put_for("voice_clones/alice/meta.json"):
                r = call()
            self.assertEqual(r.status_code, 500)
            self.assertEqual(self.stored(), before)
            self.assertIs(srv._clone_cache[key], cached)
            self.assertEqual(self.download(COMPOSER, "alice").status_code, 404)

        # Failed prompt write restores previous meta.json and evicts _clone_cache.
        for call in (
            lambda: self._clone_raw(client, MASK, "alice"),
            lambda: self.import_(MASK, "alice", replace=True),
        ):
            srv._load_clone("alice")
            self.assertIn(key, srv._clone_cache)
            with self._fail_put_for(srv._prompt_object(key)):
                r = call()
            self.assertEqual(r.status_code, 500)
            self.assertEqual(self.stored(), before)
            self.assertNotIn(key, srv._clone_cache)
            self.assertEqual(self.download(COMPOSER, "alice").status_code, 404)
            self.assertEqual(self.download(MASK, "alice").status_code, 200)

    def speak(self, path, token, cid="alice"):
        return self.client.post(path, json={"text": "hello", "voice_clone_id": cid}, headers=self.auth(token))

    def test_only_the_owner_synthesises_in_an_owned_clones_voice(self):
        # /synthesise and /synthesise/stream speak in an owned clone's voice only for its owner's bearer; anyone else
        # gets the answer a missing clone gets. A clone with no recorded owner stays open to every caller.
        self.own("alice")
        self.own("bob", "-")
        reached = ValueError("reached generation")
        with (
            mock.patch.object(srv._mgr, "ensure_ready", mock.AsyncMock()),
            mock.patch.object(srv, "_prepare_generation", side_effect=reached),
        ):
            for path in ("/synthesise", "/synthesise/stream"):
                with self.subTest(path=path):
                    for token in (None, COMPOSER, "not-a-token-0123456789"):
                        r = self.speak(path, token)
                        self.assertEqual(r.status_code, 422, r.text)
                        self.assertEqual(r.json()["error"], "Voice clone not found: alice")
                    self.assertEqual(self.speak(path, None, "voice_clones/alice/prompt.pt").status_code, 422)
                    self.assertEqual(self.speak(path, MASK).json()["error"], "reached generation")
                    self.assertEqual(self.speak(path, None, "bob").json()["error"], "reached generation")

    def test_the_owner_is_checked_again_as_the_prompt_is_loaded(self):
        # The route checks the owner before the model loads, and the prompt is read later. A clone with no owner
        # that a consumer re-creates or imports in between is theirs: the caller who passed the first check must not
        # be handed the new owner's voice. The second check and the load are one step under the clone's write lock.
        self.own("alice", "-")
        taken_over = mock.AsyncMock(side_effect=lambda: self.own("alice", "argus-mask"))
        resolved = []
        real = srv._resolve_context

        def resolve(req, consumer=None):
            resolved.append(real(req, consumer))
            raise ValueError("reached generation")

        for path in ("/synthesise", "/synthesise/stream"):
            for token, error in ((None, "Voice clone not found: alice"), (COMPOSER, "Voice clone not found: alice"),
                                 (MASK, "reached generation")):
                with self.subTest(path=path, token=token):
                    self.own("alice", "-")
                    srv._clone_cache.clear()
                    resolved.clear()
                    with (
                        mock.patch.object(srv._mgr, "ensure_ready", taken_over),
                        mock.patch.object(srv, "_resolve_context", resolve),
                    ):
                        r = self.speak(path, token)
                    self.assertEqual(r.status_code, 422, r.text)
                    self.assertEqual(r.json()["error"], error)
                    self.assertEqual(len(resolved), 1 if token == MASK else 0)

    def test_a_caller_that_names_no_consumer_gets_no_owned_clone(self):
        # consumer used to default to a sentinel that skipped the owner check, so any caller of _resolve_context or
        # _prepare_generation that left it out (as _generate_audio and _generate_stream_chunks do when they are not
        # handed a prepared generation) spoke in anyone's clone. Left out, it is the caller with no bearer.
        self.own("alice")
        self.own("bob", "-")
        owned = srv.SynthesiseRequest(text="hello", voice_clone_id="alice")
        for resolve in (srv._resolve_context, srv._prepare_generation):
            for clone_id in ("alice", "voice_clones/alice/prompt.pt"):
                with self.subTest(resolve=resolve.__name__, clone_id=clone_id):
                    srv._clone_cache.clear()
                    req = srv.SynthesiseRequest(text="hello", voice_clone_id=clone_id)
                    with self.assertRaisesRegex(ValueError, "Voice clone not found"):
                        resolve(req)
        for generate in (srv._generate_audio, lambda req: list(srv._generate_stream_chunks(req, mock.Mock()))):
            with self.assertRaisesRegex(ValueError, "Voice clone not found: alice"):
                generate(owned)
        # Its owner still gets it, and a clone with no recorded owner stays open to a caller that names nobody.
        speaker, context, meta = srv._resolve_context(owned, "argus-mask")
        self.assertEqual((context[0].text, meta["owner"]), ("hi", "argus-mask"))
        _, context, meta = srv._resolve_context(srv.SynthesiseRequest(text="hello", voice_clone_id="bob"))
        self.assertEqual((context[0].text, meta.get("owner")), ("hi", None))

    def test_the_listing_never_carries_a_clones_transcript(self):
        # GET /clones takes no token. A meta.json from an older writer may hold the reference transcript, which is
        # otherwise only in the prompt, behind the owner's token.
        self.own("alice")
        meta = {**self.meta(), "ref_text": "what alice said", "reference_text": "what alice said"}
        self.storage.put("voice_clones/alice/meta.json", json.dumps(meta).encode(), "application/json")
        r = self.client.get("/clones")
        self.assertEqual(r.status_code, 200, r.text)
        (listed,) = r.json()["clones"]
        self.assertNotIn("what alice said", r.text)
        self.assertEqual({k: v for k, v in meta.items() if "text" not in k and k != "owner"}, listed)
        self.assertEqual(self.meta()["ref_text"], "what alice said")  # the stored file is untouched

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

    def test_the_owner_check_and_the_load_hold_the_clones_write_lock(self):
        self.own("alice")
        lock = srv._clone_write_lock("alice")
        held = []
        real_owned, real_load = srv._owned_by_another, srv._load_clone
        with (
            mock.patch.object(srv, "_owned_by_another", lambda *a: held.append(lock.locked()) or real_owned(*a)),
            mock.patch.object(srv, "_load_clone", lambda *a: held.append(lock.locked()) or real_load(*a)),
        ):
            prompt, meta = srv._load_clone_for("alice", "argus-mask")
        self.assertEqual(held, [True, True])
        self.assertFalse(lock.locked())
        self.assertEqual(meta["owner"], "argus-mask")
        self.assertEqual(prompt["ref_text"], "hi")
        with self.assertRaisesRegex(ValueError, "Voice clone not found: alice"):
            srv._load_clone_for("alice", None)

    def test_corrupt_meta_is_not_read_as_no_owner(self):
        self.own("alice")
        for bad in (b"{truncated", b"\xff\xfe", b"[]", b"null"):
            self.storage.put("voice_clones/alice/meta.json", bad)
            with self.subTest(meta=bad), self.assertRaises(RuntimeError):
                srv._load_clone_for("alice", None)

    def test_a_delete_that_fails_half_way_is_an_error_and_keeps_the_owner(self):
        # A failed object delete used to be skipped and the clone reported deleted. With meta.json gone and the prompt
        # left, the clone had no owner, so any caller could download, replace or speak in it.
        self.own("alice")
        srv._load_clone("alice")
        client = TestClient(srv.app, raise_server_exceptions=False)
        real_delete, real_list = self.storage.delete, self.storage.list_keys

        def delete(key):
            if key.endswith("prompt.safetensors"):
                raise OSError("device busy")
            return real_delete(key)

        with (
            mock.patch.object(self.storage, "delete", delete),
            # meta.json listed first, as a walk may give it: the order of the listing must not decide what survives
            mock.patch.object(self.storage, "list_keys", lambda prefix: sorted(real_list(prefix))),
        ):
            r = client.delete("/clones/alice", headers=self.auth(MASK))
        self.assertEqual(r.status_code, 500, r.text)
        self.assertEqual(r.json()["error"], "Failed to delete clone")
        self.assertNotIn("prompt.safetensors", r.text)
        self.assertEqual(self.meta()["owner"], "argus-mask")
        self.assertIn("voice_clones/alice/prompt.safetensors", self.stored())
        self.assertNotIn("voice_clones/alice/prompt.pt", srv._clone_cache)
        self.assertEqual(self.download(COMPOSER).status_code, 404)
        # The owner's next delete finishes it.
        self.assertEqual(self.delete(MASK).status_code, 200)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.delete(MASK).status_code, 404)

    def test_a_delete_removes_the_owner_record_last(self):
        self.own("alice")
        order = []
        real_delete = self.storage.delete
        with mock.patch.object(self.storage, "delete", lambda key: order.append(key) or real_delete(key)):
            self.assertEqual(self.delete(MASK).status_code, 200)
        self.assertEqual(order, ["voice_clones/alice/prompt.safetensors", "voice_clones/alice/meta.json"])
