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
        buf = io.BytesIO()
        torch.save({"ref_audio": torch.zeros(SR), "ref_text": "hi", "speaker": 0, "sample_rate": SR}, buf)
        self.storage.put(f"voice_clones/{cid}/prompt.pt", buf.getvalue(), "application/octet-stream")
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
