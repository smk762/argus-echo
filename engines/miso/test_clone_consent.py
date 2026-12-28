"""/clone-voice stores a consent record id in meta.json; ECHO_REQUIRE_CONSENT=1 refuses a clone without one."""

import json
import os
from unittest import mock

import torch
from fastapi.testclient import TestClient

import miso_server as srv
from test_clone_pipeline import SR, CloneVoiceTest, _archive, _LocalStorageCase

CONSENT = "consent:" + ("ab" * 32)


class CloneConsentTest(_LocalStorageCase):
    def setUp(self):
        super().setUp()
        self.client = TestClient(srv.app)
        CloneVoiceTest._preprocess(self, torch.full((3 * SR,), 0.25))

    def clone(self, **data):
        return self.client.post(
            "/clone-voice",
            files=[("audio", ("a.wav", b"clip-0", "audio/wav"))],
            data={"companion_id": "alice", "reference_text": "hello there", **data},
        )

    def meta(self):
        return json.loads(self.storage.get("voice_clones/alice/meta.json"))

    def test_default_off_clones_without_a_consent_id(self):
        r = self.clone()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(self.meta()["consent_id"])
        self.assertIsNone(r.json()["consent_id"])

    def test_a_consent_id_is_stored_in_meta_json(self):
        r = self.clone(consent_id=CONSENT)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.meta()["consent_id"], CONSENT)
        self.assertEqual(r.json()["consent_id"], CONSENT)

    def test_require_consent_refuses_a_clone_without_one(self):
        with mock.patch.dict(os.environ, {"ECHO_REQUIRE_CONSENT": "1"}):
            r = self.clone()
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("consent_id", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])

    def test_require_consent_accepts_a_clone_that_names_one(self):
        with mock.patch.dict(os.environ, {"ECHO_REQUIRE_CONSENT": "1"}):
            r = self.clone(consent_id=CONSENT)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.meta()["consent_id"], CONSENT)

    def test_a_malformed_consent_id_is_422(self):
        r = self.clone(consent_id="../etc/passwd")
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("consent_id", r.json()["error"])
        self.assertEqual(self.storage.list_keys("voice_clones/"), [])


class ImportConsentTest(_LocalStorageCase):
    def _import(self, meta, **data):
        archive = _archive({"ref_audio": torch.full((SR,), 0.25), "speaker": 0}, {"companion_id": "alice", **meta})
        r = TestClient(srv.app).post(
            "/clones/import", files={"archive": ("v.zip", archive, "application/zip")}, data=data
        )
        self.assertEqual(r.status_code, 200, r.text)
        return json.loads(self.storage.get("voice_clones/alice/meta.json"))["consent_id"]

    def test_an_import_keeps_the_archives_consent_and_never_the_replaced_clones(self):
        self.assertEqual(self._import({"consent_id": CONSENT}), CONSENT)
        self.assertEqual(self._import({"consent_id": CONSENT}, replace="true"), CONSENT)
        for unusable in ({}, {"consent_id": "../etc/passwd"}, {"consent_id": 7}):
            self.assertIsNone(self._import(unusable, replace="true"))

    def test_require_consent_refuses_an_archive_without_one_and_leaves_the_clone(self):
        with mock.patch.dict(os.environ, {"ARGUS_ECHO_REQUIRE_CONSENT": "1"}):
            self.assertEqual(self._import({"consent_id": CONSENT}), CONSENT)
            before = self.storage.get("voice_clones/alice/meta.json")
            for unusable in ({}, {"consent_id": "../etc/passwd"}, {"consent_id": 7}):
                archive = _archive({"ref_audio": torch.full((SR,), 0.5), "speaker": 0}, {"companion_id": "alice", **unusable})
                r = TestClient(srv.app).post(
                    "/clones/import",
                    files={"archive": ("v.zip", archive, "application/zip")},
                    data={"replace": "true"},
                )
                self.assertEqual(r.status_code, 422, r.text)
                self.assertIn("consent_id", r.json()["error"])
        self.assertEqual(self.storage.get("voice_clones/alice/meta.json"), before)
