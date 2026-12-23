"""/clone-voice stores a consent record id in meta.json; ECHO_REQUIRE_CONSENT=1 refuses a clone without one."""

import json
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from test_clones import _Base, icl_item, wav_bytes  # noqa: E402

import tts_server  # noqa: E402
from argus_cortex import ModelState  # noqa: E402
from tts_server import TTSModelManager  # noqa: E402

CONSENT = "consent:" + ("ab" * 32)


class CloneConsentTests(_Base):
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

    def clone(self, **data):
        return self.client.post(
            "/clone-voice",
            files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
            data={"companion_id": "carol", "reference_text": "the transcript", **data},
        )

    def meta(self):
        return json.loads(self.s3.objects["voice_clones/carol/meta.json"])

    def test_default_off_clones_without_a_consent_id(self):
        r = self.clone()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIsNone(self.meta()["consent_id"])

    def test_a_consent_id_is_stored_in_meta_json(self):
        r = self.clone(consent_id=CONSENT)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.meta()["consent_id"], CONSENT)
        self.assertEqual(r.json()["consent_id"], CONSENT)

    def test_require_consent_refuses_a_clone_without_one(self):
        with mock.patch.dict("os.environ", {"ECHO_REQUIRE_CONSENT": "1"}):
            r = self.clone()
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("consent_id", r.json()["error"])
        self.base.create_voice_clone_prompt.assert_not_called()
        self.assertEqual(self.s3.objects, {})

    def test_require_consent_accepts_a_clone_that_names_one(self):
        with mock.patch.dict("os.environ", {"ECHO_REQUIRE_CONSENT": "1"}):
            r = self.clone(consent_id=CONSENT)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.meta()["consent_id"], CONSENT)

    def test_a_malformed_consent_id_is_422(self):
        r = self.clone(consent_id="../etc/passwd")
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("consent_id", r.json()["error"])
        self.base.create_voice_clone_prompt.assert_not_called()
