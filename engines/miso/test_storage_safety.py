"""LocalStorage: keys stay under the root, a failed write leaves no temp file,
a write survives a concurrent delete's pruning, and S3 has no default credentials."""

import os
import tempfile
import unittest
import uuid
from unittest import mock

from fastapi.testclient import TestClient

import miso_server as srv


class LocalStorageTest(unittest.TestCase):
    def setUp(self):
        self.outer = tempfile.TemporaryDirectory()
        self.addCleanup(self.outer.cleanup)
        self.root = os.path.join(self.outer.name, "data")
        self.storage = srv.LocalStorage(self.root, "http://x")
        with open(os.path.join(self.outer.name, "secret.txt"), "w") as f:
            f.write("secret")
        patcher = mock.patch.object(srv, "_storage", self.storage)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(srv.app)

    def _all_files(self):
        return [name for _d, _dirs, files in os.walk(self.root) for name in files]

    def test_keys_cannot_leave_the_root(self):
        for bad in ("../secret.txt", "a/../../secret.txt", "..", "a\x00b", "a\\..\\b"):
            with self.assertRaises(ValueError, msg=bad):
                self.storage._path(bad)
        self.assertEqual(self.storage._path("/etc/passwd"), os.path.join(self.root, "etc/passwd"))
        self.assertEqual(self.storage._path("a/../b.wav"), os.path.join(self.root, "b.wav"))

    def test_an_unnormalised_root_still_stores_and_confines(self):
        for root in (self.root + "/", os.path.join(self.root, ".", "")):
            storage = srv.LocalStorage(root, "http://x")
            storage.put("generated/a.wav", b"RIFF")
            self.assertEqual(storage.get("generated/a.wav"), b"RIFF")
            self.assertEqual(storage.list_keys("generated/"), ["generated/a.wav"])
            with self.assertRaises(ValueError):
                storage._path("../secret.txt")
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.outer.name)
        relative = srv.LocalStorage("./data/", "http://x")
        self.assertEqual(relative.get("generated/a.wav"), b"RIFF")

    def test_media_route_answers_404_for_traversal(self):
        self.storage.put("generated/a.wav", b"RIFF")
        self.assertEqual(self.client.get("/media/generated/a.wav").content, b"RIFF")
        for key in ("..%2Fsecret.txt", "%2E%2E%2Fsecret.txt", "generated%2F..%2F..%2Fsecret.txt", "%2Fetc%2Fpasswd"):
            r = self.client.get(f"/media/{key}")
            self.assertEqual(r.status_code, 404, key)
            self.assertNotIn(b"secret", r.content)

    def test_failed_replace_leaves_no_temp_file(self):
        os.makedirs(os.path.join(self.root, "voice_clones", "alice", "prompt.pt"))  # a directory in the way
        with self.assertRaises(OSError):
            self.storage.put("voice_clones/alice/prompt.pt", b"data")
        self.assertEqual(self._all_files(), [])

    def test_failed_write_leaves_no_temp_file(self):
        with mock.patch("os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.storage.put("generated/a.wav", b"data")
        self.assertEqual(self._all_files(), [])

    def test_list_keys_keeps_real_keys_named_like_temp_files(self):
        # Keys a client chooses through put() are listed; only put()'s own in-flight temp files are hidden.
        self.storage.put("generated/report.tmp", b"a")
        self.storage.put("generated/notes.tmp-draft", b"b")
        self.storage.put("generated/a.wav", b"c")
        leftover = f"generated/a.wav.tmp-{uuid.uuid4().hex}"
        with open(os.path.join(self.root, leftover), "wb") as f:
            f.write(b"partial")
        self.assertEqual(
            sorted(self.storage.list_keys("generated/")),
            ["generated/a.wav", "generated/notes.tmp-draft", "generated/report.tmp"],
        )

    def test_list_keys_includes_siblings_of_a_directory_the_prefix_names(self):
        for key in ("voices/a/1.wav", "voices/a.json", "voices/b.json"):
            self.storage.put(key, b"x")
        self.assertEqual(sorted(self.storage.list_keys("voices/a")), ["voices/a.json", "voices/a/1.wav"])
        self.assertEqual(self.storage.list_keys("voices/a/"), ["voices/a/1.wav"])

    def test_list_keys_takes_a_prefix_in_any_form_path_resolves(self):
        """_path() normalises the prefix it walks, so the filter must compare against the same form: a
        "./voices/" or "voices//" used to list nothing, and nothing said why."""
        self.storage.put("voices/a/prompt.pt", b"x")
        self.storage.put("voices-old/b/prompt.pt", b"x")
        for prefix in ("voices/", "./voices/", "/voices/", "voices//", "voices/./"):
            self.assertEqual(self.storage.list_keys(prefix), ["voices/a/prompt.pt"], prefix)
        for prefix in ("voices/a/pro", "./voices/a/pro", "voices//a/pro"):  # a partial name is still a prefix
            self.assertEqual(self.storage.list_keys(prefix), ["voices/a/prompt.pt"], prefix)
        for prefix in ("", "/", "./"):
            self.assertEqual(len(self.storage.list_keys(prefix)), 2, prefix)

    def test_a_url_names_the_stored_key_with_reserved_characters_encoded(self):
        """A key with "#", "?", "%" or a space gave a URL that a client resolves to another path (or none), and
        put() returned the key as given although it stores the normalised one."""
        key = "generated/50% off? take #1.wav"
        url = self.storage.put(key, b"RIFF")
        self.assertEqual(url, "http://x/media/generated/50%25%20off%3F%20take%20%231.wav")
        self.assertEqual(self.client.get(url.removeprefix("http://x")).content, b"RIFF")
        self.assertEqual(self.storage.put("generated//./b.wav", b"RIFF"), "http://x/media/generated/b.wav")
        self.assertEqual(self.storage.url_for("generated/a.wav"), "http://x/media/generated/a.wav")

    def test_put_survives_a_delete_pruning_its_directory(self):
        real_makedirs = os.makedirs
        pruned = []

        def makedirs_then_prune(path, *args, **kwargs):
            real_makedirs(path, *args, **kwargs)
            # os.makedirs calls itself for the parents; prune only the leaf, once,
            # as a concurrent delete() removes the still-empty directory.
            if not pruned and path.endswith("alice"):
                pruned.append(path)
                os.rmdir(path)

        with mock.patch("os.makedirs", side_effect=makedirs_then_prune):
            self.storage.put("voice_clones/alice/prompt.pt", b"data")
        self.assertEqual(len(pruned), 1)
        self.assertEqual(self.storage.get("voice_clones/alice/prompt.pt"), b"data")


class S3CredentialsTest(unittest.TestCase):
    def setUp(self):
        # mock.patch.dict only overlays keys, so an S3_* value exported in the developer's or CI shell would
        # leak into any test that doesn't set it. Clear them for every test in this class.
        env = {k: v for k, v in os.environ.items() if not k.startswith("S3_")}
        patcher = mock.patch.dict("os.environ", env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_setup_hides_ambient_s3_variables(self):
        # A developer or CI shell may export S3_* values; the tests below must not inherit them.
        ambient = {"S3_ENDPOINT_URL": "localhost:9000", "S3_BUCKET_NAME": "", "S3_PUBLIC_URL": "ftp://cdn.example"}
        with mock.patch.dict("os.environ", ambient):
            probe = S3CredentialsTest("test_configured_credentials_are_used")
            probe.setUp()
            try:
                for name in ambient:
                    self.assertNotIn(name, os.environ)
            finally:
                probe.doCleanups()

    def test_no_default_credentials(self):
        key, secret = "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"
        for env, missing in (
            ({}, (key, secret)),
            ({key: "key"}, (secret,)),
            ({key: "", secret: "secret"}, (key,)),
            ({key: "key", secret: "  "}, (secret,)),
        ):
            with mock.patch.dict("os.environ", env):
                for name in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"):
                    if name not in env:
                        os.environ.pop(name, None)
                with self.assertRaises(RuntimeError, msg=env) as refused:
                    srv.S3Storage()
                for name in missing:
                    self.assertIn(name, str(refused.exception), env)

    def test_an_unusable_endpoint_is_refused_at_startup(self):
        creds = {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"}
        for endpoint in ("", "   ", "localhost:9000", "ftp://minio:9000", "http://"):
            with mock.patch.dict("os.environ", {**creds, "S3_ENDPOINT_URL": endpoint}):
                with self.assertRaisesRegex(RuntimeError, "S3_ENDPOINT_URL", msg=endpoint):
                    srv.S3Storage()

    def test_an_empty_bucket_is_refused_at_startup(self):
        creds = {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"}
        for bucket in ("", "  "):
            with mock.patch.dict("os.environ", {**creds, "S3_BUCKET_NAME": bucket}):
                with self.assertRaisesRegex(RuntimeError, "S3_BUCKET_NAME", msg=repr(bucket)):
                    srv.S3Storage()

    def test_a_usable_endpoint_and_bucket_start(self):
        env = {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret",
               "S3_ENDPOINT_URL": " https://s3.example:9000 ", "S3_BUCKET_NAME": "miso-voice"}
        with mock.patch.dict("os.environ", env):
            store = srv.S3Storage()
        self.assertEqual((store.endpoint, store.bucket), ("https://s3.example:9000", "miso-voice"))

    def test_the_public_url_defaults_to_the_configured_endpoint_and_bucket(self):
        creds = {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"}
        target = {"S3_ENDPOINT_URL": "https://s3.example:9000/", "S3_BUCKET_NAME": "clones"}
        for public in (None, "", "  "):  # compose passes an empty S3_PUBLIC_URL when the deployment sets none
            with mock.patch.dict("os.environ", {**creds, **target}):
                os.environ.pop("S3_PUBLIC_URL", None)
                if public is not None:
                    os.environ["S3_PUBLIC_URL"] = public
                store = srv.S3Storage()
            self.assertEqual(store.url_for("generated/a.wav"), "https://s3.example:9000/clones/generated/a.wav",
                             msg=repr(public))

    def test_an_explicit_public_url_is_kept(self):
        env = {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret",
               "S3_ENDPOINT_URL": "http://minio:9000", "S3_PUBLIC_URL": " https://cdn.example/voice/ "}
        with mock.patch.dict("os.environ", env):
            store = srv.S3Storage()
        self.assertEqual(store.url_for("generated/a.wav"), "https://cdn.example/voice/generated/a.wav")
        self.assertEqual(store.url_for("generated/a b#c.wav"), "https://cdn.example/voice/generated/a%20b%23c.wav")

    def test_an_unusable_public_url_is_refused_at_startup(self):
        creds = {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"}
        for public in ("cdn.example/voice", "ftp://cdn.example/voice", "http://"):
            with mock.patch.dict("os.environ", {**creds, "S3_PUBLIC_URL": public}):
                with self.assertRaisesRegex(RuntimeError, "S3_PUBLIC_URL", msg=public):
                    srv.S3Storage()

    def _s3_with_head_error(self, code):
        from botocore.exceptions import ClientError

        with mock.patch.dict("os.environ", {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"}):
            store = srv.S3Storage()
        store._client = mock.Mock()
        store._client.head_object.side_effect = ClientError({"Error": {"Code": code}}, "HeadObject")
        return store

    def test_only_a_missing_object_is_not_found(self):
        for code in ("404", "NoSuchKey", "NotFound"):
            store = self._s3_with_head_error(code)
            self.assertFalse(store.exists("voice_clones/alice/prompt.pt"), code)
            self.assertFalse(store.delete("voice_clones/alice/prompt.pt"), code)
            store._client.delete_object.assert_not_called()

    def test_missing_bucket_404_is_raised_not_reported_missing(self):
        from botocore.exceptions import ClientError

        for code in ("404", "NotFound"):
            store = self._s3_with_head_error(code)
            store._client.head_bucket.side_effect = ClientError({"Error": {"Code": "404"}}, "HeadBucket")
            with self.assertRaises(ClientError, msg=code):
                store.exists("voice_clones/alice/prompt.pt")
            with self.assertRaises(ClientError, msg=code):
                store.delete("voice_clones/alice/prompt.pt")
            store._client.delete_object.assert_not_called()

    def test_other_s3_errors_are_raised_not_reported_missing(self):
        from botocore.exceptions import ClientError

        for code in ("AccessDenied", "403", "NoSuchBucket", "SlowDown", "InternalError"):
            store = self._s3_with_head_error(code)
            with self.assertRaises(ClientError, msg=code):
                store.exists("voice_clones/alice/prompt.pt")
            with self.assertRaises(ClientError, msg=code):
                store.delete("voice_clones/alice/prompt.pt")
            store._client.delete_object.assert_not_called()

    def test_configured_credentials_are_used(self):
        with mock.patch.dict("os.environ", {"S3_ACCESS_KEY_ID": "key", "S3_SECRET_ACCESS_KEY": "secret"}):
            store = srv.S3Storage()
        self.assertEqual((store.access_key, store.secret_key), ("key", "secret"))


if __name__ == "__main__":
    unittest.main()
