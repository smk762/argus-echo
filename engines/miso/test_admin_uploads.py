"""/admin/* bearer auth (ARGUS_ADMIN_TOKEN) and the upload caps on /clone-voice,
/analyze-clips and /clones/import. The model manager is mocked; no model loads."""

import ast
import asyncio
import importlib.util
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

import miso_server as srv

HAS_TORCH = importlib.util.find_spec("torch") is not None


class AdminAuthTest(unittest.TestCase):
    def setUp(self):
        for name in ("demote_to_cpu", "unload", "ensure_ready"):
            p = mock.patch.object(srv._mgr, name, mock.AsyncMock())
            p.start()
            self.addCleanup(p.stop)
        # No `with`: the lifespan (preload, watchdog) does not run.
        self.client = TestClient(srv.app)

    def test_closed_when_token_unset(self):
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "", "ARGUS_ADMIN_INSECURE": ""}):
            for route in ("/admin/evict", "/admin/unload", "/admin/wake"):
                self.assertEqual(self.client.post(route).status_code, 503, route)

    def test_the_dev_opt_out_opens_only_on_a_loopback_listener_published_on_loopback(self):
        # argus-cortex's admin_bearer: the flag alone opens nothing (the image listens on every interface).
        flag = {"ARGUS_ADMIN_TOKEN": "", "ARGUS_ADMIN_INSECURE": "1", "UVICORN_HOST": "", "ARGUS_PUBLISHED_BIND": ""}
        loopback = {"UVICORN_HOST": "127.0.0.1", "ARGUS_PUBLISHED_BIND": "127.0.0.1"}
        closed = (
            flag,
            {**flag, "UVICORN_HOST": "0.0.0.0", "ARGUS_PUBLISHED_BIND": "127.0.0.1"},
            {**flag, "UVICORN_HOST": "127.0.0.1"},
            {**flag, **loopback, "ARGUS_ADMIN_INSECURE": "true"},
        )
        for env in closed:
            with mock.patch.dict("os.environ", env):
                for route in ("/admin/evict", "/admin/unload", "/admin/wake"):
                    self.assertEqual(self.client.post(route).status_code, 503, (route, env))
        with mock.patch.dict("os.environ", {**flag, **loopback}):
            for route in ("/admin/evict", "/admin/unload", "/admin/wake"):
                self.assertEqual(self.client.post(route).status_code, 200, route)

    def test_token_wins_over_insecure(self):
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "s3cret", "ARGUS_ADMIN_INSECURE": "1"}):
            self.assertEqual(self.client.post("/admin/wake").status_code, 401)

    def test_token_required_when_set(self):
        # Isolate the insecure flag: an ambient ARGUS_ADMIN_INSECURE=1 must not select another dependency.
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "s3cret", "ARGUS_ADMIN_INSECURE": ""}):
            for route in ("/admin/evict", "/admin/unload", "/admin/wake"):
                self.assertEqual(self.client.post(route).status_code, 401, route)
                bad = {"Authorization": "Bearer wrong"}
                self.assertEqual(self.client.post(route, headers=bad).status_code, 401, route)
                ok = {"Authorization": "Bearer s3cret"}
                self.assertEqual(self.client.post(route, headers=ok).status_code, 200, route)
        srv._mgr.unload.assert_awaited_once()
        srv._mgr.demote_to_cpu.assert_awaited_once()
        srv._mgr.ensure_ready.assert_awaited_once()


def _fail_open_admin_lines(source: str) -> list[int]:
    """Lines that assign `_admin_open`, or call ``bearer`` anywhere without it being provably closed."""
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if _binds_admin_open(node) or (isinstance(node, ast.Call) and _is_fail_open_bearer(node))
    )


def _binds_admin_open(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return any(_names_admin_open(target) for target in node.targets)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return _names_admin_open(node.target)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return _names_admin_open(node.target)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return any(_names_admin_open(item.optional_vars) for item in node.items if item.optional_vars is not None)
    if isinstance(node, ast.ExceptHandler):
        return node.name is not None and node.name == "_admin_open"
    if isinstance(node, ast.Import):
        return any(
            alias.asname == "_admin_open" or (alias.asname is None and alias.name == "_admin_open")
            for alias in node.names
        )
    if isinstance(node, ast.ImportFrom):
        return any(
            alias.asname == "_admin_open" or (alias.asname is None and alias.name == "_admin_open")
            for alias in node.names
        )
    return False


def _names_admin_open(target: ast.AST) -> bool:
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_names_admin_open(element) for element in target.elts)
    if isinstance(target, ast.Starred):
        return _names_admin_open(target.value)
    if isinstance(target, ast.Attribute):  # app.state._admin_open = ...
        return target.attr == "_admin_open"
    if isinstance(target, ast.Subscript):  # globals()["_admin_open"] = ...
        return isinstance(target.slice, ast.Constant) and target.slice.value == "_admin_open"
    return isinstance(target, ast.Name) and target.id == "_admin_open"


def _is_fail_open_bearer(node: ast.Call) -> bool:
    """A ``bearer(...)`` call that isn't provably closed: only a literal ``False`` for ``open_when_unset``, or leaving it
    out, is. A variable, a second positional argument or an unpacked ``*args`` / ``**kwargs`` can't be read here."""
    func = node.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    if name != "bearer":
        return False
    if len(node.args) > 1 or any(isinstance(arg, ast.Starred) for arg in node.args):
        return True
    return any(
        kw.arg is None
        or (kw.arg == "open_when_unset" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False))
        for kw in node.keywords
    )


def test_no_fail_open_admin_bearer() -> None:
    # dev defines `_admin_open = bearer(..., open_when_unset=True)` beside the closed dependency.
    hits = _fail_open_admin_lines(Path(srv.__file__).read_text())
    assert hits == [], hits


#: Sources the guard must flag: a fail-open bearer anywhere (a call made per request opens /admin just the same),
#: and every way to bind `_admin_open`.
_FAIL_OPEN = {
    "call in a function body": "async def _require_admin(conn):\n    await bearer('K', open_when_unset=True)(conn)\n",
    "call in a lambda body": "f = lambda conn: bearer('K', open_when_unset=True)(conn)\n",
    "decorator": "@router.post('/admin/x', dependencies=[Depends(bearer('K', open_when_unset=True))])\n"
    "async def x():\n    pass\n",
    "default": "async def x(_=Depends(bearer('K', open_when_unset=True))):\n    pass\n",
    "kw-only default": "async def x(*, _=Depends(bearer('K', open_when_unset=True))):\n    pass\n",
    "return annotation": "def x() -> bearer('K', open_when_unset=True):\n    pass\n",
    "lambda default": "f = lambda _=bearer('K', open_when_unset=True): None\n",
    "tuple": "_admin_open, other = bearer('K'), None\n",
    "list": "[other, _admin_open] = None, bearer('K')\n",
    "starred": "*_admin_open, other = bearer('K'), None\n",
    "augmented": "_admin_open |= True\n",
    "walrus": "if (_admin_open := bearer('K')):\n    pass\n",
    "attribute": "app.state._admin_open = bearer('K')\n",
    "subscript": "globals()['_admin_open'] = bearer('K')\n",
    "flag from a variable": "x = bearer('K', open_when_unset=OPEN)\n",
    "flag from an expression": "x = bearer('K', open_when_unset=os.getenv('OPEN') == '1')\n",
    "truthy flag": "x = bearer('K', open_when_unset=1)\n",
    "positional flag": "x = bearer('K', True)\n",
    "unpacked arguments": "x = bearer(*args)\n",
    "unpacked keywords": "x = bearer('K', **options)\n",
}

#: Sources it must pass: a bearer that refuses while the token is unset, wherever it is made.
_CLOSED = {
    "closed bearer": "_admin_closed = bearer('K', open_when_unset=False)\n",
    "default closed bearer": "_admin_closed = bearer('K')\n",
    "closed call in a function body": "async def _require_admin(conn):\n    await bearer('K')(conn)\n",
}


def test_the_fail_open_guard_sees_every_call_and_binding() -> None:
    for case, source in _FAIL_OPEN.items():
        assert _fail_open_admin_lines(source), case
    for case, source in _CLOSED.items():
        assert _fail_open_admin_lines(source) == [], case


class UploadCapTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in (
            mock.patch.object(srv, "_storage", srv.LocalStorage(self.tmp.name, "http://x")),
            mock.patch.object(srv, "MAX_CLIP_BYTES", 1024),
            mock.patch.object(srv, "MAX_ARCHIVE_BYTES", 1024),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(srv.app)

    def test_oversized_archive_is_413(self):
        r = self.client.post("/clones/import", files={"archive": ("v.zip", b"x" * 2048, "application/zip")})
        self.assertEqual(r.status_code, 413, r.text)

    def test_oversized_clip_to_analyze_is_413(self):
        r = self.client.post("/analyze-clips", files=[("audio", ("a.wav", b"x" * 2048, "audio/wav"))])
        self.assertEqual(r.status_code, 413, r.text)

    @unittest.skipUnless(HAS_TORCH, "clone-voice imports torch")
    def test_oversized_clip_to_clone_is_413(self):
        r = self.client.post(
            "/clone-voice",
            files=[("audio", ("a.wav", b"x" * 2048, "audio/wav"))],
            data={"companion_id": "alice"},
        )
        self.assertEqual(r.status_code, 413, r.text)
        self.assertEqual(srv._storage.list_keys("voice_clones/"), [])

    @unittest.skipUnless(HAS_TORCH, "_import_clone imports torch")
    def test_oversized_meta_in_archive_is_refused(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("prompt.safetensors", b"")
            zf.writestr("meta.json", b" " * (srv._MAX_META_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "meta.json is unexpectedly large"):
            srv._import_clone(buf.getvalue(), "", "")


if __name__ == "__main__":
    unittest.main()


class UploadBodyCapTest(unittest.TestCase):
    """smk762/voluptas#30: an oversized multipart body is refused before Starlette's
    parser spools it to disk."""

    def setUp(self):
        for p in (
            mock.patch.object(srv, "MAX_CLIP_BYTES", 1024),
            mock.patch.object(srv, "MAX_ARCHIVE_BYTES", 1024),
            mock.patch.object(srv, "MAX_CLIPS", 2),
            mock.patch.object(srv, "_FORM_SLACK", 512),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(srv.app)

    def _no_parse(self):
        from starlette.formparsers import MultiPartParser

        return mock.patch.object(MultiPartParser, "parse", side_effect=AssertionError("parser reached"))

    def test_declared_oversized_body_never_reaches_the_parser(self):
        # Each clip is under MAX_CLIP_BYTES; together they are over the body cap.
        files = [("audio", (f"c{i}.wav", b"x" * 1000, "audio/wav")) for i in range(3)]
        for route, data in (
            ("/clone-voice", {"companion_id": "abc"}),
            ("/analyze-clips", {}),
        ):
            with self._no_parse() as parse:
                r = self.client.post(route, files=files, data=data)
            self.assertEqual(r.status_code, 413, route)
            parse.assert_not_called()
        with self._no_parse() as parse:
            r = self.client.post("/clones/import", files={"archive": ("v.zip", b"x" * 2048, "application/zip")})
        self.assertEqual(r.status_code, 413)
        parse.assert_not_called()

    def test_chunked_oversized_body_is_413(self):
        boundary = "b0undary"
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="archive"; filename="v.zip"\r\n'
            "Content-Type: application/zip\r\n\r\n"
        ).encode()

        def body():  # no Content-Length: sent chunked
            yield head
            for _ in range(8):
                yield b"x" * 512
            yield f"\r\n--{boundary}--\r\n".encode()

        from starlette.datastructures import UploadFile

        spooled = 0
        real_write = UploadFile.write

        async def counting_write(self, data):
            nonlocal spooled
            spooled += len(data)
            return await real_write(self, data)

        with (
            mock.patch.object(UploadFile, "write", counting_write),
            mock.patch.object(srv, "read_upload", side_effect=AssertionError("handler ran")) as handler,
        ):
            r = self.client.post(
                "/clones/import",
                content=body(),
                headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            )
        self.assertEqual(r.status_code, 413, r.text)
        handler.assert_not_called()
        # The body is 4 KiB; the parser stopped being fed at the 1.5 KiB cap.
        self.assertLessEqual(spooled, srv.MAX_ARCHIVE_BYTES + srv._FORM_SLACK)

    def test_malformed_content_length_is_400(self):
        r = self.client.post(
            "/clones/import",
            content=b"x",
            headers={"content-type": "multipart/form-data; boundary=b", "content-length": "1e9"},
        )
        self.assertEqual(r.status_code, 400)

    def test_too_many_clips_is_422(self):
        files = [("audio", (f"c{i}.wav", b"x" * 10, "audio/wav")) for i in range(3)]
        r = self.client.post("/analyze-clips", files=files)
        self.assertEqual(r.status_code, 422, r.text)

    def test_parts_past_max_clips_are_never_spooled(self):
        from starlette.datastructures import UploadFile

        spooled = set()
        real_write = UploadFile.write

        async def counting_write(self, data):
            spooled.add(id(self))
            return await real_write(self, data)

        files = [("audio", (f"c{i}.wav", b"x" * 10, "audio/wav")) for i in range(5)]
        with mock.patch.object(UploadFile, "write", counting_write):
            r = self.client.post("/analyze-clips", files=files)
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn("At most 2 clips", r.json()["error"])
        self.assertLessEqual(len(spooled), srv.MAX_CLIPS)

    def test_other_routes_are_untouched(self):
        self.assertEqual(self.client.get("/clones").status_code, 200)


class AnalyzeClipSpoolTest(unittest.TestCase):
    """/analyze-clips spools each clip to a NamedTemporaryFile; one whose write fails
    (ENOSPC on a full temp volume, say) must be unlinked too, not left orphaned."""

    def setUp(self):
        self.spool = tempfile.TemporaryDirectory()
        self.addCleanup(self.spool.cleanup)
        # A spool of its own, so the listing below only sees /analyze-clips' files.
        p = mock.patch.object(tempfile, "tempdir", self.spool.name)
        p.start()
        self.addCleanup(p.stop)
        self.client = TestClient(srv.app)

    def test_a_failed_write_leaves_no_orphaned_temp_file(self):
        real = tempfile.NamedTemporaryFile
        created: list[str] = []

        def failing_named_temporary_file(*args, **kwargs):
            f = real(*args, **kwargs)
            created.append(f.name)

            def nospc(data):  # ENOSPC on a full temp volume
                raise OSError(28, "No space left on device")

            f.write = nospc
            return f

        files = [("audio", ("a.wav", b"x" * 16, "audio/wav"))]
        with mock.patch.object(tempfile, "NamedTemporaryFile", failing_named_temporary_file):
            with self.assertRaises(OSError):
                self.client.post("/analyze-clips", files=files)
        self.assertEqual(len(created), 1, "the clip was never spooled")
        leftovers = [p.name for p in Path(self.spool.name).iterdir()]
        self.assertEqual(leftovers, [], f"orphaned temp files: {leftovers}")


@pytest.mark.parametrize(
    "lengths", [[b"1000", b"1"], [b"1e9"]], ids=["duplicate", "not a number"]
)
def test_an_ambiguous_content_length_closes_the_connection(lengths):
    # The body stays unread, so on a kept-alive connection its bytes could be taken for the next request.
    sent = []

    async def app(scope, receive, send):
        raise AssertionError("the request must not reach the app")

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/clone-voice",
        "headers": [(b"content-length", value) for value in lengths],
    }
    asyncio.run(srv.BodyCap(app, path_caps=srv._UPLOAD_BODY_CAPS, methods=("POST",), error_key="error", what="upload")(scope, None, send))
    assert sent[0]["status"] == 400
    assert (b"connection", b"close") in sent[0]["headers"]
