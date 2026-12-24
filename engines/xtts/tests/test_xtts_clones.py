"""xtts_server endpoints that need no model or torch: admin auth, clip upload
bounds, companion_id validation and clone deletion.

S3 is a fake; the model manager is replaced by one that fails if touched.
"""

import ast
from pathlib import Path

import pytest
import xtts_server as xs
from fastapi.testclient import TestClient


class _Untouchable:
    """Stands in for the model manager: any lease means the request got too far."""

    state = xs.ModelState.UNLOADED

    def lease(self):
        raise AssertionError("request reached the model")

    async def unload(self, force=False):
        raise AssertionError("admin route ran")

    async def evict(self):
        raise AssertionError("admin route ran")

    async def ensure_gpu(self):
        raise AssertionError("admin route ran")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(xs, "_mgr", _Untouchable())
    return TestClient(xs.app, raise_server_exceptions=False)


# ── d7d7f18cad: admin routes fail closed ──────────────────────────────────────


@pytest.mark.parametrize("route", ["/admin/unload", "/admin/evict", "/admin/wake"])
@pytest.mark.parametrize("token", [None, "", "  "])
def test_admin_fails_closed_without_token(client, monkeypatch, route, token):
    monkeypatch.delenv("ARGUS_ADMIN_INSECURE", raising=False)
    if token is None:
        monkeypatch.delenv("ARGUS_ADMIN_TOKEN", raising=False)
    else:
        monkeypatch.setenv("ARGUS_ADMIN_TOKEN", token)
    for headers in ({}, {"Authorization": "Bearer "}, {"Authorization": "Bearer anything"}):
        r = client.post(route, headers=headers)
        assert r.status_code == 503, (route, headers, r.status_code)


def _loopback(monkeypatch):
    monkeypatch.setenv("UVICORN_HOST", "127.0.0.1")
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")


def test_a_configured_admin_token_wins_over_the_insecure_opt_in(client, monkeypatch):
    _loopback(monkeypatch)
    monkeypatch.setenv("ARGUS_ADMIN_INSECURE", "1")
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "s3cret")
    assert client.post("/admin/unload").status_code == 401


def test_the_insecure_opt_in_opens_admin_without_a_token_on_loopback_only(client, monkeypatch):
    unloaded = []

    class _Manager(_Untouchable):
        active = 0
        weights = None

        async def unload(self, to_stock=False):
            unloaded.append(to_stock)
            return True

    monkeypatch.setattr(xs, "_mgr", _Manager())
    monkeypatch.setattr(xs, "_resident_gpu", lambda: None)
    monkeypatch.delenv("ARGUS_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("UVICORN_HOST", raising=False)
    monkeypatch.delenv("ARGUS_PUBLISHED_BIND", raising=False)
    monkeypatch.setenv("ARGUS_ADMIN_INSECURE", "1")
    assert client.post("/admin/unload").status_code == 503  # unset, UVICORN_HOST is every interface
    assert unloaded == []
    _loopback(monkeypatch)
    assert client.post("/admin/unload").status_code == 200
    assert unloaded == [True]
    monkeypatch.delenv("ARGUS_ADMIN_INSECURE")  # the flag did it, not the loopback bind
    assert client.post("/admin/unload").status_code == 503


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


def test_no_fail_open_admin_bearer():
    # dev defines `_admin_open = bearer(..., open_when_unset=True)` beside the closed dependency.
    hits = _fail_open_admin_lines(Path(xs.__file__).read_text())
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


# ── e4a61a4271 / a21d2fc6db: bounded clip uploads ─────────────────────────────


def _clips(n, size=10):
    return [("audio", (f"c{i}.wav", b"x" * size, "audio/wav")) for i in range(n)]


@pytest.mark.parametrize("route,form", [("/analyze-clips", {}), ("/clone-voice", {"companion_id": "abc"})])
def test_too_many_clips_is_413(client, monkeypatch, route, form):
    monkeypatch.setattr(xs, "MAX_CLIPS", 2, raising=False)
    r = client.post(route, files=_clips(3), data=form)
    assert r.status_code == 413


@pytest.mark.parametrize("route,form", [("/analyze-clips", {}), ("/clone-voice", {"companion_id": "abc"})])
def test_oversized_clip_is_413(client, monkeypatch, route, form):
    monkeypatch.setattr(xs, "CLIP_MAX_BYTES", 100, raising=False)
    r = client.post(route, files=_clips(1, size=50) + _clips(1, size=101), data=form)
    assert r.status_code == 413


def test_oversized_clip_leaves_no_temp_file(client, monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(xs, "CLIP_MAX_BYTES", 100, raising=False)
    r = client.post("/analyze-clips", files=_clips(1, size=50) + _clips(1, size=101))
    assert r.status_code == 413
    assert list(tmp_path.iterdir()) == []


# ── 1b02db28cf: companion_id is one safe path segment ─────────────────────────


@pytest.mark.parametrize("cid", ["../other", "a/b", "..", "x" * 65, "", "naïve", "a b"])
def test_clone_voice_rejects_unsafe_companion_id(client, monkeypatch, cid):
    uploads = []
    monkeypatch.setattr(xs, "_upload_to_s3", lambda *a, **k: uploads.append(a))
    r = client.post("/clone-voice", files=_clips(1), data={"companion_id": cid})
    assert r.status_code == 422
    assert uploads == []


@pytest.mark.parametrize("cid", ["a.b", "a b", "x" * 65])
def test_delete_and_download_reject_unsafe_companion_id(client, monkeypatch, cid):
    monkeypatch.setattr(xs, "_get_s3_client", lambda: pytest.fail("S3 reached"))
    assert client.delete(f"/clones/{cid}").status_code == 422
    assert client.get(f"/clones/{cid}/download").status_code == 422


def test_slug_id_always_yields_a_valid_companion_id():
    for raw in ("Naïve Voice!", "../../etc", "x" * 200, "日本語", ""):
        assert xs._COMPANION_ID_RE.fullmatch(xs._slug_id(raw)), raw


# ── 54d31d335a: a partial S3 delete is not reported as deleted ────────────────


class _S3:
    def __init__(self, keys, errors=()):
        self.keys = keys
        self.errors = set(errors)
        self.deleted = []

    def download_fileobj(self, Bucket, Key, buf):  # the owner check reads meta.json: these clones record none
        from botocore.exceptions import ClientError

        raise ClientError({"Error": {"Code": "404"}}, "GetObject")

    def get_paginator(self, name):
        s3 = self

        class P:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k} for k in s3.keys if k.startswith(Prefix)]}

        return P()

    def delete_objects(self, Bucket, Delete):
        ok = [o for o in Delete["Objects"] if o["Key"] not in self.errors]
        bad = [o for o in Delete["Objects"] if o["Key"] in self.errors]
        self.deleted += [o["Key"] for o in ok]
        resp = {"Deleted": [{"Key": o["Key"]} for o in ok]}
        if bad:
            resp["Errors"] = [{"Key": o["Key"], "Code": "AccessDenied", "Message": "no"} for o in bad]
        return resp


KEYS = ["voice_clones/abc/prompt.pt", "voice_clones/abc/meta.json"]


def test_deleting_a_clone_that_is_already_gone_still_evicts_its_cached_latents(client, monkeypatch):
    # The objects were removed without this server's delete (a lifecycle rule, another process). The 404 used to be
    # raised before the eviction, so synthesis went on using the cached latents of a clone that was gone.
    monkeypatch.setattr(xs, "_get_s3_client", lambda: _S3([]))
    xs._clone_cache["voice_clones/abc/prompt.pt"] = object()
    try:
        assert client.delete("/clones/abc").status_code == 404
        assert "voice_clones/abc/prompt.pt" not in xs._clone_cache
    finally:
        xs._clone_cache.pop("voice_clones/abc/prompt.pt", None)


def test_partial_delete_is_an_error(client, monkeypatch):
    s3 = _S3(KEYS, errors=["voice_clones/abc/prompt.pt"])
    monkeypatch.setattr(xs, "_get_s3_client", lambda: s3)
    xs._clone_cache["voice_clones/abc/prompt.pt"] = object()
    r = client.delete("/clones/abc")
    assert r.status_code == 500
    assert "prompt.pt" in r.json()["error"]
    assert "voice_clones/abc/prompt.pt" not in xs._clone_cache


def test_delete_counts_what_s3_deleted(monkeypatch):
    s3 = _S3(KEYS)
    monkeypatch.setattr(xs, "_get_s3_client", lambda: s3)
    assert xs._delete_clone("abc") == 2
    assert sorted(s3.deleted) == sorted(KEYS)


def test_full_delete_is_ok(client, monkeypatch):
    monkeypatch.setattr(xs, "_get_s3_client", lambda: _S3(KEYS))
    r = client.delete("/clones/abc")
    assert r.status_code == 200
    assert r.json()["objects"] == 2
