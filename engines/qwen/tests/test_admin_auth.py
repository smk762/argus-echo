"""/admin/* auth: argus-cortex's bearer, closed while ARGUS_ADMIN_TOKEN is unset unless
ARGUS_ADMIN_INSECURE=1. The same rule as every argus-echo engine. torch is stubbed and the
model manager mocked, so nothing loads."""

import ast
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import torch  # noqa: F401
except ImportError:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import tts_server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ROUTES = ("/admin/evict", "/admin/unload", "/admin/wake")


class AdminAuthTest(unittest.TestCase):
    def setUp(self):
        for name in ("demote_to_cpu", "unload", "ensure_gpu"):
            p = mock.patch.object(tts_server._mgr, name, mock.AsyncMock())
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(tts_server.app)

    def test_closed_when_token_unset(self):
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "", "ARGUS_ADMIN_INSECURE": ""}):
            for route in ROUTES:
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
                for route in ROUTES:
                    self.assertEqual(self.client.post(route).status_code, 503, (route, env))
        with mock.patch.dict("os.environ", {**flag, **loopback}):
            for route in ROUTES:
                self.assertEqual(self.client.post(route).status_code, 200, route)

    def test_token_required_when_set(self):
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "s3cret", "ARGUS_ADMIN_INSECURE": "1"}):
            for route in ROUTES:
                self.assertEqual(self.client.post(route).status_code, 401, route)
                bad = {"Authorization": "Bearer wrong"}
                self.assertEqual(self.client.post(route, headers=bad).status_code, 401, route)
                ok = {"Authorization": "Bearer s3cret"}
                self.assertEqual(self.client.post(route, headers=ok).status_code, 200, route)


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
    hits = _fail_open_admin_lines(Path(tts_server.__file__).read_text())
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


if __name__ == "__main__":
    unittest.main()
