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

if "torch" not in sys.modules:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

from fastapi.testclient import TestClient  # noqa: E402

import tts_server  # noqa: E402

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

    def test_insecure_opens_when_token_unset(self):
        with mock.patch.dict("os.environ", {"ARGUS_ADMIN_TOKEN": "", "ARGUS_ADMIN_INSECURE": "1"}):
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


def _module_level_fail_open(source: str) -> list[int]:
    """Lines that assign `_admin_open`, or call ``bearer(..., open_when_unset=True)`` outside a function."""
    hits: list[int] = []

    def walk(node: ast.AST, depth: int) -> None:
        named = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_admin_open" for target in node.targets
        )
        annotated = (
            isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_admin_open"
        )
        opened = depth == 0 and isinstance(node, ast.Call) and _is_fail_open_bearer(node)
        if named or annotated or opened:
            hits.append(node.lineno)
        nested = depth + 1 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) else depth
        for child in ast.iter_child_nodes(node):
            walk(child, nested)

    walk(ast.parse(source), 0)
    return hits


def _is_fail_open_bearer(node: ast.Call) -> bool:
    func = node.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    return name == "bearer" and any(
        kw.arg == "open_when_unset" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in node.keywords
    )


def test_no_module_level_fail_open_admin_bearer() -> None:
    # dev defines `_admin_open = bearer(..., open_when_unset=True)` beside the closed dependency.
    hits = _module_level_fail_open(Path(tts_server.__file__).read_text())
    assert hits == [], hits


if __name__ == "__main__":
    unittest.main()
