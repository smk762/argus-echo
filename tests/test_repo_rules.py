"""Rules from INVARIANTS.md that a file scan can enforce."""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ROOT / "engines"


def _engine_sources() -> list[Path]:
    skip = {".venv", "__pycache__", "node_modules"}
    return [p for p in ENGINES.rglob("*.py") if not skip.intersection(p.relative_to(ENGINES).parts)]


def _imports_argus_echo(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "argus_echo" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "argus_echo":
            return True
    return False


def test_the_scan_sees_every_engine() -> None:
    engines = {p.relative_to(ENGINES).parts[0] for p in _engine_sources()}
    assert {"miso", "xtts", "qwen", "whisper", "grok", "wyoming"} <= engines


def test_no_engine_imports_argus_echo() -> None:
    # An engine runs in its own environment, which does not have (and must not need) the argus-echo package.
    offenders = [str(p.relative_to(ROOT)) for p in _engine_sources() if _imports_argus_echo(p.read_text())]
    assert offenders == []


def test_the_import_check_catches_both_forms() -> None:
    assert _imports_argus_echo("import argus_echo.contract")
    assert _imports_argus_echo("from argus_echo.contract import tts")
    assert not _imports_argus_echo("from .argus_echo import x\nimport argus_echoes")


def _assigned_languages(source: str) -> set[str]:
    """The language codes in a module-level ``LANGUAGES = ...`` assignment, without importing the engine."""
    tree = ast.parse(source)
    for node in tree.body:
        value = None
        assign_languages = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LANGUAGES" for t in node.targets
        )
        annotated_languages = (
            isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "LANGUAGES"
        )
        if assign_languages or annotated_languages:
            value = node.value
        if value is None:
            continue
        codes: set[str] = set()
        for child in ast.walk(value):
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                codes.update(child.value.split())
        return codes
    raise AssertionError("no module-level LANGUAGES assignment")


def test_the_wyoming_asr_bridge_languages_match_the_whisper_engine() -> None:
    # Engines must not import each other's code, so the lists are copied; this scan keeps them in step.
    whisper = _assigned_languages((ENGINES / "whisper" / "stt_server.py").read_text())
    bridge = _assigned_languages((ENGINES / "wyoming" / "asr_bridge.py").read_text())
    assert whisper, "whisper's LANGUAGES is empty"
    assert bridge == whisper, sorted(bridge.symmetric_difference(whisper))


def test_the_language_list_scan_reads_both_assignment_shapes() -> None:
    whisper = 'LANGUAGES = frozenset("en fr zh".split())\n'
    bridge = 'LANGUAGES = ("en fr zh").split()\n'
    assert _assigned_languages(whisper) == {"en", "fr", "zh"}
    assert _assigned_languages(bridge) == {"en", "fr", "zh"}
    drifted = 'LANGUAGES = ("en fr").split()\n'
    assert _assigned_languages(drifted) != _assigned_languages(whisper)


def _is_stt_url_name(name: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return "url" in compact and ("stt" in compact or "whisper" in compact)


def _is_environ(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "environ":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _request_stt_url_reads(source: str) -> list[str]:
    """Request JSON, form or query fields that would let a caller name the STT engine."""
    found: list[str] = []
    tree = ast.parse(source)

    def _alias(call: ast.Call) -> str | None:
        for kw in call.keywords:
            if kw.arg == "alias" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value.value
        return None

    def _from_call(call: ast.Call) -> str | None:
        func = call.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if name in {"Form", "Query", "Field", "Body", "Header"}:
            return _alias(call)
        return None

    class_fields: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                class_fields.add(id(child))

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if _is_stt_url_name(arg.arg):
                    found.append(arg.arg)
            defaults = [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]
            for default in defaults:
                if isinstance(default, ast.Call):
                    alias = _from_call(default)
                    if alias and _is_stt_url_name(alias):
                        found.append(alias)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and _is_stt_url_name(node.target.id):
            value_is_request = isinstance(node.value, ast.Call) and (
                (isinstance(node.value.func, ast.Name) and node.value.func.id in {"Form", "Query", "Field", "Body"})
                or (
                    isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr in {"Form", "Query", "Field", "Body"}
                )
            )
            if id(node) in class_fields or value_is_request:
                found.append(node.target.id)
        elif (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "getlist"}
        ):
            if (
                not _is_environ(node.func.value)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and _is_stt_url_name(node.args[0].value)
            ):
                found.append(node.args[0].value)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
            and not _is_environ(node.value)
            and _is_stt_url_name(node.slice.value)
        ):
            found.append(node.slice.value)
    return found


def _engine_server_sources() -> list[Path]:
    return [
        p for p in _engine_sources() if "tests" not in p.relative_to(ENGINES).parts and not p.name.startswith("test_")
    ]


def test_no_engine_takes_the_stt_url_from_a_request_field() -> None:
    # Miso's MISO_STT_URL is env only: a caller must not redirect clone clips (or any other STT hop) by naming a URL.
    offenders = {
        str(p.relative_to(ROOT)): _request_stt_url_reads(p.read_text())
        for p in _engine_server_sources()
        if _request_stt_url_reads(p.read_text())
    }
    assert offenders == {}


def test_the_stt_url_scan_bites() -> None:
    bad_form = "async def handle(stt_url: str = Form()): pass"
    assert _request_stt_url_reads(bad_form) == ["stt_url"]
    bad_dict = "url = request.GET['whisper_url']"
    assert _request_stt_url_reads(bad_dict) == ["whisper_url"]
    good_env = "url = os.environ['MISO_STT_URL']"
    assert _request_stt_url_reads(good_env) == []


def _engine_requirements() -> list[Path]:
    skip = {".venv", "__pycache__", "node_modules"}
    return [p for p in ENGINES.rglob("requirements*.txt") if not skip.intersection(p.relative_to(ENGINES).parts)]


def test_all_engine_requirements_files_have_corresponding_lock_or_constraints() -> None:
    # Every requirements file in an engine must have a constraints.txt or uv.lock in its directory.
    for req in _engine_requirements():
        parent = req.parent
        has_lock = (parent / "uv.lock").exists() or (parent / "constraints.txt").exists() or (parent / "server-constraints.txt").exists()
        assert has_lock, f"{req.relative_to(ROOT)} lacks constraints.txt or uv.lock"


ENGINE_IMAGES = ["grok", "miso", "qwen", "whisper", "wyoming", "xtts"]


def test_all_engine_dockerfiles_exist() -> None:
    for engine in ENGINE_IMAGES:
        dockerfile = ENGINES / engine / "Dockerfile"
        assert dockerfile.exists(), f"missing Dockerfile for {engine}"


def test_dockerfiles_do_not_use_latest_tag() -> None:
    for engine in ENGINE_IMAGES:
        dockerfile = (ENGINES / engine / "Dockerfile").read_text()
        for line in dockerfile.splitlines():
            if line.strip().startswith("FROM "):
                assert ":latest" not in line and not line.strip().endswith(":latest"), f"{engine} Dockerfile uses :latest tag: {line}"


def test_dockerfiles_run_as_non_root() -> None:
    for engine in ENGINE_IMAGES:
        dockerfile = (ENGINES / engine / "Dockerfile").read_text()
        assert "USER " in dockerfile, f"{engine} Dockerfile does not switch user"


def test_all_engines_have_readme() -> None:
    for engine in ENGINE_IMAGES:
        readme = ENGINES / engine / "README.md"
        assert readme.exists(), f"missing README.md for {engine}"


def test_invariants_doc_exists() -> None:
    assert (ROOT / "INVARIANTS.md").exists()


def _python_path_mismatches(dockerfile: str) -> list[str]:
    base_versions = re.findall(r"^FROM\s+python:(\d+\.\d+)", dockerfile, flags=re.MULTILINE)
    if not base_versions:
        return []
    base_v = base_versions[0]
    mismatches = []
    for line in dockerfile.splitlines():
        if "LD_LIBRARY_PATH" in line or "PYTHONPATH" in line or "site-packages" in line:
            versions = re.findall(r"python(\d+\.\d+)", line)
            for v in versions:
                if v != base_v and v not in mismatches:
                    mismatches.append(v)
    return mismatches


def test_a_site_packages_path_names_the_images_own_python() -> None:
    # Whisper's LD_LIBRARY_PATH points CTranslate2 at cuBLAS and cuDNN inside site-packages. A base image bump that
    # leaves the path behind still builds, and then fails on the first GPU load.
    for engine in ENGINE_IMAGES:
        dockerfile = (ENGINES / engine / "Dockerfile").read_text()
        assert _python_path_mismatches(dockerfile) == [], f"{engine}: a path names another Python than the base image"
    assert "/site-packages/nvidia/cublas/lib" in (ENGINES / "whisper" / "Dockerfile").read_text()


def test_the_python_path_scan_bites() -> None:
    stale = "FROM python:3.13-slim\nENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib\n"
    assert _python_path_mismatches(stale) == ["3.12"]
    assert _python_path_mismatches(stale.replace("python3.12", "python3.13")) == []


def test_miso_names_one_python_everywhere() -> None:
    # Miso's environment is locked for one minor version: the image, uv's pin file and the sync must all name it.
    miso = ENGINES / "miso"
    pinned = (miso / ".python-version").read_text().strip()
    dockerfile = (miso / "Dockerfile").read_text()
    assert re.findall(r"^FROM\s+python:(\d+\.\d+)", dockerfile, flags=re.MULTILINE) == [pinned]
    assert re.findall(r"uv sync --python (\d+\.\d+)", dockerfile) == [pinned]


def test_release_workflow_skips_existing_pypi_uploads_on_rerun() -> None:
    # github-release explicitly supports re-runs, so publish-pypi and publish-testpypi must skip
    # already-uploaded files when github.run_attempt > 1 rather than blocking github-release.
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    publishes = re.findall(
        r"(?m)^      - uses:\s*pypa/gh-action-pypi-publish@\S+.*?(?=\n  \S|\n      - |\Z)",
        workflow,
        re.S,
    )
    assert len(publishes) == 2
    for step in publishes:
        assert "skip-existing: ${{ github.run_attempt > 1 }}" in step, step
