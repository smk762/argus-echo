"""Rules from INVARIANTS.md that a file scan can enforce."""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import textwrap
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


def _language_codes(value: ast.AST) -> set[str]:
    """Codes named by a ``LANGUAGES`` value.

    A dict contributes its keys only: values are display names and are not split into tokens.
    A string is split only when it is the whitespace-delimited code list (the assignment itself,
    or the receiver of ``.split()``). An element of a list, tuple or set is one code; a display
    name there is not a code and is dropped.
    """
    if isinstance(value, ast.Dict):
        codes: set[str] = set()
        for key in value.keys:
            if key is None:
                continue
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                codes.add(key.value)
            else:
                codes |= _language_codes(key)
        return codes
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return set(value.value.split())
    if isinstance(value, ast.Call):
        func = value.func
        if isinstance(func, ast.Attribute) and func.attr == "split":
            return _language_codes(func.value)
        codes = set()
        for arg in value.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                codes.add(arg.value)
            else:
                codes |= _language_codes(arg)
        # ``dict(en="English", fr="French")`` names its codes in the keywords, not in args.
        is_dict_call = (isinstance(func, ast.Name) and func.id == "dict") or (
            isinstance(func, ast.Attribute) and func.attr == "dict"
        )
        if is_dict_call:
            for kw in value.keywords:
                if kw.arg is None:
                    codes |= _language_codes(kw.value)
                else:
                    codes.add(kw.arg)
        return codes
    if isinstance(value, ast.List | ast.Tuple | ast.Set):
        codes = set()
        for elt in value.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                if not any(c.isspace() for c in elt.value):
                    codes.add(elt.value)
            else:
                codes |= _language_codes(elt)
        return codes
    return set()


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
        return _language_codes(value)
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


def test_the_language_list_scan_takes_dict_keys_and_splits_only_a_code_string() -> None:
    # A name is not a code. Dict values are ignored (and not split); only a single whitespace-delimited string is.
    named = 'LANGUAGES = {"en": "English", "zh": "Mandarin Chinese"}\n'
    assert _assigned_languages(named) == {"en", "zh"}
    flat = 'LANGUAGES = "en fr zh"\n'
    assert _assigned_languages(flat) == {"en", "fr", "zh"}
    listed = 'LANGUAGES = ["en", "Mandarin Chinese"]\n'
    assert _assigned_languages(listed) == {"en"}


def test_the_language_list_scan_reads_keyword_form_dict_calls() -> None:
    # ``dict(en="English")`` carries its codes as keyword names; reading only args would yield an empty set and
    # every comparison against it would pass vacuously.
    keyword_form = 'LANGUAGES = dict(en="English", zh="Mandarin Chinese")\n'
    assert _assigned_languages(keyword_form) == {"en", "zh"}
    mixed = 'LANGUAGES = dict({"en": "English"}, fr="French")\n'
    assert _assigned_languages(mixed) == {"en", "fr"}
    expanded = 'LANGUAGES = dict(**{"en": "English", "fr": "French"})\n'
    assert _assigned_languages(expanded) == {"en", "fr"}
    # The keyword names are codes, so a differing keyword-form list is caught, not silently accepted.
    assert _assigned_languages('LANGUAGES = dict(en="English")\n') != _assigned_languages(keyword_form)


def _is_stt_url_name(name: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return "url" in compact and ("stt" in compact or "whisper" in compact)


def _is_environ(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "environ":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _request_stt_url_reads(source: str) -> list[str]:
    """Request JSON, form or query fields that would let a caller name the STT engine.

    A function argument counts only on a route handler (``@app.post`` and the other ``_ROUTE_METHODS``) or when that
    parameter's default or annotation is itself a request marker. ``def _build_client(stt_url: str)`` is not one.
    """
    found: list[str] = []
    tree = ast.parse(source)
    request_inputs = {"Form", "Query", "Field", "Body", "Header"}

    def _alias(call: ast.Call) -> str | None:
        for kw in call.keywords:
            if kw.arg == "alias" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value.value
        return None

    def _from_call(call: ast.Call) -> str | None:
        func = call.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if name in request_inputs:
            return _alias(call)
        return None

    def _is_route_decorator(deco: ast.AST) -> bool:
        func = deco.func if isinstance(deco, ast.Call) else deco
        return isinstance(func, ast.Attribute) and func.attr in _ROUTE_METHODS

    def _marks_request_input(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Name):
            return node.id in request_inputs
        if isinstance(node, ast.Attribute):
            return node.attr in request_inputs
        if isinstance(node, ast.Call):
            return _marks_request_input(node.func)
        if isinstance(node, ast.Subscript):
            return _marks_request_input(node.value) or _marks_request_input(node.slice)
        if isinstance(node, ast.Tuple):
            return any(_marks_request_input(elt) for elt in node.elts)
        return False

    def _named_args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[ast.arg, ast.AST | None]]:
        positional = [*fn.args.posonlyargs, *fn.args.args]
        missing = [None] * (len(positional) - len(fn.args.defaults))
        paired = list(zip(positional, [*missing, *fn.args.defaults], strict=True))
        paired.extend(zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True))
        return paired

    class_fields: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                class_fields.add(id(child))

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            route = any(_is_route_decorator(deco) for deco in node.decorator_list)
            for arg, default in _named_args(node):
                if _is_stt_url_name(arg.arg) and (
                    route or _marks_request_input(arg.annotation) or _marks_request_input(default)
                ):
                    found.append(arg.arg)
                if arg.annotation is not None:
                    for sub in ast.walk(arg.annotation):
                        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Tuple):
                            for elt in sub.slice.elts:
                                if isinstance(elt, ast.Call):
                                    alias = _from_call(elt)
                                    if alias and _is_stt_url_name(alias):
                                        found.append(alias)
            defaults = [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]
            for default in defaults:
                if isinstance(default, ast.Call):
                    alias = _from_call(default)
                    if alias and _is_stt_url_name(alias):
                        found.append(alias)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            alias = _from_call(node.value) if isinstance(node.value, ast.Call) else None
            value_is_request = alias is not None or (
                isinstance(node.value, ast.Call) and _marks_request_input(node.value.func)
            )
            target_is_request = _is_stt_url_name(node.target.id) and (id(node) in class_fields or value_is_request)
            if target_is_request and not (alias and _is_stt_url_name(alias)):
                found.append(node.target.id)
            if alias and _is_stt_url_name(alias):
                found.append(alias)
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
    # Miso's ARGUS_ECHO_MISO_STT_URL is env only: a caller must not redirect clone clips (or any other STT hop) by naming a URL.
    offenders = []
    for path in _engine_server_sources():
        hits = _request_stt_url_reads(path.read_text())
        if hits:
            offenders.append(f"{path.relative_to(ROOT)}: {hits}")
    assert offenders == []


def test_the_stt_url_scan_catches_json_form_and_query_fields() -> None:
    assert _request_stt_url_reads("stt_url: str = Form(...)") == ["stt_url"]
    assert _request_stt_url_reads("def transcribe(whisper_url: str = Query(None)): ...") == ["whisper_url"]
    assert _request_stt_url_reads('url = body.get("stt_url")') == ["stt_url"]
    assert _request_stt_url_reads('url = form["MISO_STT_URL"]') == ["MISO_STT_URL"]
    assert _request_stt_url_reads("class Body(BaseModel):\n    whisper_url: str | None = None\n") == ["whisper_url"]
    assert _request_stt_url_reads('url = os.getenv("MISO_STT_URL")') == []
    assert _request_stt_url_reads('url = os.environ.get("MISO_STT_URL")') == []
    assert _request_stt_url_reads('url = os.environ["MISO_STT_URL"]') == []
    assert _request_stt_url_reads("audio_url: str | None = None") == []


def test_the_stt_url_scan_catches_annotated_aliases() -> None:
    assert _request_stt_url_reads('def f(x: Annotated[str, Form(alias="stt_url")]): ...') == ["stt_url"]
    assert _request_stt_url_reads('async def f(x: Annotated[str | None, Query(alias="whisper_url")] = None): ...') == [
        "whisper_url"
    ]
    assert _request_stt_url_reads('def f(x: Annotated[str, Body(alias="stt_url")]): ...') == ["stt_url"]
    assert _request_stt_url_reads('def f(x: Annotated[str, Header(alias="x_stt_url")]): ...') == ["x_stt_url"]
    assert _request_stt_url_reads('def f(x: typing.Annotated[str, fastapi.Form(alias="stt_url")]): ...') == ["stt_url"]
    assert _request_stt_url_reads('def f(x: Annotated[str, Form(alias="language")]): ...') == []
    assert _request_stt_url_reads("def f(x: Annotated[str, Form()]): ...") == []


def test_the_stt_url_scan_catches_annotated_assignment_aliases() -> None:
    for helper in ("Field", "Query", "Form", "Body", "Header"):
        source = f'endpoint: str = {helper}(alias="stt_url")'
        assert _request_stt_url_reads(source) == ["stt_url"]


def test_the_stt_url_scan_ignores_helper_arguments() -> None:
    # A parameter named like an STT URL is a request field only on a route, or when Form/Query/Field/Body/Header
    # marks that parameter. Renaming ``_build_client(stt_url)`` must not be required to satisfy the rule.
    assert _request_stt_url_reads("def _build_client(stt_url: str):\n    return stt_url\n") == []
    assert _request_stt_url_reads("async def fetch(*, whisper_url: str = ''):\n    ...\n") == []
    assert _request_stt_url_reads("def fetch(stt_url: str, /):\n    ...\n") == []
    assert _request_stt_url_reads("@cache\ndef _build_client(stt_url: str):\n    return stt_url\n") == []
    handler = "@app.exception_handler(ApiError)\nasync def h(request, stt_url: str):\n    pass\n"
    assert _request_stt_url_reads(handler) == []
    route = '@app.post("/transcribe")\nasync def transcribe(stt_url: str):\n    ...\n'
    assert _request_stt_url_reads(route) == ["stt_url"]
    router = '@router.get("/x")\nasync def transcribe(whisper_url: str):\n    ...\n'
    assert _request_stt_url_reads(router) == ["whisper_url"]
    assert _request_stt_url_reads("def transcribe(*, stt_url: str = Query(None)):\n    ...\n") == ["stt_url"]
    assert _request_stt_url_reads("def transcribe(whisper_url: Annotated[str, Query()]):\n    ...\n") == ["whisper_url"]
    assert _request_stt_url_reads("def transcribe(stt_url: Annotated[str, fastapi.Form()]):\n    ...\n") == ["stt_url"]
    both = (
        "def _build_client(stt_url: str):\n"
        "    return stt_url\n"
        '@app.post("/transcribe", dependencies=[Depends(_clone_consumer)])\n'
        "async def transcribe(whisper_url: str):\n"
        "    return _build_client(whisper_url)\n"
    )
    assert _request_stt_url_reads(both) == ["whisper_url"]


_BUCKET = re.compile(r"^\s*S3_BUCKET_NAME:\s*\$\{(?P<var>[A-Z0-9_]+):-(?P<default>[^}]+)\}\s*$")


def test_no_two_engines_share_an_s3_bucket() -> None:
    # Clone keys collide and clone formats differ between engines, so each engine gets its own bucket.
    found = [m.groupdict() for line in (ROOT / "compose.yaml").read_text().splitlines() if (m := _BUCKET.match(line))]
    assert len(found) >= 3, "every engine that stores clones sets S3_BUCKET_NAME: ${<ENGINE>_S3_BUCKET:-<default>}"
    defaults = [f["default"] for f in found]
    variables = [f["var"] for f in found]
    assert len(set(defaults)) == len(defaults), defaults
    assert len(set(variables)) == len(variables), variables


# Engine images whose every pip install must be constrained by an exact-version file (#32), and that file.
PINNED_IMAGES = {
    "xtts": ("pip install", "-c /tmp/constraints.txt", "constraints.txt"),
    "qwen": ("pip install", "-c /tmp/constraints.txt", "constraints.txt"),
    "miso": ("uv pip install", "-c server-constraints.txt", "server-constraints.txt"),
}


def _install_commands(dockerfile: str, command: str) -> list[str]:
    """Each RUN instruction's text (continuation lines joined) that runs *command*."""
    joined = re.sub(r"\s*\\\r?\n\s*", " ", dockerfile.replace("\r\n", "\n"))
    return [line for line in joined.splitlines() if line.lstrip().startswith("RUN") and command in line]


def _install_has_constraint_flag(install: str, flag: str) -> bool:
    """Whether *install* passes *flag* as its own tokens, e.g. ``-c /tmp/constraints.txt``.

    A substring check would accept the flag in a comment, or as a prefix of another path.
    """
    want = shlex.split(flag)
    if not want:
        return False
    try:
        tokens = shlex.split(install.split("#", 1)[0])
    except ValueError:
        return False
    return any(tokens[i : i + len(want)] == want for i in range(len(tokens) - len(want) + 1))


def _pin_lines(text: str) -> list[str]:
    """A constraints file's requirement lines: full-line comments, trailing `# notes`, `\\` continuations and
    `--hash` lines dropped (the pin on the line before a hash is still checked)."""
    pins = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"\s+#.*$", "", line).rstrip("\\").strip()
        if line and not line.startswith("--hash"):
            pins.append(line)
    return pins


def test_every_image_install_is_pinned_to_exact_versions() -> None:
    # A revision must imply its library stack: an unconstrained install resolves whatever is newest at build time.
    for engine, (command, flag, constraints) in PINNED_IMAGES.items():
        dockerfile = (ENGINES / engine / "Dockerfile").read_text()
        installs = _install_commands(dockerfile, command)
        assert installs, f"{engine}: no `{command}` found"
        unpinned = [i for i in installs if not _install_has_constraint_flag(i, flag)]
        assert unpinned == [], f"{engine}: install without {flag}: {unpinned}"
        pins = _pin_lines((ENGINES / engine / constraints).read_text())
        loose = [p for p in pins if not re.fullmatch(r"[A-Za-z0-9._-]+==[A-Za-z0-9.+!-]+", p)]
        assert pins and loose == [], f"{engine}: {constraints} has entries that aren't exact pins: {loose}"


def test_pin_check_requires_the_constraint_flag_as_its_own_token(tmp_path, monkeypatch) -> None:
    # A substring check treats a comment that names `-c /tmp/constraints.txt` as a pinned install.
    engine = tmp_path / "fake"
    engine.mkdir()
    (engine / "Dockerfile").write_text("RUN pip install --no-cache-dir fastapi  # -c /tmp/constraints.txt\n")
    (engine / "constraints.txt").write_text("fastapi==0.110.0\n")
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "ENGINES", tmp_path)
    monkeypatch.setattr(
        module, "PINNED_IMAGES", {"fake": ("pip install", "-c /tmp/constraints.txt", "constraints.txt")}
    )
    with pytest.raises(AssertionError, match="install without"):
        test_every_image_install_is_pinned_to_exact_versions()


def test_pin_check_accepts_indented_inline_and_hash_lines(tmp_path, monkeypatch) -> None:
    # pip accepts indented comments, trailing `# notes` and hashed continuation lines; the pin check must too.
    engine = tmp_path / "fake"
    engine.mkdir()
    (engine / "Dockerfile").write_text("RUN pip install -c /tmp/constraints.txt fastapi\n")
    (engine / "constraints.txt").write_text(
        "# header comment\n"
        "    # indented comment\n"
        "fastapi==0.110.0  # inline note\n"
        "pydantic==2.7.1 \\\n"
        "    --hash=sha256:0123456789abcdef\n",
    )
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "ENGINES", tmp_path)
    pinned = {"fake": ("pip install", "-c /tmp/constraints.txt", "constraints.txt")}
    monkeypatch.setattr(module, "PINNED_IMAGES", pinned)
    test_every_image_install_is_pinned_to_exact_versions()


#: Leading distribution name on a constraints line. Version specifiers, extras and environment
#: markers are not part of the name, so splitting on ``==`` is not enough to recognise it.
_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
#: ``-e`` / ``--editable`` installs the requirement that follows. Other leading ``-`` lines are pip options.
_EDITABLE_REQ = re.compile(r"^(?:-e|--editable)(?:[=\s]+)(?P<req>.+)$", re.IGNORECASE)
#: ``#egg=name`` (or ``&egg=name``) on a VCS/URL requirement. Not a comment.
_EGG_NAME = re.compile(r"[#&]egg=(?P<name>[A-Za-z0-9_.-]+)", re.IGNORECASE)
#: A trailing ``# comment``. ``#`` after whitespace (or at the start) is a comment; a URL fragment is not.
_TRAILING_COMMENT = re.compile(r"(^|\s+)#.*$")
#: PEP 508 direct reference on an editable line: the distribution is the name before ``@``.
_NAME_BEFORE_AT = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*@")
_BANNED_IMAGE_PACKAGES = frozenset({"orjson", "gradio"})
#: An editable install whose distribution name is not in the line. Not a real package name, so it cannot
#: collide with one, and the ban check treats it as a hit rather than dropping the line.
_UNRESOLVABLE_EDITABLE = "<unresolvable>"


def _editable_distribution(line: str) -> str | None:
    """Distribution an ``-e`` / ``--editable`` line installs, from ``#egg=`` or the name before ``@``.

    Returns ``_UNRESOLVABLE_EDITABLE`` when the line is an editable install but the name is not in the text
    (``-e .``, ``-e ./path``, ``--editable ./path``, a URL with no ``#egg=``). Those still install a
    distribution; returning nothing let the option-skip path drop them, so a local checkout of a banned
    package passed unnoticed. Returns ``None`` only when *line* is not an editable install.
    """
    match = _EDITABLE_REQ.match(line)
    if not match:
        return None
    # Strip a trailing ``# comment`` before ``#egg=`` or ``name @ url``. A comment can itself
    # contain ``#egg=<name>`` (``-e . # see #egg=other``); that is not the installed distribution.
    # A URL fragment has no whitespace before ``#``, so a real ``#egg=`` survives the strip.
    req = _TRAILING_COMMENT.sub("", match.group("req")).strip().strip("\"'")
    if egg := _EGG_NAME.search(req):
        return egg.group("name")
    if name_at := _NAME_BEFORE_AT.match(req):
        return name_at.group("name")
    return _UNRESOLVABLE_EDITABLE


def _constraint_names(text: str) -> set[str]:
    """Lowercased distribution names in *text*. Comments and pip option lines are ignored.

    ``orjson>=3.10``, ``gradio~=5.0``, ``orjson[extra]`` and ``gradio ; python_version >= "3.10"``
    are ``orjson`` or ``gradio``. A split on ``==`` keeps the specifier in the name, so the ban misses them.
    ``-e`` / ``--editable`` still installs a distribution: the name is the ``#egg=`` fragment, or the name
    before ``@``. A local path or URL with neither is ``<unresolvable>`` so the ban cannot drop it.
    Options that install nothing (``-r``, ``-c``, ``--index-url``, ``--hash``, ...) are skipped.
    """
    names: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if editable := _editable_distribution(line):
            names.add(editable.lower())
            continue
        # An inline ``# comment`` is not part of the name. Editable lines are handled first so ``#egg=`` survives.
        line = line.split("#", 1)[0].strip()
        # ``-r``, ``-c``, ``--index-url``, ``--hash`` and other options name no distribution. ``-e`` was handled above.
        if not line or line.startswith("-"):
            continue
        if match := _REQUIREMENT_NAME.match(line):
            names.add(match.group(1).lower())
    return names


def _banned_constraint_hits(paths: list[Path]) -> dict[Path, set[str]]:
    """Banned names in each constraints file. An empty glob used to pass the guard without reading anything.

    An editable install whose name is not in the text is a hit too: intersecting with the banned set alone
    would drop ``<unresolvable>`` and a local checkout of gradio or orjson would pass unnoticed.
    """
    assert paths, "no *constraints.txt under engines/; the orjson/gradio guard would pass vacuously"
    hits: dict[Path, set[str]] = {}
    for path in paths:
        names = _constraint_names(path.read_text())
        hits[path] = (names & _BANNED_IMAGE_PACKAGES) | (names & {_UNRESOLVABLE_EDITABLE})
    return hits


def test_no_image_pins_orjson_or_gradio() -> None:
    # Every orjson release is vulnerable with no fix (CVE-2026-111182 and others); gradio pulls it in.
    hits = _banned_constraint_hits(sorted(ENGINES.rglob("*constraints.txt")))
    assert not any(hits.values()), hits
    installs = _install_commands((ENGINES / "qwen" / "Dockerfile").read_text(), "qwen-tts")
    assert installs and all("--no-deps" in i for i in installs), installs


def test_the_constraint_name_scan_bites(tmp_path: Path) -> None:
    # ``line.split("==")[0]`` keeps a non-pin, an extra or a marker in the name, so it never equals the ban.
    for line, name in (
        ("orjson>=3.10", "orjson"),
        ("gradio~=5.0", "gradio"),
        ("orjson<4", "orjson"),
        ("orjson[extra]", "orjson"),
        ('gradio ; python_version >= "3.10"', "gradio"),
        ("Gradio[standard]==5.0", "gradio"),
        ('orjson==3.10.15 ; python_version >= "3.10"', "orjson"),
    ):
        assert _constraint_names(line) == {name}, line
    clean = tmp_path / "constraints.txt"
    clean.write_text("torch==2.6.0\n# orjson and gradio were removed\n")
    assert _banned_constraint_hits([clean]) == {clean: set()}
    banned = tmp_path / "server-constraints.txt"
    banned.write_text("orjson>=3.10\ngradio~=5.0\norjson[extra]\n")
    assert _banned_constraint_hits([banned]) == {banned: {"orjson", "gradio"}}
    with pytest.raises(AssertionError, match="vacuously"):
        _banned_constraint_hits([])


def test_the_constraint_name_scan_sees_editable_installs(tmp_path: Path) -> None:
    # Dropping every line that starts with ``-`` hides ``-e`` / ``--editable`` installs of a banned distribution.
    for line, name in (
        ("-e git+https://host/orjson.git#egg=orjson", "orjson"),
        ("--editable git+https://host/gradio.git#egg=Gradio", "gradio"),
        ("--editable=git+https://host/orjson.git#egg=orjson&subdirectory=src", "orjson"),
        ('-e "git+https://host/gradio.git#egg=gradio"', "gradio"),
        ("-e orjson @ git+https://host/orjson.git", "orjson"),
        ("--editable gradio[standard] @ https://example.com/gradio.whl", "gradio"),
        ("-e orjson@git+https://host/orjson.git", "orjson"),
    ):
        assert _constraint_names(line) == {name}, line
    # Genuine options name no distribution, even when the argument text mentions a banned package.
    for line in (
        "-r other-requirements.txt",
        "-c constraints.txt",
        "--index-url https://pypi.org/simple",
        "--extra-index-url https://download.pytorch.org/whl/cu124",
        "--hash=sha256:abc",
        "--hash sha256:abc",
        "# -e git+https://host/orjson.git#egg=orjson",
        "-r other-requirements.txt  # -e git+https://host/torch.git",
    ):
        assert _constraint_names(line) == set(), line
    # A comment that names a banned distribution is not an install of it.
    assert _constraint_names("torch==2.6.0  # orjson was removed") == {"torch"}
    banned = tmp_path / "constraints.txt"
    banned.write_text(
        "-c other.txt\n"
        "-e git+https://host/orjson.git#egg=orjson\n"
        "--editable gradio @ https://example.com/gradio.whl\n"
        "--hash=sha256:deadbeef\n"
        "--index-url https://pypi.org/simple\n",
    )
    assert _banned_constraint_hits([banned]) == {banned: {"orjson", "gradio"}}


def test_editable_egg_fragment_ignores_a_trailing_comment(tmp_path: Path) -> None:
    # ``#egg=`` inside a trailing comment is not the distribution. Searching the raw line used to
    # return that comment's name (``-e . # see #egg=other`` → ``other``).
    for line in (
        "-e . # see #egg=other",
        "-e . # see #egg=orjson",
        "-e . #egg=gradio",
        "--editable .  # note #egg=orjson&subdirectory=src",
        '-e "." # see #egg=gradio',
    ):
        assert _editable_distribution(line) == _UNRESOLVABLE_EDITABLE, line
        assert _constraint_names(line) == {_UNRESOLVABLE_EDITABLE}, line
    for line, name in (
        ("-e git+https://host/orjson.git#egg=orjson # trailing note", "orjson"),
        ("-e orjson @ git+https://host/orjson.git # see #egg=gradio", "orjson"),
        ('-e "gradio @ https://example.com/gradio.whl" # see #egg=orjson', "gradio"),
        ("-e git+https://host/orjson.git#egg=orjson&subdirectory=src # comment", "orjson"),
    ):
        assert _editable_distribution(line) == name, line
        assert _constraint_names(line) == {name}, line
    # Same path the image guard uses: a constraints file, not a hand-built requirement string.
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("-e . # see #egg=orjson\n-e gradio @ https://example.com/gradio.whl # see #egg=orjson\n")
    assert _banned_constraint_hits([constraints]) == {constraints: {"gradio", _UNRESOLVABLE_EDITABLE}}


def test_local_editable_installs_without_egg_are_not_dropped(tmp_path: Path) -> None:
    # ``-e ./path`` has no ``#egg=`` and no ``name @ url``. The option-skip path used to drop it, so a local
    # checkout of a banned package passed the ban. The name is not in the text: record it instead of dropping it.
    for line in (
        "-e ./path",
        "-e .",
        "--editable ./path",
        "--editable=./path",
        "--editable .",
        '-e "./vendor/gradio"',
        "-e git+https://host/torch.git  # name is not in the text",
        "-e git+https://host/gradio.git",
    ):
        assert _constraint_names(line) == {_UNRESOLVABLE_EDITABLE}, line
    # A local path that does name the distribution is still that distribution, not an unresolvable line.
    assert _constraint_names("-e ./vendor/gradio#egg=Gradio") == {"gradio"}
    banned = tmp_path / "constraints.txt"
    banned.write_text("-e .\n--editable ./vendor/gradio\n-c other.txt\n")
    assert _banned_constraint_hits([banned]) == {banned: {_UNRESOLVABLE_EDITABLE}}
    mixed = tmp_path / "mixed-constraints.txt"
    mixed.write_text("orjson>=3.10\n-e .\n")
    assert _banned_constraint_hits([mixed]) == {mixed: {"orjson", _UNRESOLVABLE_EDITABLE}}


def test_the_install_scan_joins_continuation_lines() -> None:
    dockerfile = "RUN --mount=type=cache \\\n    pip install -c /tmp/constraints.txt torch \\\n        torchaudio\n"
    assert _install_commands(dockerfile, "pip install") == [
        "RUN --mount=type=cache pip install -c /tmp/constraints.txt torch torchaudio",
    ]


#: ``spacy`` as a package of its own in an install command: not ``spacy-legacy`` or ``spacy-loggers``.
_SPACY_INSTALL = re.compile(r"(?<![\w-])spacy(?![\w-])")


#: coqui-tts methods that split long text when ``enable_text_splitting=True``. A helper or another call
#: that happens to take the same keyword is not the synthesis site the spaCy rule is about.
_TEXT_SPLIT_CALLS = frozenset({"inference", "inference_stream"})


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _passes_text_splitting(source: str) -> bool:
    """*source* passes ``enable_text_splitting=True`` on ``inference`` or ``inference_stream``."""
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or _call_name(node.func) not in _TEXT_SPLIT_CALLS:
            continue
        for keyword in node.keywords:
            if (
                keyword.arg == "enable_text_splitting"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
            ):
                return True
    return False


def _splits_text_sources(directory: Path) -> list[Path]:
    """Server modules under an engine directory, including a nested package. Tests are not the server."""
    skip = {".venv", "__pycache__", "node_modules", "tests"}
    return [
        path
        for path in directory.rglob("*.py")
        if not skip.intersection(path.relative_to(directory).parts) and not path.name.startswith("test_")
    ]


def _splits_text(engine: str) -> bool:
    """The engine's server asks coqui-tts to split long text into sentences, which needs spaCy."""
    directory = ENGINES / engine
    if not directory.is_dir():
        # A misspelled or renamed engine would glob nothing and read as "doesn't split": fail instead.
        raise FileNotFoundError(f"no engine directory {directory}")
    sources = _splits_text_sources(directory)
    if not sources:
        # An empty directory, or one whose server moved and left no modules, is the same silent miss.
        raise FileNotFoundError(f"no server modules in {directory}")
    return any(_passes_text_splitting(p.read_text()) for p in sources)


def test_a_missing_engine_directory_fails_loudly() -> None:
    # A misspelled or renamed engine must not read as "doesn't split text": the spaCy check would skip it silently.
    with pytest.raises(FileNotFoundError, match="no_such_engine"):
        _splits_text("no_such_engine")


def test_an_engine_directory_with_no_server_modules_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines = tmp_path / "engines"
    (engines / "hollow").mkdir(parents=True)
    (engines / "hollow" / "tests").mkdir()
    (engines / "hollow" / "tests" / "test_server.py").write_text("model.inference(text, enable_text_splitting=True)\n")
    monkeypatch.setattr(sys.modules[__name__], "ENGINES", engines)
    with pytest.raises(FileNotFoundError, match="no server modules"):
        _splits_text("hollow")


def test_the_text_splitting_scan_reads_a_nested_server_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engines = tmp_path / "engines"
    nested = engines / "nested" / "pkg"
    nested.mkdir(parents=True)
    (nested / "server.py").write_text("model.inference(text, enable_text_splitting=True)\n")
    monkeypatch.setattr(sys.modules[__name__], "ENGINES", engines)
    assert _splits_text("nested")


def test_an_engine_that_splits_text_installs_spacy() -> None:
    # coqui-tts doesn't declare spaCy, but splits text over the language's limit (250 characters for English) with
    # it: without it, every long utterance fails with "enable_text_splitting=True requires Spacy".
    splitters = [engine for engine in PINNED_IMAGES if _splits_text(engine)]
    assert "xtts" in splitters
    for engine in splitters:
        command, _flag, constraints = PINNED_IMAGES[engine]
        installs = _install_commands((ENGINES / engine / "Dockerfile").read_text(), command)
        assert any(_SPACY_INSTALL.search(i) for i in installs), f"{engine}: no `spacy` install"
        pins = (ENGINES / engine / constraints).read_text().splitlines()
        assert any(line.startswith("spacy==") for line in pins), f"{engine}: {constraints} doesn't pin spacy"


def test_the_text_splitting_scan_reads_code_not_comments() -> None:
    assert _passes_text_splitting("model.inference(text, enable_text_splitting=True)")
    assert _passes_text_splitting("m.inference_stream(\n    text,\n    enable_text_splitting=True,  # long text\n)")
    for source in (
        "# model.inference(text, enable_text_splitting=True)",
        "model.inference(text, enable_text_splitting=False)  # was enable_text_splitting=True",
        'NOTE = "enable_text_splitting=True requires Spacy"',
        "model.inference(text)",
    ):
        assert not _passes_text_splitting(source), source


def test_the_text_splitting_scan_requires_the_inference_call() -> None:
    # A helper or a config object that takes the same keyword is not the coqui-tts call the spaCy rule is about.
    # Matching any keyword let the rule pass after inference() dropped the flag, as long as the flag remained elsewhere.
    assert _passes_text_splitting("model.inference(text, enable_text_splitting=True)")
    assert not _passes_text_splitting("helper(text, enable_text_splitting=True)")
    assert not _passes_text_splitting("Config(enable_text_splitting=True)")


def test_miso_test_requirements_pin_the_packages_the_header_warns_about() -> None:
    # Unpinned httpx, pytest, hypothesis or soundfile can resolve a release the rest of the file does not
    # constrain: -c server-constraints.txt only pins packages that file names.
    text = (ENGINES / "miso" / "requirements-test.txt").read_text()
    for name in ("httpx", "pytest", "hypothesis", "soundfile"):
        assert re.search(rf"^{re.escape(name)}==\S+", text, re.M), f"{name} is not pinned in requirements-test.txt"


def test_the_spacy_scan_bites() -> None:
    for install in ("RUN pip install -c /tmp/constraints.txt coqui-tts spacy", "RUN pip install spacy==3.7.5"):
        assert _SPACY_INSTALL.search(install), install
    for install in ("RUN pip install -c /tmp/constraints.txt coqui-tts spacy-legacy", "RUN pip install spacy_x"):
        assert not _SPACY_INSTALL.search(install), install


# Each engine's compose service, the argus.peer name callers ask for, and (in gpu-tenant.yaml) its container.
ENGINE_PEERS = {"miso": "miso", "xtts": "xtts", "qwen": "tts", "whisper": "whisper", "grok": "grok"}


def _compose_service(name: str) -> str:
    """The text of one service's block in compose.yaml (two-space indented, up to the next service)."""
    match = re.search(
        rf"^  {re.escape(name)}:(?:\s+#.*)?\n(?P<body>(?:(?:    .*|\s*)\n)+)", (ROOT / "compose.yaml").read_text(), re.M
    )
    assert match, f"compose.yaml has no service {name}"
    return match["body"]


def test_every_engine_container_carries_the_discovery_labels() -> None:
    # argus-iris's agents list the suite's services from these labels (argus-cortex's service module); ARGUS_PEER
    # repeats the name in the environment, because a process cannot read its own labels, and /health reports it.
    for service, peer in ENGINE_PEERS.items():
        block = _compose_service(service)
        for line in (
            f"argus.peer: {peer}",
            "argus.service: argus-echo",
            "argus.health: /health",
            'argus.port: "8031"',
            f"ARGUS_PEER: {peer}",
        ):
            assert re.search(rf"^\s+{re.escape(line)}(\s+#.*)?$", block, re.M), f"{service}: no `{line}`"
        assert ':8031"' in block, f"{service}: argus.port must be the container port it publishes"


def _peer_label_mark(service: str) -> re.Pattern:
    """The not-a-peer mark, with its reason, on the service's own line. ``[ \\t]``, not ``\\s``: ``\\s`` matches a
    newline, so a mark on the next line, or a bare mark followed by the next line, would pass."""
    return re.compile(rf"^  {re.escape(service)}:[ \t]+# nosemgrep: service-peer-label[ \t]+\S", re.M)


def test_a_wyoming_bridge_is_not_labelled_as_a_peer() -> None:
    # The bridges speak Wyoming and serve no /health, so a directory built from the labels must not list them.
    for service in ("wyoming-xtts", "wyoming-miso", "wyoming-qwen", "wyoming-grok", "wyoming-whisper"):
        assert "argus.peer" not in _compose_service(service)
        # argus-ci's service-peer-label rule needs the not-a-peer mark on the service's own line.
        compose = (ROOT / "compose.yaml").read_text()
        assert _peer_label_mark(service).search(compose), service


def test_the_peer_label_mark_scan_bites() -> None:
    mark = _peer_label_mark("wyoming-xtts")
    assert mark.search("services:\n  wyoming-xtts:  # nosemgrep: service-peer-label -- speaks Wyoming\n    image: x\n")
    for compose in (
        "services:\n  wyoming-xtts:\n    # nosemgrep: service-peer-label -- speaks Wyoming\n    image: x\n",
        "services:\n  wyoming-xtts:  # nosemgrep: service-peer-label\n    image: x\n",
    ):
        assert not mark.search(compose), compose


#: Wyoming bridge services in compose.yaml. Digits and further hyphens are part of the service-name grammar
#: (``wyoming-whisper2``, ``wyoming-piper-hq``). ``[a-z]+`` skipped those, so the suite-dir exclusion never ran,
#: and a compose with no match at all made the loop pass vacuously.
_WYOMING_BRIDGE = re.compile(r"^  (wyoming-[a-z0-9-]+):", re.M)


def _wyoming_bridges(compose: str) -> list[str]:
    """Every Wyoming bridge service. Empty means the exclusion check would not have looked at anything."""
    bridges = _WYOMING_BRIDGE.findall(compose)
    assert bridges, "no Wyoming bridge matched; the suite-dir exclusion check would pass vacuously"
    return bridges


def test_every_engine_mounts_the_suite_directory() -> None:
    # argus_cortex.settings reads /etc/argus/suite.env (root-owned, gid 8120, mode 640). Mount the directory (a host
    # without it still starts; a file mount would not, and pins the inode), and join gid 8120 so a non-root image can
    # read it too. compose.suite.yaml may only swap the directory's source, keyed on the same target.
    compose = (ROOT / "compose.yaml").read_text()
    assert re.search(r"^x-suite-dir: &suite-dir /etc/argus:/etc/argus:ro$", compose, re.M)
    assert "suite.env" not in "".join(line.split("#", 1)[0] for line in compose.splitlines())  # no file mount
    for service in ENGINE_PEERS:
        block = _compose_service(service)
        assert re.search(r'^    group_add: \["8120"\]', block, re.M), service
        assert re.search(r"^    volumes:\n      - \*suite-dir$", block, re.M), service
    for bridge in _wyoming_bridges(compose):
        assert "suite-dir" not in _compose_service(bridge), bridge
    suite = (ROOT / "compose.suite.yaml").read_text()
    assert re.search(r'^x-suite-dir: &suite-dir "\$\{ARGUS_SUITE_DIR:-/etc/argus\}:/etc/argus:ro"$', suite, re.M)
    for service in ENGINE_PEERS:
        assert re.search(rf"^  {service}:\n    volumes:\n      - \*suite-dir$", suite, re.M), service


def test_the_wyoming_bridge_exclusion_scan_bites() -> None:
    # A digit or a second hyphen is still a bridge. The old ``wyoming-[a-z]+`` scan matched neither, so a bridge
    # named that way was never checked, and a compose with no match passed the loop without asserting anything.
    compose = (
        "services:\n  wyoming-whisper2:\n    image: x\n  wyoming-piper-hq:\n    image: x\n  whisper:\n    image: x\n"
    )
    assert _wyoming_bridges(compose) == ["wyoming-whisper2", "wyoming-piper-hq"]
    assert re.findall(r"^  (wyoming-[a-z]+):", compose, re.M) == []
    skipped = False
    try:
        _wyoming_bridges("services:\n  whisper:\n    image: x\n")
    except AssertionError as exc:
        skipped = "no Wyoming bridge matched" in str(exc)
    assert skipped, "a compose with no Wyoming bridge must fail the exclusion scan, not pass vacuously"


TTS_ENGINE_SERVERS = {
    "miso": "miso/miso_server.py",
    "xtts": "xtts/xtts_server.py",
    "qwen": "qwen/tts_server.py",
    "grok": "grok/grok_server.py",
}


def test_every_tts_engine_uses_the_contracts_speed_range() -> None:
    # A contract change changes every engine of the capability. Each engine states the range itself (none may import
    # argus_echo), so this keeps the four copies equal to contract/tts.py's.
    from argus_echo.contract import SPEED_MAX, SPEED_MIN

    pattern = re.compile(r"^SPEED_MIN, SPEED_MAX = (?P<lo>[0-9.]+), (?P<hi>[0-9.]+)\b", re.MULTILINE)
    for engine, path in TTS_ENGINE_SERVERS.items():
        m = pattern.search((ENGINES / path).read_text())
        assert m, f"{engine} states no SPEED_MIN, SPEED_MAX"
        assert (float(m["lo"]), float(m["hi"])) == (SPEED_MIN, SPEED_MAX), engine


#: Every engine image, and the user its server runs as.
ENGINE_IMAGES = ("miso", "xtts", "qwen", "whisper", "grok", "wyoming")
IMAGE_USER = "echo"

#: Engines that bake model weights into the image under the user's home (the HF cache, Coqui's data dir), and the text
#: of that RUN: it must run as the image's user, or the server looks in its own empty home and downloads them again.
HOME_BAKES = {"qwen": "Qwen3TTSModel.from_pretrained", "xtts": "snapshot_download"}

#: Directories a server writes at runtime (compose mounts them; unmounted, the image's own copy is used).
WRITABLE_DIRS = {"miso": ("/data", "/hf-cache"), "grok": ("/data",)}


#: A continuation: a backslash that ends its line (Docker allows blanks after it), with the whitespace around it.
_CONTINUATION = re.compile(r"(?P<before>[ \t]*)(?<!\\)\\[ \t]*\n(?P<after>[ \t]*)")


def _instructions(dockerfile: str) -> list[str]:
    """The Dockerfile's instructions, continuation lines joined, comments and blanks dropped.

    A word split by a continuation is joined with nothing between, as Docker does; whitespace on either side of the
    break becomes one space."""
    # Docker drops a `#` line, and a blank one, even inside a continued instruction. Joining first would paste a
    # comment's text into the RUN, or end the instruction at the blank line.
    lines = [
        line
        for line in dockerfile.replace("\r\n", "\n").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    joined = _CONTINUATION.sub(lambda m: " " if m["before"] or m["after"] else "", "\n".join(lines))
    return [line.strip() for line in joined.splitlines() if line.strip()]


def test_instructions_join_continuations_in_crlf_dockerfiles() -> None:
    assert _instructions("RUN a \\\r\n  && b\r\nUSER echo\r\n") == ["RUN a && b", "USER echo"]


def test_instructions_drop_a_comment_inside_a_continued_instruction() -> None:
    dockerfile = "RUN apt-get install a \\\n  # note\n  b\nUSER echo\n"
    assert _instructions(dockerfile) == ["RUN apt-get install a b", "USER echo"]


def test_instructions_join_a_word_split_by_a_continuation_without_a_space() -> None:
    assert _instructions("FROM python:3.13\\\n-slim\nUSER echo\n") == ["FROM python:3.13-slim", "USER echo"]
    assert _instructions("RUN a\\\n  && b\n") == ["RUN a && b"]


def test_instructions_continue_where_docker_does() -> None:
    # Blanks may follow the backslash, and a blank line inside a continued instruction is skipped (BuildKit warns).
    assert _instructions("RUN a \\ \n  b\nUSER echo\n") == ["RUN a b", "USER echo"]
    assert _instructions("RUN a \\\n\n  b\nUSER echo\n") == ["RUN a b", "USER echo"]
    # An escaped backslash at the end of a line continues nothing.
    assert _instructions("RUN echo a\\\\\nUSER echo\n") == ["RUN echo a\\\\", "USER echo"]


def _is_home_env(instruction: str) -> bool:
    parts = instruction.split(None, 1)
    value = parts[1] if len(parts) == 2 else ""
    return bool(parts) and parts[0].upper() == "ENV" and value.strip() == f"HOME=/home/{IMAGE_USER}"


def test_home_env_scan_rejects_bare_and_blank_instructions() -> None:
    # A Dockerfile scan passes each instruction here. A bare ENV, or a blank line a caller did not drop,
    # is not the image user's HOME — the scan must say so, not raise IndexError.
    assert not any(_is_home_env(i) for i in _instructions("FROM y\nENV\n"))
    assert _is_home_env("ENV") is False
    assert _is_home_env("") is False
    assert _is_home_env("   ") is False
    assert _is_home_env(f"ENV HOME=/home/{IMAGE_USER}") is True


def test_helpers_handle_blank_or_bare_instructions() -> None:
    # Blank lines and a keyword with no argument must not raise IndexError in the helpers that split them.
    for blank in ("", "   ", "\t", "USER", "FROM"):
        assert _users([blank]) == []
        assert _runs([blank]) == []
        assert _stage_user([blank]) == "root"
        assert _final_stage([blank]) == [blank]
    assert _users(["", "USER echo"]) == ["echo"]
    assert _stage_user(["FROM x", "USER echo", " "]) == "echo"
    assert _final_stage(["FROM a", "", "FROM b", "RUN c"]) == ["FROM b", "RUN c"]


def _keyword(instruction: str) -> str:
    """The instruction's keyword, upper-cased; "" for a blank line."""
    return (instruction.split(None, 1) or [""])[0].upper()


def _users(instructions: list[str]) -> list[str]:
    instructions = [i for i in instructions if len(i.split(None, 1)) == 2]
    return [i.split(None, 1)[1].strip() for i in instructions if i.split(None, 1)[0].upper() == "USER"]


def _final_stage(instructions: list[str]) -> list[str]:
    """The instructions of the last build stage: what the shipped image is made of (earlier stages are discarded)."""
    starts = [n for n, i in enumerate(instructions) if _keyword(i) == "FROM"]
    return instructions[starts[-1] :] if starts else instructions


def _runs(instructions: list[str]) -> list[str]:
    return [i for i in instructions if _keyword(i) == "RUN"]


def _stage_user(instructions: list[str]) -> str:
    """The user the next instruction runs as: the last USER of the current build stage, inheriting from an earlier
    named stage when FROM names its alias, else root."""
    user = "root"
    stage_users: dict[str, str] = {}
    alias: str | None = None
    for i in instructions:
        parts = i.split(None, 1)
        if len(parts) < 2:  # blank, or a keyword with no argument: it changes no user
            continue
        keyword = parts[0].upper()
        if keyword == "FROM":
            tokens = parts[1].split()
            while tokens and tokens[0].startswith("--"):
                tokens.pop(0)
            base = tokens[0].lower() if tokens else ""
            user = stage_users.get(base, "root")
            alias = None
            if len(tokens) >= 3 and tokens[1].upper() == "AS":
                alias = tokens[2].lower()
                stage_users[alias] = user
        elif keyword == "USER":
            user = parts[1].strip()
            if alias is not None:
                stage_users[alias] = user
    return user


_USERADD_VALUE_OPTS = frozenset(
    {
        "-b",
        "--base-dir",
        "-c",
        "--comment",
        "-d",
        "--home-dir",
        "-e",
        "--expiredate",
        "-f",
        "--inactive",
        "-g",
        "--gid",
        "-G",
        "--groups",
        "-k",
        "--skel",
        "-K",
        "--key",
        "-p",
        "--password",
        "-P",
        "--prefix",
        "-R",
        "--root",
        "--chroot",
        "-s",
        "--shell",
        "-Z",
        "--selinux-user",
    }
)


#: Quoted and escaped text, kept as it is, or a comment: a `#` that starts a word. In `a#b` it is an ordinary character.
_SHELL_COMMENT = re.compile(r"""\\.|'[^']*'|"(?:\\.|[^"\\])*"|(?<![^\s;&|])#[^\n]*""", re.S)


def _shell_commands(script: str) -> list[list[str]]:
    # A backslash before a newline joins the two lines. Any other newline ends a command, as `;` does.
    script = _SHELL_COMMENT.sub(lambda m: "" if m[0].startswith("#") or m[0] == "\\\n" else m[0], script)
    lex = shlex.shlex(script, posix=True, punctuation_chars=";&|\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""  # shlex would drop the rest of the line at any `#`, even inside a word
    commands: list[list[str]] = []
    current: list[str] = []
    for tok in lex:
        if tok and set(tok) <= set(";&|\n"):  # an empty word (`""`) is an argument, not a separator
            if current:
                commands.append(current)
                current = []
        else:
            current.append(tok)
    if current:
        commands.append(current)
    return commands


def _run_creates_user(run_instruction: str, username: str, uid: str = "1000") -> bool:
    body = run_instruction.removeprefix("RUN").strip()
    while body.startswith("--"):
        _, _, body = body.partition(" ")
        body = body.lstrip()
    for tokens in _shell_commands(body):
        if not tokens or Path(tokens[0]).name != "useradd":
            continue
        parsed_uid: str | None = None
        positionals: list[str] = []
        idx = 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--uid" and idx + 1 < len(tokens):
                parsed_uid = tokens[idx + 1]
                idx += 2
            elif tok.startswith("--uid="):
                parsed_uid = tok.split("=", 1)[1]
                idx += 1
            elif re.match(r"-[^-]", tok):
                # Short flags can be joined (`-mu 1000`): the first that takes a value gets the rest, or the next word.
                at = next((n for n, c in enumerate(tok) if n and (c == "u" or f"-{c}" in _USERADD_VALUE_OPTS)), None)
                if at is not None:
                    value = tok[at + 1 :]
                    if not value and idx + 1 < len(tokens):
                        idx += 1
                        value = tokens[idx]
                    if tok[at] == "u":
                        parsed_uid = value
                idx += 1
            elif tok in _USERADD_VALUE_OPTS and idx + 1 < len(tokens):
                idx += 2
            elif tok.startswith("-"):
                idx += 1
            else:
                positionals.append(tok)
                idx += 1
        if parsed_uid == uid and positionals == [username]:
            return True
    return False


def test_the_useradd_scan_reads_joined_short_flags() -> None:
    for flags in ("-u 1000", "-u1000", "-mu 1000", "-lmu1000", "-mg users -u 1000", "-ms /bin/sh -u 1000"):
        assert _run_creates_user(f"RUN useradd {flags} echo", IMAGE_USER), flags
    for flags in ("-mu 1001", "-mg 1000", "-gu 1000", "-m"):
        assert not _run_creates_user(f"RUN useradd {flags} echo", IMAGE_USER), flags


def test_the_shell_scan_ends_a_line_only_at_a_real_comment() -> None:
    assert _shell_commands("echo a#b; rm -rf x") == [["echo", "a#b"], ["rm", "-rf", "x"]]
    assert _shell_commands("curl http://host/#frag && next") == [["curl", "http://host/#frag"], ["next"]]
    assert _shell_commands("echo '#a' \"b #c\" && next") == [["echo", "#a", "b #c"], ["next"]]
    # What a comment says is not run.
    assert _shell_commands("true # && useradd echo") == [["true"]]
    assert _shell_commands("true;# it's off\nnext") == [["true"], ["next"]]


def test_the_shell_scan_ends_a_command_at_a_newline() -> None:
    assert _shell_commands("cmd1 a\ncmd2 b") == [["cmd1", "a"], ["cmd2", "b"]]
    assert _shell_commands("true # off\n\nnext") == [["true"], ["next"]]
    # Not at one that is escaped or quoted.
    assert _shell_commands("cmd1 a \\\n  b\ncmd2") == [["cmd1", "a", "b"], ["cmd2"]]
    assert _shell_commands("echo 'a\nb' c") == [["echo", "a\nb", "c"]]
    assert _run_creates_user("RUN set -e\nuseradd --uid 1000 echo", IMAGE_USER)


def test_the_shell_scan_keeps_an_empty_quoted_argument() -> None:
    assert _shell_commands("cmd \"\" arg && next ''") == [["cmd", "", "arg"], ["next", ""]]
    # useradd's comment left empty: the user name after it still belongs to the same command.
    assert _run_creates_user('RUN useradd --uid 1000 -c "" echo', IMAGE_USER)


def test_no_engine_image_runs_as_root() -> None:
    # A process that escapes the server as root owns the container; every image ends on an unprivileged user.
    assert _run_creates_user("RUN useradd --uid 1000 --create-home echo", IMAGE_USER)
    assert not _run_creates_user("RUN useradd --uid 10001 --create-home echo", IMAGE_USER)
    assert not _run_creates_user("RUN useradd --uid 1000 --create-home otheruser", IMAGE_USER)
    for engine in ENGINE_IMAGES:
        instructions = _instructions((ENGINES / engine / "Dockerfile").read_text())
        user = _stage_user(instructions)
        assert user == IMAGE_USER, f"{engine}: the final stage runs as {user}"
        final = _final_stage(instructions)
        assert any(_run_creates_user(r, IMAGE_USER, "1000") for r in _runs(final)), f"{engine}: no useradd"
        assert any(_is_home_env(i) for i in final), f"{engine}: HOME isn't the user's"


def test_weights_baked_under_home_are_baked_as_the_runtime_user() -> None:
    for engine, bake in HOME_BAKES.items():
        instructions = _instructions((ENGINES / engine / "Dockerfile").read_text())
        at = next(n for n, i in enumerate(instructions) if i.startswith("RUN") and bake in i)
        user = _stage_user(instructions[:at])
        assert user == IMAGE_USER, f"{engine}: weights baked as {user}, served as {IMAGE_USER}"


def test_runtime_dirs_are_owned_by_the_runtime_user() -> None:
    for engine, dirs in WRITABLE_DIRS.items():
        runs = _runs(_final_stage(_instructions((ENGINES / engine / "Dockerfile").read_text())))
        for d in dirs:
            assert any("mkdir -p" in r and d in r and f"chown {IMAGE_USER}:{IMAGE_USER}" in r for r in runs), (
                f"{engine}: {d} isn't created and chowned to {IMAGE_USER}"
            )


def test_the_final_stage_scan_bites() -> None:
    # Setup done only in a builder stage isn't in the shipped image.
    two = _instructions("FROM x AS b\nRUN useradd --uid 1000 echo\nENV HOME=/home/echo\nFROM y\nUSER echo\n")
    assert _runs(_final_stage(two)) == []
    assert not any(_is_home_env(i) for i in _final_stage(two))
    one = _instructions("FROM y\nrun useradd --uid 1000 echo\nenv HOME=/home/echo\n")
    assert len(_runs(_final_stage(one))) == 1
    assert any(_is_home_env(i) for i in _final_stage(one))


def test_the_user_scan_bites() -> None:
    assert _users(_instructions("FROM x\nUSER echo\nRUN a\nUSER root\nCMD y\n")) == ["echo", "root"]
    assert _users(_instructions("FROM x\n# USER echo\nCMD y\n")) == []
    assert _stage_user(_instructions("FROM x\nUSER echo\nRUN a\n")) == "echo"
    assert _stage_user(_instructions("FROM x\n# USER echo\nRUN a\n")) == "root"
    # A new stage starts as root: a USER set in an earlier stage doesn't carry over to an unrelated base.
    assert _stage_user(_instructions("FROM x AS build\nUSER echo\nRUN a\nFROM y\nRUN bake\n")) == "root"
    # A stage built FROM an earlier named stage inherits that stage's last USER (including through an intermediate stage).
    assert _stage_user(_instructions("FROM x AS base\nUSER echo\nFROM base AS runtime\nRUN bake\n")) == "echo"
    assert _stage_user(_instructions("FROM x AS base\nUSER echo\nFROM base AS mid\nFROM mid\nRUN bake\n")) == "echo"
    assert (
        _stage_user(_instructions("FROM x AS base\nUSER echo\nFROM --platform=linux/amd64 base\nRUN bake\n")) == "echo"
    )
    assert _stage_user(_instructions("FROM x AS base\nUSER echo\nFROM base\nUSER root\n")) == "root"
    assert _stage_user(_instructions("FROM x AS build\nUSER echo\nFROM y\nUSER echo\nRUN bake\n")) == "echo"


#: GPU engines whose `/admin/*` routes use one fail-closed bearer. Grok has no admin routes.
GPU_ADMIN_SERVERS = {
    "miso": "miso/miso_server.py",
    "xtts": "xtts/xtts_server.py",
    "qwen": "qwen/tts_server.py",
    "whisper": "whisper/stt_server.py",
}


def _fail_open_admin_lines(source: str) -> list[int]:
    """Lines that assign `_admin_open`, or that call ``bearer(..., open_when_unset=True)`` anywhere.

    A call inside a function body is no safer than one at import: made per request, it opens /admin just the same.
    """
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


def test_no_gpu_engine_defines_a_fail_open_admin_bearer() -> None:
    # dev assigns `_admin_open = bearer(..., open_when_unset=True)` next to the closed dependency.
    assert _fail_open_admin_lines("_admin_open = bearer('ARGUS_ADMIN_TOKEN', open_when_unset=True)\n")
    assert _fail_open_admin_lines("x = bearer('ARGUS_ADMIN_TOKEN', open_when_unset=True)\n")
    assert _fail_open_admin_lines("def f():\n    _admin_open = None\n")
    assert _fail_open_admin_lines("_admin_closed = bearer('ARGUS_ADMIN_TOKEN', open_when_unset=False)\n") == []
    assert _fail_open_admin_lines(
        "async def _require_admin(conn):\n    await bearer('ARGUS_ADMIN_TOKEN', open_when_unset=True)(conn)\n",
    )
    for engine, path in GPU_ADMIN_SERVERS.items():
        hits = _fail_open_admin_lines((ENGINES / path).read_text())
        assert hits == [], f"{engine} defines a module-level fail-open admin bearer on lines {hits}"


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


def _unquoted(line: str) -> str:
    """*line* without an unquoted trailing comment."""
    out: list[str] = []
    quote: str | None = None
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = None
            out.append(char)
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "#" and (index == 0 or line[index - 1].isspace()):
            break
        out.append(char)
    return "".join(out).rstrip()


def _admin_value_blanks_when_unset(value: str) -> bool:
    """True when *value* is a blank whenever the host variable is missing.

    ``$VAR``, ``${VAR}``, ``${VAR:-}`` and ``${VAR-}`` (and a quoted blank) always set the container variable,
    to empty when the host left it unset. A missing value (``VAR:`` or ``- VAR``) is Compose pass-through: a set
    host value is copied and an unset one is left unset, so the suite file can still fill it.
    """
    value = value.strip()
    if value == "":
        return False
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
        if value == "":
            return True
    match = re.fullmatch(r"\$(?:([A-Za-z_][A-Za-z0-9_]*)|\{([A-Za-z_][A-Za-z0-9_]*)(?::?-([^}]*))?\})", value)
    if match is None:
        return False
    default = match.group(3)
    return default is None or not default.strip()


def _blank_admin_env(text: str) -> list[str]:
    """Compose lines that set ``ARGUS_ADMIN_TOKEN`` or ``ARGUS_ADMIN_INSECURE`` to a blank default."""
    key = r"ARGUS_ADMIN_TOKEN|ARGUS_ADMIN_INSECURE"
    mapped = re.compile(rf"^\s*(?:{key})\s*:\s*(?P<value>.*)$")
    listed = re.compile(rf"^\s*-\s*(?:{key})(?:\s*=\s*(?P<value>.*))?$")
    bad: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _unquoted(raw).strip()
        match = mapped.match(line) or listed.match(line)
        if match is None:
            continue
        value = match.groupdict().get("value")
        if value is None or not _admin_value_blanks_when_unset(value):
            continue
        bad.append(f"line {number}: {raw.strip()}")
    return bad


def test_compose_does_not_blank_default_admin_env() -> None:
    # dev sets both on every GPU service as ${VAR:-}, so the container always has them, empty.
    assert _blank_admin_env("      ARGUS_ADMIN_TOKEN: ${ARGUS_ADMIN_TOKEN:-}\n")
    assert _blank_admin_env("      ARGUS_ADMIN_INSECURE: ${ARGUS_ADMIN_INSECURE-}\n")
    assert _blank_admin_env("      ARGUS_ADMIN_TOKEN: ${ARGUS_ADMIN_TOKEN}\n")
    assert _blank_admin_env("      ARGUS_ADMIN_TOKEN: $ARGUS_ADMIN_TOKEN\n")
    assert _blank_admin_env("      - ARGUS_ADMIN_INSECURE=$ARGUS_ADMIN_INSECURE\n")
    assert _blank_admin_env('      ARGUS_ADMIN_TOKEN: ""\n')
    assert _blank_admin_env("      - ARGUS_ADMIN_INSECURE=${ARGUS_ADMIN_INSECURE:-}\n")
    assert _blank_admin_env("      ARGUS_ADMIN_TOKEN:\n      ARGUS_ADMIN_INSECURE:\n") == []
    assert _blank_admin_env("      - ARGUS_ADMIN_TOKEN\n      - ARGUS_ADMIN_INSECURE\n") == []
    assert _blank_admin_env("      ARGUS_PEER: miso\n") == []
    assert _blank_admin_env((ROOT / "compose.yaml").read_text()) == []


def test_compose_blank_admin_env_sees_quoted_blank_interpolations() -> None:
    # Compose sets the container variable to empty when the host one is unset, quotes or not.
    assert _blank_admin_env('      ARGUS_ADMIN_TOKEN: "${ARGUS_ADMIN_TOKEN:-}"\n')
    assert _blank_admin_env("      ARGUS_ADMIN_INSECURE: '${ARGUS_ADMIN_INSECURE}'\n")
    assert _blank_admin_env('      ARGUS_ADMIN_TOKEN: "$ARGUS_ADMIN_TOKEN"\n')
    assert _blank_admin_env('      - ARGUS_ADMIN_INSECURE="${ARGUS_ADMIN_INSECURE-}"\n')
    # A quoted non-blank default still sets a real value, so it is not flagged.
    assert _blank_admin_env('      ARGUS_ADMIN_TOKEN: "${ARGUS_ADMIN_TOKEN:-secret}"\n') == []


#: Each TTS engine's server, and the clone routes that create, export, replace or delete a stored voice.
CLONE_GUARDED = {
    "miso/miso_server.py": {
        "/clone-voice",
        "/clones/import",
        "/clones/{companion_id}/download",
        "/clones/{companion_id}",
    },
    "xtts/xtts_server.py": {
        "/clone-voice",
        "/clones/import",
        "/clones/{companion_id}/download",
        "/clones/{companion_id}",
    },
    "qwen/tts_server.py": {
        "/clone-voice",
        "/clones/import",
        "/clones/{companion_id}/download",
        "/clones/{companion_id}",
    },
    "grok/grok_server.py": {"/clone-voice", "/clones/{voice_id}"},
}
_CLONE_ROUTE = re.compile(r"^/clone-voice$|^/clones(?:/|$)")
# FastAPI's decorators that register a route. The others the engines use (exception_handler, middleware) take no path.
_ROUTE_METHODS = frozenset(
    {
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "head",
        "options",
        "trace",
        "route",
        "api_route",
        "websocket",
        "websocket_route",
    }
)


def _clone_routes(source: str) -> dict[str, bool]:
    """Every ``@app.<method>(path, ...)`` route on a clone path that isn't a GET of ``/clones`` itself, and whether
    its decorator depends on ``_clone_consumer``. The path may be the first argument or ``path=``. A route whose path
    isn't a string literal fails the scan: it could be a clone route, and skipping it would pass it unguarded."""
    found: dict[str, bool] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for deco in node.decorator_list:
            if not (isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute)):
                continue
            if deco.func.attr not in _ROUTE_METHODS:
                continue
            path = deco.args[0] if deco.args else next((kw.value for kw in deco.keywords if kw.arg == "path"), None)
            if not (isinstance(path, ast.Constant) and isinstance(path.value, str)):
                raise AssertionError(f"line {deco.lineno}: the route on {node.name}() has no literal path to check")
            if not _CLONE_ROUTE.match(path.value):
                continue
            if deco.func.attr == "get" and path.value == "/clones":
                continue
            guarded = any(
                isinstance(n, ast.Name) and n.id == "_clone_consumer"
                for kw in deco.keywords
                if kw.arg == "dependencies"
                for n in ast.walk(kw.value)
            )
            found[path.value] = found.get(path.value, True) and guarded
    return found


def test_every_clone_route_takes_the_clone_token() -> None:
    # dev leaves clone download, delete and import open to anyone who can reach the port, with no way to close them.
    for path, expected in CLONE_GUARDED.items():
        routes = _clone_routes((ENGINES / path).read_text())
        assert set(routes) == expected, f"{path}: clone routes {sorted(routes)}; update CLONE_GUARDED"
        assert all(routes.values()), f"{path}: unguarded clone routes {sorted(r for r, ok in routes.items() if not ok)}"


def test_groks_synthesis_routes_take_the_consumer_token() -> None:
    # xAI bills every utterance to the operator, so Grok's synthesis is closed to callers nobody named (#140).
    source = (ENGINES / "grok/grok_server.py").read_text()
    for route in ("/synthesise", "/synthesise/stream"):
        assert f'@app.post("{route}", dependencies=[Depends(_synthesis_consumer)])' in source, route
    # It has its own opt-out: the clone routes' ARGUS_ECHO_CLONE_INSECURE must never open billed synthesis.
    assert _assigned(source, "_synthesis_consumer") == (
        "consumer_bearer(_CONSUMERS, insecure=SYNTHESIS_INSECURE, listen_host=_listen_host, on_call=_log_synthesis_call)"
    )


def test_the_clone_route_scan_bites() -> None:
    guarded = '@app.delete("/clones/{x}", dependencies=[Depends(_clone_consumer)])\nasync def d(x):\n    pass\n'
    assert _clone_routes(guarded) == {"/clones/{x}": True}
    assert _clone_routes('@app.delete("/clones/{x}")\nasync def d(x):\n    pass\n') == {"/clones/{x}": False}
    admin = '@app.post("/clone-voice", dependencies=[Depends(_require_admin)])\nasync def c():\n    pass\n'
    assert _clone_routes(admin) == {"/clone-voice": False}
    # GET /clones is the unauthenticated listing endpoint (no audio/prompts); other methods on /clones and
    # GET routes under /clones/... (such as /clones/{x}/download) must be scanned.
    assert _clone_routes('@app.get("/clones")\nasync def l():\n    pass\n') == {}
    assert _clone_routes('@app.delete("/clones")\nasync def d():\n    pass\n') == {"/clones": False}
    assert _clone_routes('@app.get("/clones/{x}/download")\nasync def dl(x):\n    pass\n') == {
        "/clones/{x}/download": False
    }
    guarded_dl = (
        '@app.get("/clones/{x}/download", dependencies=[Depends(_clone_consumer)])\nasync def dl(x):\n    pass\n'
    )
    assert _clone_routes(guarded_dl) == {"/clones/{x}/download": True}
    # The path given by keyword is the same route.
    keyword = '@app.delete(path="/clones/{x}")\nasync def d(x):\n    pass\n'
    assert _clone_routes(keyword) == {"/clones/{x}": False}
    assert _clone_routes(keyword.replace(")", ", dependencies=[Depends(_clone_consumer)])", 1)) == {"/clones/{x}": True}
    # A path the scan can't read is an error, never a skip.
    for unread in ("@app.delete(CLONES)", '@app.delete(f"{BASE}/x")', "@app.delete(path=CLONES)", "@app.delete()"):
        with pytest.raises(AssertionError, match="no literal path"):
            _clone_routes(f"{unread}\nasync def d(x):\n    pass\n")
    # A decorator that registers no route has no path to read.
    assert _clone_routes("@app.exception_handler(ApiError)\nasync def h(r, e):\n    pass\n") == {}


# A shell installer fetched at build time, piped into a shell: whatever the URL serves that day runs in the build.
_PIPED_INSTALLER = re.compile(
    r"\b(?:curl|wget)\b[^|]*\|\s*"
    r"(?:sudo(?:\s+-\S+)*\s+)?"
    r"(?:(?:/usr/bin/)?env\s+)?"
    r"(?:/(?:usr/)?bin/)?"
    r"(?:sh|bash|python3?)\b"
)
# An image a build copies from, pinned to an exact tag and digest.
_PINNED_FROM = re.compile(r"--from=\S+:[^\s@]+@sha256:[0-9a-f]{64}(?=\s|$)")


def _piped_installers(dockerfile: str) -> list[str]:
    # Dockerfile keywords are case-insensitive: `run curl ... | sh` is a RUN too.
    return [i for i in _instructions(dockerfile) if _keyword(i) == "RUN" and _PIPED_INSTALLER.search(i)]


def test_no_engine_image_pipes_a_downloaded_installer_into_a_shell() -> None:
    offenders = {
        engine.name: found
        for engine in sorted(ENGINES.iterdir())
        if (engine / "Dockerfile").is_file() and (found := _piped_installers((engine / "Dockerfile").read_text()))
    }
    assert offenders == {}


def test_the_miso_image_takes_uv_from_a_pinned_image() -> None:
    # uv resolves and installs every package in the image, so the uv itself is fixed by version and digest.
    copies = [i for i in _instructions((ENGINES / "miso" / "Dockerfile").read_text()) if "astral-sh/uv" in i]
    assert copies and all(i.startswith("COPY") and _PINNED_FROM.search(i) for i in copies), copies


def _unpinned_bases(dockerfile: str) -> list[str]:
    """Each FROM whose image is neither pinned by tag and digest nor a stage named earlier in the file."""
    stages = {"scratch"}  # Docker's reserved empty base: it has no tag or digest to pin
    found = []
    for words in (i.split() for i in _instructions(dockerfile) if _keyword(i) == "FROM"):
        image, *alias = [w for w in words[1:] if not w.startswith("--")]
        if image.lower() not in stages and not re.fullmatch(r"[^\s@]+:[^\s@/]+@sha256:[0-9a-f]{64}", image):
            found.append(image)
        if len(alias) == 2:
            stages.add(alias[1].lower())
    return found


def test_every_engine_image_pins_its_base_by_digest() -> None:
    # A tag moves: two builds of one revision could sit on different OS and Python layers. Dependabot proposes new digests.
    images = [e / "Dockerfile" for e in sorted(ENGINES.iterdir()) if (e / "Dockerfile").is_file()]
    assert images
    assert {str(d): found for d in images if (found := _unpinned_bases(d.read_text()))} == {}


def test_the_base_image_scan_bites() -> None:
    pinned = f"python:3.13-slim@sha256:{'a' * 64}"
    assert _unpinned_bases("FROM python:3.13-slim\n") == ["python:3.13-slim"]
    assert _unpinned_bases("from python\n") == ["python"]
    assert _unpinned_bases(f"FROM {pinned} AS build\nFROM --platform=linux/amd64 build\n") == []
    assert _unpinned_bases(f"FROM {pinned} AS build\nFROM debian:13\n") == ["debian:13"]
    assert _unpinned_bases(f"FROM {pinned} AS build\nFROM scratch\nFROM SCRATCH AS out\n") == []
    assert _unpinned_bases("FROM scratch:1\nFROM me/scratch\n") == ["scratch:1", "me/scratch"]


def test_the_installer_scan_bites() -> None:
    assert _piped_installers("RUN curl -LsSf https://astral.sh/uv/install.sh | sh\n")
    assert _piped_installers("RUN apt-get update && wget -qO- https://x.example/i.sh | bash\n")
    assert _piped_installers("run curl -fsSL https://x.example/install.sh | sh\n")
    assert _piped_installers("Run\twget -qO- https://x.example/i.sh | bash\n")
    assert _piped_installers("RUN curl -fsSL https://x.example/install.sh | sudo -E bash\n")
    assert _piped_installers("RUN curl -fsSL https://x.example/install.sh | /bin/sh\n")
    assert _piped_installers("RUN curl -fsSL https://x.example/install.sh | /usr/bin/env bash\n")
    assert _piped_installers("RUN curl -fsSL https://x.example/install.sh | python3\n")
    assert not _piped_installers("RUN curl -fsS http://localhost:8031/health | grep ok\n")


def test_the_pinned_from_scan_matches_a_digest_at_end_of_instruction() -> None:
    digest = "a" * 64
    assert _PINNED_FROM.search(f"COPY --from=ghcr.io/astral-sh/uv:0.11.9@sha256:{digest}")
    assert _PINNED_FROM.search(f"COPY --from=ghcr.io/astral-sh/uv:0.11.9@sha256:{digest} /uv /usr/local/bin/")
    assert not _PINNED_FROM.search("COPY --from=ghcr.io/astral-sh/uv:0.11.9 /uv /usr/local/bin/")


RELEASE = ROOT / ".github" / "workflows" / "release.yml"


def _release_tag_job(text: str) -> str:
    """The `release-tag` job block, so a `tag` step in another job is not read as this one."""
    match = re.search(r"^  release-tag:\n(?P<body>.*?)(?=^  [A-Za-z0-9_-]+:|\Z)", text, re.M | re.S)
    assert match, "release.yml has no release-tag job"
    return match.group("body")


def _release_tag_script(text: str | None = None) -> str:
    """The `run` script of release-tag's `tag` step, dedented."""
    job = _release_tag_job(RELEASE.read_text() if text is None else text)
    match = re.search(
        r"^      - id: tag\n(?:        (?!run:).*\n)*        run: \|\n(?P<body>(?:          .*\n|\s*\n)+)", job, re.M
    )
    assert match, "release.yml has no release-tag `tag` step with a run script"
    return "\n".join(line[10:] for line in match["body"].splitlines()) + "\n"


def _release_tag_outputs(ref_name: str, tmp_path: Path) -> dict[str, str]:
    out = tmp_path / f"out-{ref_name}"
    env = {**os.environ, "GITHUB_EVENT_NAME": "push", "GITHUB_REF_NAME": ref_name, "GITHUB_SHA": "abc"}
    env["GITHUB_OUTPUT"] = str(out)
    subprocess.run(["bash", "-e", "-c", _release_tag_script()], env=env, check=True, cwd=tmp_path)
    return dict(line.split("=", 1) for line in out.read_text().splitlines())


def test_the_release_tag_script_is_taken_from_the_release_tag_job() -> None:
    text = (
        "jobs:\n"
        "  decoy:\n"
        "    steps:\n"
        "      - id: tag\n"
        "        run: |\n"
        "          echo decoy\n"
        "  release-tag:\n"
        "    steps:\n"
        "      - id: tag\n"
        "        run: |\n"
        "          echo real\n"
    )
    assert _release_tag_script(text) == "echo real\n"


def test_only_a_final_release_tag_moves_latest(tmp_path: Path) -> None:
    # A pushed pre-release used to reach the unconditional `type=raw,value=latest`, so :latest pointed at it.
    for tag in ("v0.2.0", "v10.11.12"):
        assert _release_tag_outputs(tag, tmp_path)["final"] == "true", tag
    for tag in ("v0.2.0-rc1", "v0.2.0rc1", "v0.2.0b1", "v0.2.0a1", "v0.2.0.dev1", "v0.2"):
        assert _release_tag_outputs(tag, tmp_path)["final"] == "false", tag
    text = RELEASE.read_text()
    assert "final: ${{ steps.tag.outputs.final }}" in text
    latest = [line.strip() for line in text.splitlines() if re.search(r"\blatest\b", line) and "value=" in line]
    assert latest == ["type=raw,value=latest,enable=${{ needs.release-tag.outputs.final == 'true' }}"], latest
    assert re.search(r"^\s*flavor: latest=false\s*$", text, re.M), "metadata-action must not add `latest` itself"


GPU_SERVERS = ("miso/miso_server.py", "xtts/xtts_server.py", "qwen/tts_server.py", "whisper/stt_server.py")


def _assigned(source: str, name: str) -> str:
    """The expression the module assigns to *name*, on one line. It must be assigned once, so nothing replaces it."""
    values = [
        ast.unparse(node.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    assert len(values) == 1, (name, values)
    return values[0]


def test_every_tts_engine_guards_its_clone_routes_with_cortexs_consumer_check() -> None:
    for path in CLONE_GUARDED:
        source = (ENGINES / path).read_text()
        assert _assigned(source, "_CONSUMERS") == "ConsumerTokens(CLONE_TOKENS, on_skipped=_log_skipped_token)", path
        assert _assigned(source, "_clone_consumer") == (
            "consumer_bearer(_CONSUMERS, insecure=CLONE_INSECURE, listen_host=_listen_host, on_call=_log_clone_call)"
        ), path


CALLER_GUARDED = (
    "miso/miso_server.py",
    "xtts/xtts_server.py",
    "qwen/tts_server.py",
    "whisper/stt_server.py",
    "grok/grok_server.py",
)
#: Where a consumer's token passes the caller gate too: the engines whose synthesis reads the consumer from it.
CALLER_TAKES_CONSUMERS = {"miso/miso_server.py", "xtts/xtts_server.py", "qwen/tts_server.py"}


def test_every_engine_holds_its_other_writes_to_cortexs_api_token() -> None:
    for path in CALLER_GUARDED:
        source = (ENGINES / path).read_text()
        consumers = ", consumers=_CONSUMERS" if path in CALLER_TAKES_CONSUMERS else ""
        assert _assigned(source, "_require_caller") == (
            "api_token(API_TOKEN, open_without_token=lambda: published_on_loopback(_listen_host()), "
            f"exempt_paths=_CALLER_EXEMPT{consumers})"
        ), path
        assert "Depends(_require_caller)" in source, path


def test_every_engine_counts_an_unset_listen_host_as_every_interface() -> None:
    # The guards above open without a token only on loopback, so a loopback default here would open them in the image.
    for path in CALLER_GUARDED:
        tree = ast.parse((ENGINES / path).read_text())
        (listen,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_listen_host"]
        returned = ast.unparse(listen.body[-1])
        assert returned == "return os.environ.get('UVICORN_HOST', '0.0.0.0').strip()", path


def test_every_gpu_engine_leaves_the_plain_http_broker_rule_to_cortex() -> None:
    # argus-cortex's broker client drops a token bound for a plain-http host nobody allowed (0.20). The engines
    # carried their own copy of that rule until then; a second copy would drift from cortex's.
    for path in GPU_SERVERS:
        source = (ENGINES / path).read_text()
        assert "aregistered(coordinator_from_env())" in source, path
        assert "_plaintext_broker_host" not in source and "build_coordinator" not in source, path


_LOOPBACK_PORT = re.compile(r'- "\$\{(?:ECHO_BIND|WYOMING_BIND):-127\.0\.0\.1\}:[^"\n]+"')


def _published_ports(compose: str) -> list[list[str]]:
    """Every line of every ``ports:`` block, one list per block, comments and blank lines left out. A block ends at
    the first line indented no deeper than its ``ports:`` key that isn't a list item. An inline value
    (``ports: ["8145:8031"]``) is kept as the block's one line, so it fails the loopback check."""
    lines = compose.splitlines()
    blocks: list[list[str]] = []
    for number, line in enumerate(lines):
        key = re.match(r"^( *)ports:(.*)$", line)
        if not key:
            continue
        indent, inline = len(key[1]), key[2].split("#", 1)[0].strip()
        block = [inline] if inline else []
        for nxt in lines[number + 1 :]:
            text = nxt.strip()
            if not text or text.startswith("#"):
                continue
            if len(nxt) - len(nxt.lstrip()) <= indent and not text.startswith("-"):
                break
            block.append(text)
        blocks.append(block)
    return blocks


def test_the_port_scan_reads_every_entry_of_a_block() -> None:
    compose = (
        "services:\n"
        "  a:\n"
        "    ports:\n"
        '      - "${ECHO_BIND:-127.0.0.1}:8140:8031"\n'
        "      # a comment\n"
        '      - "8146:8032"\n'
        "      - target: 9000\n"
        "        host_ip: 0.0.0.0\n"
        "    environment:\n"
        "      X: 1\n"
        "  b:\n"
        '    ports: ["9001:9001"]\n'
    )
    blocks = _published_ports(compose)
    assert blocks == [
        ['- "${ECHO_BIND:-127.0.0.1}:8140:8031"', '- "8146:8032"', "- target: 9000", "host_ip: 0.0.0.0"],
        ['["9001:9001"]'],
    ]
    assert [bool(_LOOPBACK_PORT.fullmatch(line)) for line in blocks[0]] == [True, False, False, False]
    assert not _LOOPBACK_PORT.fullmatch(blocks[1][0])


def test_every_published_port_binds_to_loopback_by_default() -> None:
    # Every route but /admin/* is unauthenticated, and Grok's synthesis is billed: a port published as a bare
    # "8145:8031" would be on every interface of the host. ECHO_BIND is the engine opt-in; Wyoming uses
    # WYOMING_BIND so widening ECHO_BIND does not expose an unauthenticated bridge. Every line of every ports:
    # block is checked, so a second entry, an unquoted one or the long syntax (target:, host_ip:) fails too.
    compose = (ROOT / "compose.yaml").read_text()
    blocks = _published_ports(compose)
    assert len(blocks) >= 10, blocks  # five engines and five bridges
    for block in blocks:
        assert block, "an empty ports: block"
        for line in block:
            assert _LOOPBACK_PORT.fullmatch(line), f"compose.yaml publishes {line!r} off ECHO_BIND/WYOMING_BIND"
    # The hosted engine's doc says so where it says how to start it, not only further down.
    run_it = re.search(r"^## Run it\n(?P<body>.*?)^## ", (ROOT / "docs" / "grok.md").read_text(), re.M | re.S)
    assert run_it and "ECHO_BIND" in run_it["body"] and "127.0.0.1" in run_it["body"]


def _miso_docs_explain_admin_published_bind(doc: str) -> bool:
    rows = [line for line in doc.splitlines() if line.startswith("| `ARGUS_ADMIN_INSECURE`")]
    if len(rows) != 1:
        return False
    row = rows[0]
    row_ok = (
        "not compose's `ECHO_BIND`" in row
        and "guard never reads" in row
        and "never applies in a container, whatever `ECHO_BIND` is" in row
    )
    compose = re.search(r"^Under Docker Compose(?P<body>.*?)\n\n", doc, re.M | re.S)
    if not compose:
        return False
    flat = " ".join(compose["body"].split())
    compose_ok = (
        "`ARGUS_ADMIN_INSECURE`" in flat
        and "cannot check `ECHO_BIND`" in flat
        and "reads `ARGUS_PUBLISHED_BIND` instead, which compose never sets" in flat
        and "never applies under compose, whatever `ECHO_BIND` is" in flat
    )
    return row_ok and compose_ok


def test_the_miso_docs_tell_argus_published_bind_from_echo_bind() -> None:
    # Compose publishes on ECHO_BIND; argus-cortex's admin opt-out reads ARGUS_PUBLISHED_BIND, which compose never
    # sets. Both places in the doc must say how the two relate, or an operator reads the guard as checking ECHO_BIND.
    doc = (ROOT / "docs" / "miso-config.md").read_text()
    assert _miso_docs_explain_admin_published_bind(doc)
    assert not _miso_docs_explain_admin_published_bind(
        "Under Docker Compose ARGUS_PUBLISHED_BIND and ARGUS_ADMIN_INSECURE exist.\n\n"
        "| `ARGUS_ADMIN_INSECURE` | empty | ECHO_BIND and ARGUS_PUBLISHED_BIND are unrelated |\n"
    )


def _voice_policy_resources(doc: str) -> set[str]:
    """Key suffixes of every Resource ARN in the doc's JSON policy blocks and inline statements.

    ``arn:aws:s3:::voice/generated/voice/*`` yields ``generated/voice/*``. An ARN that is not
    ``voice/<key>`` (and any non-ARN value such as ``"*"``) is kept as written, so a broad grant
    cannot disappear from the set. Both array (``"Resource": [...]``) and scalar
    (``"Resource": "arn:..."``) forms are collected across the whole doc, so a statement outside a
    fence still counts.
    """
    keys: list[str] = []
    for array, scalar in re.findall(r'"Resource"\s*:\s*(?:\[(.*?)\]|"([^"]*)")', doc, re.S):
        values = re.findall(r'"([^"]*)"', array) if array else [scalar]
        for raw in values:
            resource = raw.strip()
            if resource.startswith("arn:aws:s3:::"):
                resource = resource.removeprefix("arn:aws:s3:::").removeprefix("voice/")
            if resource:
                keys.append(resource)
    return set(keys)


def _bucket_wildcard(resource: str) -> bool:
    """True when *resource* grants the whole bucket (``voice/*`` → ``*``) rather than one prefix."""
    if resource in {"*", "/*"} or resource.startswith("*"):
        return True
    # ``voice*`` and ``voice/*`` grant a whole bucket; ``generated/voice/*`` has a prefix after the bucket.
    if not resource.endswith("*"):
        return False
    body = resource[:-1].strip("/")
    return "/" not in body


def test_the_miso_s3_docs_keep_voice_clones_private() -> None:
    """Clone prompts are a voice identity: the docs must not ask for a publicly readable bucket."""
    doc = (ROOT / "docs" / "miso-config.md").read_text()
    assert "The objects must be readable there" not in doc
    assert "Only `generated/voice/` must be readable there; keep `voice_clones/` private" in doc
    # Every Resource, not the first: re.search used to let a later public statement through.
    resources = _voice_policy_resources(doc)
    assert resources == {"generated/voice/*"}
    assert not any("voice_clones" in resource for resource in resources)
    assert not any(_bucket_wildcard(resource) for resource in resources)


def test_the_voice_policy_scan_sees_a_later_public_statement() -> None:
    """A second Resource must fail the privacy rule. re.search only ever returned the first."""
    doc = (ROOT / "docs" / "miso-config.md").read_text()
    needle = '"Resource": ["arn:aws:s3:::voice/generated/voice/*"]'
    assert needle in doc
    later_clones = doc.replace(
        needle,
        needle + "\n    },\n    {\n"
        '      "Effect": "Allow",\n'
        '      "Principal": {"AWS": ["*"]},\n'
        '      "Action": ["s3:GetObject"],\n'
        '      "Resource": ["arn:aws:s3:::voice/voice_clones/*"]',
        1,
    )
    first = re.search(r'"Resource": \["arn:aws:s3:::voice/([^"]*)"\]', later_clones)
    assert first is not None and first.group(1) == "generated/voice/*"
    clones = _voice_policy_resources(later_clones)
    assert clones == {"generated/voice/*", "voice_clones/*"}
    assert any("voice_clones" in resource for resource in clones)

    later_bucket = doc.replace(
        needle,
        needle + "\n    },\n    {\n"
        '      "Effect": "Allow",\n'
        '      "Principal": {"AWS": ["*"]},\n'
        '      "Action": ["s3:GetObject"],\n'
        '      "Resource": ["arn:aws:s3:::voice/*"]',
        1,
    )
    opened = _voice_policy_resources(later_bucket)
    assert "*" in opened and _bucket_wildcard("*")
    assert opened != {"generated/voice/*"}

    same_array = doc.replace(
        needle,
        '"Resource": ["arn:aws:s3:::voice/generated/voice/*", "arn:aws:s3:::voice/voice_clones/*"]',
        1,
    )
    assert "voice_clones/*" in _voice_policy_resources(same_array)

    # Scalar Resource statements (inside or outside a json fence), wildcards and compact spacing must be caught too.
    assert _voice_policy_resources('```json\n{"Resource": "arn:aws:s3:::voice/*"}\n```') == {"*"}
    assert _voice_policy_resources('{"Resource": "arn:aws:s3:::*"}') == {"*"}
    assert _voice_policy_resources('{"Resource": "*"}') == {"*"}
    assert _voice_policy_resources('{"Resource": ["arn:aws:s3:::voice/generated/voice/*", "*"]}') == {
        "generated/voice/*",
        "*",
    }
    assert _voice_policy_resources('{"Resource": "arn:aws:s3:*:*:*"}') == {"arn:aws:s3:*:*:*"}
    assert _voice_policy_resources('{"Resource":["arn:aws:s3:::voice/voice_clones/*"]}') == {"voice_clones/*"}

    # Bucket-wide patterns like voice/* (with or without leading slash) must be rejected while scoped prefixes pass.
    assert _bucket_wildcard("voice/*") is True
    assert _bucket_wildcard("/voice/*") is True
    assert _bucket_wildcard("/voice*") is True
    assert _bucket_wildcard("other/*") is True
    assert _bucket_wildcard("voice/generated/*") is False
    assert _bucket_wildcard("generated/voice/*") is False
    # A leading slash must not hide a whole-bucket grant: rstrip("/") left "/voice" and looked "scoped".
    assert _bucket_wildcard("/voice/*") is True
    assert _bucket_wildcard("/voice*") is True
    assert _bucket_wildcard("/voice/generated/*") is False
    assert _voice_policy_resources('{"Resource": "arn:aws:s3:::/voice/*"}') == {"/voice/*"}
    assert any(
        _bucket_wildcard(resource) for resource in _voice_policy_resources('{"Resource": "arn:aws:s3:::/voice/*"}')
    )


def test_the_docs_say_grok_media_is_an_unguessable_capability_url() -> None:
    # POST /synthesise is token-gated, but GET /media/{name} is not: a player fetches audio_url without the
    # consumer token. The docs have to say that the name is a uuid4 hex and that listing is off, or an
    # operator cannot tell whether a guessed name would leak a billed WAV.
    text = " ".join((ROOT / "docs" / "grok.md").read_text().split()).lower()
    assert "uuid4" in text
    assert "takes no token" in text
    assert "no directory listing" in text


def test_the_docs_say_to_set_grok_public_url_when_widening_the_bind() -> None:
    # GROK_PUBLIC_URL defaults to localhost. Widening ECHO_BIND without setting it hands a remote client an
    # audio_url that points at that client's own machine.
    text = (ROOT / "docs" / "grok.md").read_text()
    run_it = text.split("## Run it", 1)[1].split("## ", 1)[0]
    assert "ECHO_BIND" in run_it and "GROK_PUBLIC_URL" in run_it
    assert "localhost:8145" in run_it


def test_the_docs_warn_that_grok_media_capability_uses_public_url_transport() -> None:
    text = " ".join((ROOT / "docs" / "grok.md").read_text().split()).lower()
    assert "not loopback" in text
    assert "https://" in text and "grok_public_url" in text
    assert "capability" in text and "token-free" in text
    assert "exposed on that transport" in text


def test_the_docs_say_grok_records_who_made_a_voice() -> None:
    # The Grok engine records the consumer behind each /clone-voice in owners.json and answers 404 to another
    # consumer's DELETE. Two passages went on saying it records no owner, so an operator could not tell who may
    # delete a billed voice.
    assert "owners.json" in (ROOT / "engines" / "grok" / "grok_server.py").read_text()
    for doc in ("docs/api.md", "docs/grok.md"):
        text = " ".join((ROOT / doc).read_text().split()).lower()
        assert "owners.json" in text, doc
        for stale in ("records no owner", "no owner is recorded", "does not check ownership", "it records no owner"):
            assert stale not in text, (doc, stale)


def _plain_http_key_host_defaults(text: str) -> list[str]:
    """Compose lines that pre-populate ``ARGUS_PLAIN_HTTP_KEY_HOSTS`` with a non-empty value or fallback."""
    mapped = re.compile(r"^\s*ARGUS_PLAIN_HTTP_KEY_HOSTS\s*:\s*(?P<value>.*)$")
    listed = re.compile(r"^\s*-\s*ARGUS_PLAIN_HTTP_KEY_HOSTS(?:\s*=\s*(?P<value>.*))?$")
    bad: list[str] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _unquoted(raw).strip()
        match = mapped.match(line) or listed.match(line)
        if match is None:
            continue
        value = (match.groupdict().get("value") or "").strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1].strip()
        # Unwrap ${NEW:-${OLD:-default}} to the innermost default: anything left is a host compose supplies itself.
        while interp := re.fullmatch(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*(?::?-(.*))?\})", value):
            value = (interp.group(1) or "").strip()
        if not value:
            continue
        bad.append(f"line {number}: {raw.strip()}")
    return bad


def test_env_example_does_not_enable_plain_http_grok_token_by_default() -> None:
    # Plain-HTTP bearer transmission must be an explicit opt-in, never pre-populated in .env.example or compose.yaml.
    lines = (ROOT / ".env.example").read_text().splitlines()
    for line in lines:
        stripped = _unquoted(line).strip()
        if not stripped or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip().removeprefix("ARGUS_ECHO_")
        if key in {"WYOMING_GROK_PLAIN_HTTP_HOSTS", "ARGUS_PLAIN_HTTP_KEY_HOSTS"}:
            assert value.strip() == "", f".env.example pre-populates {key}={value!r}"
        assert not key.startswith("WYOMING_") or not key.endswith("_ENGINE_URL"), (
            f".env.example hard-sets {key}, masking the ARGUS_*_URL fallback"
        )
    # compose.yaml's ${VAR:-default} overrides an empty .env value, so wyoming-grok must not supply a host default.
    wyoming_grok = _compose_service("wyoming-grok")
    assert "ARGUS_PLAIN_HTTP_KEY_HOSTS" in wyoming_grok
    assert _plain_http_key_host_defaults((ROOT / "compose.yaml").read_text()) == []
    assert "default `grok:8031`" not in (ROOT / "docs" / "grok.md").read_text()


def test_the_plain_http_host_default_scan_bites() -> None:
    for bad in (
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${WYOMING_GROK_PLAIN_HTTP_HOSTS:-grok:8031}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${WYOMING_GROK_PLAIN_HTTP_HOSTS-grok:8031}\n",
        '      ARGUS_PLAIN_HTTP_KEY_HOSTS: "${WYOMING_GROK_PLAIN_HTTP_HOSTS:-grok:8031}"\n',
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: grok:8031\n",
        '      ARGUS_PLAIN_HTTP_KEY_HOSTS: "grok:8031"\n',
        "      - ARGUS_PLAIN_HTTP_KEY_HOSTS=${WYOMING_GROK_PLAIN_HTTP_HOSTS:-grok:8031}\n",
        "      - ARGUS_PLAIN_HTTP_KEY_HOSTS=grok:8031\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${NEW_HOSTS:-${WYOMING_GROK_PLAIN_HTTP_HOSTS:-grok:8031}}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${NEW_HOSTS:-}${OLD_HOSTS:-grok:8031}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${NEW_HOSTS:-${OLD_HOSTS:-},grok:8031}\n",
    ):
        assert _plain_http_key_host_defaults(bad), bad
    for ok in (
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${WYOMING_GROK_PLAIN_HTTP_HOSTS:-}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${WYOMING_GROK_PLAIN_HTTP_HOSTS-}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${WYOMING_GROK_PLAIN_HTTP_HOSTS}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: $WYOMING_GROK_PLAIN_HTTP_HOSTS\n",
        '      ARGUS_PLAIN_HTTP_KEY_HOSTS: ""\n',
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS:\n",
        "      - ARGUS_PLAIN_HTTP_KEY_HOSTS\n",
        "      - ARGUS_PLAIN_HTTP_KEY_HOSTS=${WYOMING_GROK_PLAIN_HTTP_HOSTS:-}\n",
        "      ARGUS_PLAIN_HTTP_KEY_HOSTS: ${NEW_HOSTS:-${WYOMING_GROK_PLAIN_HTTP_HOSTS:-}}\n",
    ):
        assert _plain_http_key_host_defaults(ok) == [], ok


_PYTHON_IMAGE = re.compile(r"^(?:.*/)?python:(\d+\.\d+)(?:$|[.-]|@)")


def _python_path_mismatches(dockerfile: str) -> list[str]:
    """Each ``pythonX.Y`` an image names in a path that isn't the ``python:X.Y`` its final stage is built from."""
    instructions = _instructions(dockerfile)
    stage_bases: dict[str, str | None] = {}
    base: str | None = None
    for instruction in instructions:
        parts = instruction.split(None, 1)
        if not parts or parts[0].upper() != "FROM":
            continue
        if len(parts) < 2:
            base = None
            continue
        tokens = parts[1].split()
        while tokens and tokens[0].startswith("--"):
            tokens.pop(0)
        if not tokens or (len(tokens) > 1 and not (len(tokens) == 3 and tokens[1].upper() == "AS")):
            base = None
            continue
        image = tokens[0]
        if image.lower() in stage_bases:
            base = stage_bases[image.lower()]
        else:
            match = _PYTHON_IMAGE.match(image)
            base = match.group(1) if match else None
        if len(tokens) == 3:
            stage_bases[tokens[2].lower()] = base
    if base is None:
        raise AssertionError("final stage has no pinned python:X.Y base image")
    body = "\n".join(_final_stage(instructions))
    # A trailing slash is not required: /usr/bin/python3.11, /usr/bin/python3.11.2 and ENV PYTHON=/usr/bin/python3.11
    # name a version at a path-segment boundary just as /usr/lib/python3.11/site-packages does.
    return [v for v in re.findall(r"""/python(\d+\.\d+)(?:\.\d+)*(?=[/\s"']|$)""", body) if v != base]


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
    # The version only has to end a path segment. A required trailing slash misses the interpreter
    # itself: /usr/local/bin/python3.11, ENV PYTHON=/usr/bin/python3.11, and a quoted JSON exec form.
    for bare in (
        "FROM python:3.13-slim\nCOPY /usr/local/bin/python3.11 /usr/local/bin/\n",
        "FROM python:3.13-slim\nENV PYTHON=/usr/bin/python3.11\n",
        'FROM python:3.13-slim\nCMD ["/usr/bin/python3.11"]\n',
        "FROM python:3.13-slim\nENV PYTHON='/usr/bin/python3.11'\n",
        "FROM python:3.13-slim\nENV PYTHON=/usr/bin/python3.11",
        "FROM python:3.13-slim\nENV LD_LIBRARY_PATH=/usr/lib/python3.11.2/site-packages\n",
        "FROM python:3.13-slim\nENV PYTHON=/usr/bin/python3.11.1\n",
    ):
        assert _python_path_mismatches(bare) == ["3.11"], bare
        assert _python_path_mismatches(bare.replace("python3.11", "python3.13")) == []

    # FROM flags (--platform=...), stage aliases (AS name), and multi-stage builds are parsed on the final stage.
    flagged = (
        "FROM --platform=$BUILDPLATFORM python:3.12-slim\n"
        "ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib\n"
    )
    assert _python_path_mismatches(flagged) == ["3.11"]
    assert _python_path_mismatches(flagged.replace("python3.11", "python3.12")) == []

    aliased = (
        "FROM --platform=linux/amd64 python:3.12-slim AS runtime\n"
        "ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib\n"
    )
    assert _python_path_mismatches(aliased) == ["3.11"]

    multistage = (
        "FROM python:3.12-slim AS builder\n"
        "RUN echo /usr/local/lib/python3.12/site-packages\n"
        "FROM --platform=$BUILDPLATFORM python:3.13-slim AS runtime\n"
        "ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib\n"
    )
    assert _python_path_mismatches(multistage) == ["3.12"]
    fixed_multistage = multistage.replace("python3.12/site-packages/nvidia", "python3.13/site-packages/nvidia")
    assert _python_path_mismatches(fixed_multistage) == []

    inherited = (
        "FROM python:3.12-slim AS base\n"
        "FROM --platform=linux/amd64 base AS runtime\n"
        "ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib\n"
    )
    assert _python_path_mismatches(inherited) == ["3.11"]

    # An unpinned or unrecognised final base must fail loudly rather than passing vacuously.
    for unpinned in (
        "FROM python:3\nENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib\n",
        "FROM python:${PY_VERSION}\nENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib\n",
        "FROM ubuntu:24.04\nENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib\n",
        "FROM python:3.12-slim AS builder\nFROM python:${PY_VERSION}\n",
        "FROM\n",
        "",
    ):
        with pytest.raises(AssertionError, match="no pinned python:X.Y base image"):
            _python_path_mismatches(unpinned)


@pytest.mark.parametrize("broken", ["miso", "wyoming-whisper"])  # the first profile and the last
def test_the_compose_job_fails_when_any_profile_does_not_resolve(tmp_path: Path, broken: str) -> None:
    # The step's own script, run as GitHub runs it (`bash -e`), with a docker that rejects one profile.
    workflow = (ROOT / ".github" / "workflows" / "engines.yml").read_text()
    step = re.search(r"- name: Every profile resolves\n        run: \|\n((?:          .*\n)+)", workflow)
    assert step
    script = tmp_path / "step.sh"
    script.write_text(textwrap.dedent(step[1]))
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\n[ "$3" != "$BROKEN_PROFILE" ]\n')  # docker compose --profile <name> config -q
    docker.chmod(0o755)

    def run(profile: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "BROKEN_PROFILE": profile}
        return subprocess.run(["bash", "-e", str(script)], env=env, capture_output=True, text=True, check=False)

    ok = run("")
    assert ok.returncode == 0 and f"{broken} ok" in ok.stdout, ok.stderr
    assert run(broken).returncode != 0


def _miso_locked_sync_pythons(dockerfile: str) -> list[str]:
    # Comment lines are not a live install: a dead `# uv sync --locked --python 3.12` must not satisfy the pin.
    live = [line for line in dockerfile.splitlines() if not line.lstrip().startswith("#")]
    return re.findall(r"\buv sync --locked --python (\d+\.\d+)", "\n".join(live))


def test_the_locked_sync_scan_reads_every_sync_on_a_line() -> None:
    dockerfile = (
        "# uv sync --locked --python 3.10\nRUN uv sync --locked --python 3.11 && uv sync --locked --python 3.12\n"
    )
    assert _miso_locked_sync_pythons(dockerfile) == ["3.11", "3.12"]


def test_miso_names_one_python_everywhere() -> None:
    # Miso's environment is locked for one minor version: the image, uv's pin file and the sync must all name it.
    miso = ENGINES / "miso"
    pinned = (miso / ".python-version").read_text().strip()
    dockerfile = (miso / "Dockerfile").read_text()
    assert re.findall(r"^FROM\s+python:(\d+\.\d+)", dockerfile, flags=re.MULTILINE) == [pinned]
    # --locked: a uv.lock that no longer matches pyproject.toml fails the build. Without it uv resolves again, and the
    # image installs versions nobody reviewed.
    assert _miso_locked_sync_pythons(dockerfile) == [pinned]
    assert len(re.findall(r"^[^#\n]*\buv sync\b", dockerfile, flags=re.MULTILINE)) == 1


def test_miso_lock_check_ignores_a_commented_locked_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A comment that still names `--locked` must not hide a live `uv sync` that dropped it.
    miso = tmp_path / "miso"
    miso.mkdir()
    (miso / ".python-version").write_text("3.12\n")
    (miso / "Dockerfile").write_text(
        "FROM python:3.12-slim\n# uv sync --locked --python 3.12\nRUN uv sync --python 3.12 --no-install-project\n"
    )
    monkeypatch.setattr(sys.modules[__name__], "ENGINES", tmp_path)
    with pytest.raises(AssertionError):
        test_miso_names_one_python_everywhere()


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


def _workflow_permissions(workflow: str) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """The top-level and each job's permissions. A value on the `permissions:` line itself (`write-all`, `read-all`,
    `{...}`) is kept whole under `*`, so a check that names the scopes it allows fails on one it can't read."""
    top: dict[str, str] = {}
    jobs: dict[str, dict[str, str]] = {}
    in_top_perms = False
    in_jobs = False
    current_job: str | None = None
    in_job_perms = False
    for raw in workflow.splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()
        inline = content.removeprefix("permissions:").strip() if content.startswith("permissions:") else ""
        if indent == 0:
            in_top_perms = content == "permissions:"
            if inline:
                top["*"] = inline
            in_jobs = content == "jobs:"
            current_job = None
            in_job_perms = False
        elif in_top_perms and indent == 2 and ":" in content:
            k, v = content.split(":", 1)
            top[k.strip()] = v.strip()
        elif in_jobs and indent == 2 and content.endswith(":"):
            current_job = content[:-1].strip()
            jobs.setdefault(current_job, {})
            in_job_perms = False
        elif in_jobs and current_job and indent == 4:
            in_job_perms = content == "permissions:"
            if inline:
                jobs[current_job]["*"] = inline
        elif in_jobs and current_job and in_job_perms and indent == 6 and ":" in content:
            k, v = content.split(":", 1)
            jobs[current_job][k.strip()] = v.strip()
    return top, jobs


def test_release_workflow_scopes_id_token_write_to_pypi_publish_jobs() -> None:
    top, jobs = _workflow_permissions((ROOT / ".github" / "workflows" / "release.yml").read_text())
    assert "id-token" not in top, top
    assert top == {"contents": "read"}
    assert [name for name, perms in jobs.items() if "*" in perms] == []
    oidc_jobs = {name for name, perms in jobs.items() if perms.get("id-token") == "write"}
    assert oidc_jobs == {"publish-testpypi", "publish-pypi"}
    assert "build" in jobs and "test-install" in jobs


def test_the_permissions_scan_keeps_a_value_on_the_permissions_line() -> None:
    top, jobs = _workflow_permissions(
        "permissions: write-all  # everything\n"
        "jobs:\n"
        "  a:\n    permissions: read-all\n    steps: []\n"
        "  b:\n    permissions: {id-token: write}\n"
        "  c:\n    permissions:\n      contents: read\n"
        "  d:\n    runs-on: x\n"
    )
    assert top == {"*": "write-all"}
    assert jobs == {"a": {"*": "read-all"}, "b": {"*": "{id-token: write}"}, "c": {"contents": "read"}, "d": {}}


# Every way a stored clone could reach an unpickler: torch.load (weights_only or not, under any alias), torch.save (which
# would write the next one), a pickle module, or numpy with allow_pickle.
_PICKLERS = {"pickle", "_pickle", "dill", "cloudpickle", "joblib"}


def _unpickling(source: str) -> list[str]:
    found = []
    tree = ast.parse(source)
    torches = {"torch", "torch.serialization"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            torches |= {a.asname for a in node.names if a.asname and a.name in ("torch", "torch.serialization")}
        elif isinstance(node, ast.ImportFrom) and node.module == "torch":
            torches |= {a.asname or a.name for a in node.names if a.name == "serialization"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("load", "save") and ast.unparse(node.value) in torches:
            found.append(f"{node.lineno}: {ast.unparse(node)}")
        elif isinstance(node, ast.keyword) and node.arg == "allow_pickle":
            if not (isinstance(node.value, ast.Constant) and node.value.value is False):
                found.append(f"{node.value.lineno}: allow_pickle")
        elif isinstance(node, ast.Import):
            found += [f"{node.lineno}: import {a.name}" for a in node.names if a.name.split(".")[0] in _PICKLERS]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = {a.name for a in node.names}
            if node.module.split(".")[0] in _PICKLERS or (
                node.module in ("torch", "torch.serialization") and names & {"load", "save"}
            ):
                found.append(f"{node.lineno}: from {node.module} import")
    return found


@pytest.mark.parametrize("server", ["miso/miso_server.py", "xtts/xtts_server.py", "qwen/tts_server.py"])
def test_no_engine_server_can_unpickle_a_stored_clone(server: str) -> None:
    assert _unpickling((ENGINES / server).read_text()) == []
    # Unpickling is a separate one-time command, shipped in the image beside the server.
    engine = server.split("/")[0]
    assert "torch.load" in (ENGINES / engine / "migrate_clones.py").read_text()
    copies = [line for line in (ENGINES / engine / "Dockerfile").read_text().splitlines() if line.startswith("COPY")]
    assert any("migrate_clones.py" in line for line in copies)


def test_the_unpickling_check_catches_each_form() -> None:
    for source in (
        "import torch\ntorch.load(b, weights_only=True)",
        "torch.save(p, b)",
        "import pickle",
        "from pickle import loads",
        "from torch import load",
        "import torch as t\nt.load(b)",
        "import torch\ntorch.serialization.load(b)",
        "import torch.serialization as ts\nts.load(b)",
        "from torch import serialization\nserialization.load(b)",
        "from torch.serialization import load",
        "from cloudpickle import loads",
        "from dill import loads",
        "np.load(f, allow_pickle=True)",
    ):
        assert _unpickling(source), source
    for source in (
        "from safetensors.torch import load\nload(b)\n# torch.load",
        "import json\njson.load(f)",
        "np.load(f, allow_pickle=False)",
    ):
        assert _unpickling(source) == [], source


def _imports(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def _uncopied_modules(engine: Path) -> set[str]:
    """The engine's own modules that a file its Dockerfile copies imports, and that the Dockerfile leaves out."""
    dockerfile = (engine / "Dockerfile").read_text().replace("\\\n", " ")
    local = {p.stem for p in engine.glob("*.py")}
    shipped: set[str] = set()
    for line in dockerfile.splitlines():
        if not line.startswith("COPY "):
            continue
        words = line.split()[1:]
        if any(w.startswith("--from=") for w in words):
            continue
        sources = [w for w in words[:-1] if not w.startswith("--")]
        for src in sources:
            if src in (".", "./", engine.name, f"{engine.name}/"):
                shipped |= local
            elif any(ch in src for ch in "*?["):
                shipped |= {p.stem for p in engine.glob(src) if p.parent == engine and p.suffix == ".py"}
            elif Path(src).name.endswith(".py") and (engine / src).resolve().parent == engine.resolve():
                stem = Path(src).stem
                if stem in local:
                    shipped.add(stem)
    if local and not shipped:
        return set(local)
    needed = {name for module in shipped for name in _imports((engine / f"{module}.py").read_text())}
    return (needed & local) - shipped


@pytest.mark.parametrize("engine", sorted(p.parent.name for p in ENGINES.glob("*/Dockerfile")))
def test_every_image_copies_the_modules_its_server_imports(engine: str) -> None:
    # The engines' tests run in the source tree, where a module the image lacks is importable.
    assert _uncopied_modules(ENGINES / engine) == set()


def test_the_image_module_check_sees_a_missing_one(tmp_path: Path) -> None:
    (tmp_path / "server.py").write_text("import os\nfrom helper import x\n")
    (tmp_path / "helper.py").write_text("x = 1\n")
    (tmp_path / "Dockerfile").write_text("COPY requirements.txt \\\n  server.py ./\n")
    assert _uncopied_modules(tmp_path) == {"helper"}
    (tmp_path / "Dockerfile").write_text("COPY server.py helper.py ./\n")
    assert _uncopied_modules(tmp_path) == set()
    # Directory/glob copies expand against the engine directory, and a COPY that ships no .py fails.
    (tmp_path / "Dockerfile").write_text("COPY server*.py ./\n")
    assert _uncopied_modules(tmp_path) == {"helper"}
    (tmp_path / "Dockerfile").write_text("COPY *.py ./\n")
    assert _uncopied_modules(tmp_path) == set()
    (tmp_path / "Dockerfile").write_text("COPY . /app\n")
    assert _uncopied_modules(tmp_path) == set()
    (tmp_path / "Dockerfile").write_text("COPY data/ /app/data/\n")
    assert _uncopied_modules(tmp_path) == {"server", "helper"}
    (tmp_path / "Dockerfile").write_text("COPY server.py tools/helper.py /app/\n")
    assert _uncopied_modules(tmp_path) == {"helper"}
    (tmp_path / "Dockerfile").write_text("COPY ./server.py ./helper.py /app/\n")
    assert _uncopied_modules(tmp_path) == set()


def _vram_shortfalls(manifest: str) -> list[str]:
    """Residents whose ``vram_mb`` isn't above a ``measured peak N GB`` in the comment before them. The unit is
    ambiguous there, so N is read as GiB, the larger of the two."""
    short: list[str] = []
    pre_peaks: list[float] = []
    resident_peaks: list[float] = []
    name = ""
    in_resident = False
    resident_indent = 0
    for line in manifest.splitlines():
        stripped = line.strip()
        if not stripped:
            in_resident = False
        elif stripped.startswith("#"):
            found = [float(gb) * 1024 for gb in re.findall(r"measured peak (\d+(?:\.\d+)?) GB", line)]
            indent = len(line) - len(line.lstrip())
            if in_resident and indent > resident_indent:
                resident_peaks += found
            else:
                in_resident = False
                pre_peaks += found
        elif match := re.match(r"(\s*)- name:\s*(\S+)", line):
            resident_indent = len(match[1])
            name = match[2]
            resident_peaks = pre_peaks
            pre_peaks = []
            in_resident = True
        elif match := re.match(r"\s*vram_mb:\s*(\d+)", line):
            short += [f"{name}: {match[1]} MiB <= {peak:.0f} MiB" for peak in resident_peaks if int(match[1]) <= peak]
            resident_peaks = []
            in_resident = False
    return short


def test_vram_budgets_are_above_their_measured_peak() -> None:
    # iris places by vram_mb: a budget at or under what the engine was seen to use over-commits the card.
    entry = "  # measured peak 18.1 GB of device memory\n  - name: miso\n    vram_mb: {}\n"
    assert _vram_shortfalls(entry.format(18500)) == ["miso: 18500 MiB <= 18534 MiB"]
    assert _vram_shortfalls(entry.format(18700)) == []
    # An unconsumed peak comment on a resident without vram_mb must not carry over to the next resident.
    no_vram_first = (
        "  # measured peak 18.1 GB of device memory\n"
        "  - name: first\n"
        "    adapter: argus-http\n"
        "  - name: second\n"
        "    vram_mb: 2000\n"
    )
    assert _vram_shortfalls(no_vram_first) == []
    # A peak comment before the next resident still counts when the previous resident had no vram_mb and no blank line.
    adjacent_next = (
        "  # measured peak 2 GB of device memory\n"
        "  - name: a\n"
        "  # measured peak 18.1 GB of device memory\n"
        "  - name: b\n"
        "    vram_mb: 18500\n"
    )
    assert _vram_shortfalls(adjacent_next) == ["b: 18500 MiB <= 18534 MiB"]
    manifest = (ROOT / "gpu-tenant.yaml").read_text()
    assert len(re.findall(r"measured peak \d", manifest)) >= 2  # Miso's and Whisper's: the pattern still finds them
    assert _vram_shortfalls(manifest) == []


def test_a_peak_comment_only_applies_to_the_resident_it_precedes() -> None:
    # A resident with a measured peak but no vram_mb line must not hand that peak to the next resident.
    manifest = (
        "  # measured peak 18.1 GB of device memory\n"
        "  - name: first\n"
        "    cpu: 100m\n"
        "  - name: second\n"
        "    vram_mb: 18500\n"
    )
    assert _vram_shortfalls(manifest) == []


def test_the_miso_cpu_idle_docs_keep_the_never_unload_sentinel() -> None:
    doc = (ROOT / "docs" / "miso-config.md").read_text()
    paragraph = re.search(r"With `ARGUS_ECHO_MISO_DEVICE=cpu`.*?(?=\n## )", doc, re.S)
    assert paragraph, "miso-config.md has no CPU-only idle paragraph"
    text = paragraph.group(0)
    assert "-1" in text and "never unloads" in text, text


def _miso_cpu_idle_qualifies_sum(doc: str) -> bool:
    paragraph = re.search(r"With `ARGUS_ECHO_MISO_DEVICE=cpu`.*?(?=\n## |\Z)", doc, re.S)
    if not paragraph:
        return False
    flat = " ".join(paragraph.group(0).split())
    if not re.search(r"[^.]*negative[^.]*never unloads[^.]*", flat):
        return False
    if not re.search(r"[^.]*negative[^.]*never added[^.]*", flat):
        return False
    sum_sentence = re.search(r"[^.]*added together[^.]*", flat)
    if not sum_sentence:
        return False
    sent = sum_sentence.group(0)
    if "-1" in sent:
        return False
    return bool(re.search(r"(`0` or more|\b0 or more\b|non-negative|not negative)", sent, re.I))


def test_the_miso_cpu_idle_docs_qualify_the_added_together_sum() -> None:
    """-1 (any negative) means never: plain addition read GPU=-1 with CPU=300 as a real 299 s idle
    timeout, so an operator on a CPU-only host could not get the never-unload behaviour it asks for."""
    doc = (ROOT / "docs" / "miso-config.md").read_text()
    assert _miso_cpu_idle_qualifies_sum(doc), doc
    assert not _miso_cpu_idle_qualifies_sum(
        "With `ARGUS_ECHO_MISO_DEVICE=cpu` a negative value never unloads. -1 + 300 = 299 s added together.\n## Next"
    )
    assert not _miso_cpu_idle_qualifies_sum(
        "With `ARGUS_ECHO_MISO_DEVICE=cpu` a negative value never unloads: a negative value is never added. "
        "Its timeout is 300 s added together.\n## Next"
    )


def test_the_miso_clone_voice_status_lists_the_reference_text_mismatch_422() -> None:
    doc = (ROOT / "docs" / "miso-api.md").read_text()
    section = re.search(r"^## POST /clone-voice\n(?P<body>.*?)(?=^## |\Z)", doc, re.M | re.S)
    assert section, "miso-api.md has no POST /clone-voice section"
    status = re.search(r"^Status:.*?(?=\n\n|\Z)", section["body"], re.M | re.S)
    assert status, "clone-voice has no Status paragraph"
    assert "reference_text" in status.group(0) and "422" in status.group(0), status.group(0)


def test_the_miso_clone_voice_status_lists_the_other_owner_404() -> None:
    """The route answers 404, not 403, for another consumer's clone; undocumented, it read as a wrong status code."""
    doc = (ROOT / "docs" / "miso-api.md").read_text()
    section = re.search(r"^## POST /clone-voice\n(?P<body>.*?)(?=^## |\Z)", doc, re.M | re.S)
    assert section, "miso-api.md has no POST /clone-voice section"
    status = re.search(r"^Status:.*?(?=\n\n|\Z)", section["body"], re.M | re.S)
    assert status, "clone-voice has no Status paragraph"
    entry = re.search(r"`404`[^;]*", status.group(0))
    assert entry, status.group(0)
    assert "another consumer owns" in entry.group(0) and "api.md#clone-owners" in entry.group(0), entry.group(0)


def test_the_miso_download_section_documents_auth_and_ownership() -> None:
    doc = (ROOT / "docs" / "miso-api.md").read_text()
    section = re.search(r"^## GET /clones/\{companion_id\}/download\n(?P<body>.*?)(?=^## |\Z)", doc, re.M | re.S)
    assert section, "miso-api.md has no download section"
    body = section["body"]
    assert "ECHO_CLONE_TOKENS" in body and "503" in body and "404" in body and "owner" in body, body


def test_the_040_changelog_does_not_call_grok_synthesis_unchanged() -> None:
    text = (ROOT / "CHANGELOG.md").read_text()
    section = re.search(r"^## \[0\.4\.0\].*?(?=^## |\Z)", text, re.M | re.S)
    assert section, "CHANGELOG.md has no 0.4.0 section"
    owner = re.search(r"An owned clone is its owner's.*?(?=\n- |\n### )", section.group(0), re.S)
    assert owner, "0.4.0 has no owned-clone entry"
    assert "Grok are unchanged" not in owner.group(0)


def test_the_env_example_does_not_treat_a_blank_admin_token_as_valid() -> None:
    text = (ROOT / ".env.example").read_text()
    assert "A blank ARGUS_ADMIN_TOKEN= is still forwarded and defines the variable" not in text
    assert "blank ARGUS_ADMIN_TOKEN" in text


def test_the_watermark_contract_is_per_route_not_per_engine() -> None:
    # pack-argus-echo-baeea81dae: Miso marks /synthesise and leaves /synthesise/stream unmarked, so a consumer that
    # treats the engine as watermarked and plays the stream gets unmarked audio. The contract, docs and changelog
    # must say watermarking is a property of the route, not the engine.
    per_route = re.compile(r"per[- ]route\s+property,?\s+not\s+per[- ]engine", re.I)
    api = (ROOT / "docs" / "api.md").read_text()
    contract = (ROOT / "src" / "argus_echo" / "contract" / "tts.py").read_text()
    changelog = (ROOT / "CHANGELOG.md").read_text()
    for name, text in (("docs/api.md", api), ("contract/tts.py", contract), ("CHANGELOG.md", changelog)):
        assert per_route.search(text), f"{name} does not state that watermarking is per-route, not per-engine"
    # The stream route is named as the unmarked one for Miso, so a reader can't take the engine as watermarked.
    assert re.search(r"Miso's\s+`?/?synthesise`?\s+marks\s+the\s+stored\s+clip", api), (
        "api.md does not name Miso's /synthesise as the marked route"
    )
    # stream_watermark documents that its value describes the stream, not the engine.
    docstring = re.search(r'def stream_watermark.*?"""(.*?)"""', contract, re.S)
    assert docstring and re.search(r"this stream, not the engine", docstring.group(1)), docstring and docstring.group(1)


def test_miso_requirements_test_pins_the_locked_cortex() -> None:
    lock = (ENGINES / "miso" / "uv.lock").read_text()
    match = re.search(r'^name = "argus-cortex"\nversion = "(?P<ver>[^"]+)"', lock, re.M)
    assert match, "miso uv.lock has no argus-cortex version"
    req = (ENGINES / "miso" / "requirements-test.txt").read_text()
    assert f"argus-cortex[server,remote,yaml]=={match.group('ver')}" in req


def test_wyoming_bridges_do_not_inherit_the_operator_token() -> None:
    compose = (ROOT / "compose.yaml").read_text()
    for bridge in _wyoming_bridges(compose):
        block = _compose_service(bridge)
        assert "ECHO_API_TOKEN" not in "".join(line.split("#", 1)[0] for line in block.splitlines()), bridge
        assert re.search(r"\$\{WYOMING_BIND:-127\.0\.0\.1\}", block), bridge


def test_the_xtts_checkpoint_docs_warn_that_loading_one_unpickles_it() -> None:
    """The section said a legacy model.pth "loads as it is" with no word that a checkpoint from elsewhere can run code."""
    doc = (ROOT / "docs" / "xtts.md").read_text()
    section = re.search(r"^## Fine-tuned checkpoints\n(?P<body>.*?)(?=^## |\Z)", doc, re.M | re.S)
    assert section, "xtts.md has no Fine-tuned checkpoints section"
    warning = re.search(r"^> \*\*Security.*?(?=\n\n|\Z)", section["body"], re.M | re.S)
    assert warning, "the Fine-tuned checkpoints section has no security warning"
    text = " ".join(warning.group(0).replace("\n> ", " ").split())
    for needed in (
        "source you trust",
        "`model.pth`",
        "`speakers_xtts.pth`",
        "run code",
        "sha256sum",
        "Before `/admin/load`",
    ):
        assert needed in text, (needed, text)


def test_stock_model_downloads_are_pinned_to_a_hub_commit() -> None:
    qwen = (ENGINES / "qwen" / "Dockerfile").read_text()
    assert "revision=revs[0]" in qwen and "revision=revs[1]" in qwen
    miso = (ENGINES / "miso" / "Dockerfile").read_text()
    assert "MISO_TTS_TOKENIZER_REVISION=9535bd9b1d1dea6acafbdc4813b728796aeb28da" in miso
    generator = (ENGINES / "miso" / "generator.py").read_text()
    assert "9535bd9b1d1dea6acafbdc4813b728796aeb28da" in generator


def _http_engine_servers() -> list[Path]:
    servers = sorted(ENGINES.glob("*/*_server.py"))
    assert len(servers) >= 5, servers
    return servers


def test_every_engine_installs_cortex_body_cap_and_defines_no_local_copy() -> None:
    for path in _http_engine_servers():
        tree = ast.parse(path.read_text(), filename=str(path))
        imports_body_cap = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "argus_cortex.server"
            and any(a.name == "BodyCap" for a in node.names)
            for node in ast.walk(tree)
        )
        assert imports_body_cap, f"{path.relative_to(ROOT)} does not import BodyCap from argus_cortex.server"
        installs_body_cap = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_middleware"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "BodyCap"
            for node in ast.walk(tree)
        )
        assert installs_body_cap, f"{path.relative_to(ROOT)} does not install BodyCap middleware"
        local_caps = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and (node.name.endswith("BodyCap") or node.name == "_BodyOverCap")
        ]
        assert not local_caps, f"{path.relative_to(ROOT)} defines local body-cap class(es): {local_caps}"


# What the engines take from argus-cortex, each of which was once a copy in two or more of them (#401).
_CORTEX_HELPERS = frozenset(
    {
        "api_token",
        "bearer_consumer",
        "check_bearer",
        "clone_consumer",
        "clone_insecure",
        "clone_tokens",
        "consent_id_from",
        "consumer_bearer",
        "ConsumerTokens",
        "env_float",
        "get_float",
        "is_s3_not_found",
        "loopback_only",
        "published_on_loopback",
        "read_member",
        "require_caller",
        "safetensors_metadata",
        "slug_id",
        "synthesis_consumer",
        "time_stretch",
        "TimeStretcher",
        "UnreadyHealth",
    }
)


def _own_copies(source: str) -> list[str]:
    """The cortex helpers *source* defines for itself, at any depth, with or without a leading underscore."""
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    names = (node.name for node in ast.walk(ast.parse(source)) if isinstance(node, defs))
    return sorted(name for name in names if name.lstrip("_") in _CORTEX_HELPERS)


def test_no_engine_defines_its_own_copy_of_a_cortex_helper() -> None:
    for path in _http_engine_servers():
        assert not (copies := _own_copies(path.read_text())), f"{path.relative_to(ROOT)}: {copies}"
    assert _own_copies("class _TimeStretcher: ...\ndef f():\n    def read_member(): ...") == [
        "_TimeStretcher",
        "read_member",
    ]
    assert _own_copies("from argus_cortex.fs import slug_id\nx = slug_id('a')") == []


def _dotted(node: ast.AST) -> str | None:
    """``a.b.c`` as written, or None for anything but a name and its attributes."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := _dotted(node.value)):
        return f"{base}.{node.attr}"
    return None


def _run_at_import(node: ast.AST):
    """*node* and what is under it, less the function bodies, which don't run when the module is imported."""
    yield node
    children = ast.iter_child_nodes(node)
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        children = [*node.decorator_list, node.args]
    elif isinstance(node, ast.Lambda):
        children = [node.args]
    for child in children:
        yield from _run_at_import(child)


def _settings_apply_problem(source: str) -> str | None:
    """Why an engine breaks CLAUDE.md's rule that it applies cortex's settings at import, before it reads its own
    configuration (the environment, cortex's settings, or a setting from its ``declared.py``). None when it doesn't."""
    body = ast.parse(source).body
    settings: set[str] = set()  # names for the module argus_cortex.settings
    functions: dict[str, str] = {}  # names imported from it, each with the name it has there
    declared: set[str] = set()  # names for declared.py, and for what is imported from it
    for node in body:
        if isinstance(node, ast.ImportFrom) and node.module == "argus_cortex":
            settings |= {a.asname or a.name for a in node.names if a.name == "settings"}
        elif isinstance(node, ast.ImportFrom) and node.module == "argus_cortex.settings":
            functions |= {a.asname or a.name: a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module == "declared":
            declared |= {a.asname or a.name for a in node.names}
        elif isinstance(node, ast.Import):
            settings |= {a.asname or a.name for a in node.names if a.name == "argus_cortex.settings"}
            declared |= {a.asname or a.name for a in node.names if a.name == "declared"}
    if not (settings or functions):
        return "does not import argus_cortex.settings at module top level"

    def reads_configuration(node: ast.AST) -> bool:
        if isinstance(node, ast.Attribute | ast.Name):
            return (node.attr if isinstance(node, ast.Attribute) else node.id) in ("environ", "getenv")
        if not (isinstance(node, ast.Call) and (called := _dotted(node.func))):
            return False
        owner, _, name = called.rpartition(".")
        if not owner:
            return functions.get(name, "").startswith("get")
        # declared.API_TOKEN.get() reads through the module, so any name under a declared one counts.
        of_declared = any(owner == known or owner.startswith(f"{known}.") for known in declared)
        return name.startswith("get") and (owner in settings or of_declared)

    applies = {f"{module}.apply" for module in settings} | {n for n, name in functions.items() if name == "apply"}
    for stmt in body:
        # A call inside an ``if`` or a ``try`` doesn't count: it may not run.
        value = stmt.value if isinstance(stmt, ast.Expr | ast.Assign | ast.AnnAssign) else None
        if isinstance(value, ast.Call) and _dotted(value.func) in applies:
            return None
        if any(reads_configuration(node) for node in _run_at_import(stmt)):
            return f"reads its configuration on line {stmt.lineno}, before it calls argus_cortex.settings.apply()"
    return "does not call argus_cortex.settings.apply() at import"


def test_every_engine_applies_cortex_settings_at_import() -> None:
    # CLAUDE.md: each engine calls argus_cortex.settings.apply() at import before reading its configuration.
    for path in _http_engine_servers():
        problem = _settings_apply_problem(path.read_text())
        assert problem is None, f"{path.relative_to(ROOT)} {problem}"


def test_the_settings_scan_accepts_every_way_to_name_the_module() -> None:
    for source in (
        "from argus_cortex import settings\nsettings.apply()",
        "from argus_cortex import settings as suite\nsuite.apply()",
        "import argus_cortex.settings\nargus_cortex.settings.apply()",
        "import argus_cortex.settings as suite\nsuite.apply()",
        "from argus_cortex.settings import apply\napply()",
        "from argus_cortex.settings import apply as load\nload()",
        "from argus_cortex import settings\nloaded = settings.apply()",
        "from argus_cortex import settings\nloaded: object = settings.apply()",
    ):
        assert _settings_apply_problem(source) is None, source
    assert _settings_apply_problem("import os") == "does not import argus_cortex.settings at module top level"
    for source in (
        "from argus_cortex import settings\nother.apply()",
        "import argus_cortex.settings\nargus_cortex.apply()",
        "from argus_cortex import settings\ndef main():\n    settings.apply()",
        "from argus_cortex.settings import get_int\napply()",
        "from argus_cortex.settings import apply\nstarted = apply",
    ):
        assert _settings_apply_problem(source) == "does not call argus_cortex.settings.apply() at import", source


def test_the_settings_scan_refuses_configuration_read_before_apply() -> None:
    head = "import os\nfrom argus_cortex import settings\nfrom declared import API_TOKEN\n"
    for read in (
        'PORT = os.getenv("PORT")',
        'PORT = os.environ["PORT"]',
        'PORT = settings.get_int("PORT", 1)',
        "TOKEN = API_TOKEN.get()",
        'def f(port=os.getenv("PORT")): ...',
        'class C:\n    port = os.getenv("PORT")',
    ):
        problem = _settings_apply_problem(f"{head}{read}\nsettings.apply()")
        assert problem and "on line" in problem, read
        assert _settings_apply_problem(f"{head}settings.apply()\n{read}") is None, read
    for imported, read in (
        ("import declared", "TOKEN = declared.API_TOKEN.get()"),
        ("import declared", "TOKEN = declared.SETTINGS.get('API_TOKEN')"),
        ("import declared as own", "TOKEN = own.API_TOKEN.get()"),
        ("from argus_cortex.settings import get_int", 'PORT = get_int("PORT", 1)'),
        ("from argus_cortex.settings import get_int as number", 'PORT = number("PORT", 1)'),
    ):
        problem = _settings_apply_problem(f"{head}{imported}\n{read}\nsettings.apply()")
        assert problem and "on line 5" in problem, read
        assert _settings_apply_problem(f"{head}{imported}\nsettings.apply()\n{read}") is None, read
    # A function's body runs when it is called, not at import.
    assert _settings_apply_problem(f'{head}def port():\n    return os.getenv("PORT")\nsettings.apply()') is None
