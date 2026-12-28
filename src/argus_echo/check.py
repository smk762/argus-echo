"""Check a running engine against the argus-echo contracts it advertises.

``/health`` names the engine's capabilities (``tts``, ``stt``), and only the matching checks run. One that names none is
checked as ``tts``: a fallback for older and third-party engines, reported as one. Read-only by default: ``/health``, ``/speakers`` and ``/clones`` load nothing. ``speak`` also
streams one utterance and ``transcribe`` posts one clip, and either loads the model if it is not loaded (that can
take minutes for Miso 8B).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import httpx
from argus_cortex.gpu_wire import ResidentHealth
from argus_cortex.net import PLAIN_HTTP_KEY_HOSTS_VAR, plaintext_credential_host
from argus_cortex.service import ServiceHealth
from pydantic import ValidationError

from argus_echo.contract import (
    DEFAULT_CAPABILITIES,
    EngineSupport,
    ImageIdentity,
    StreamFormat,
    SynthesiseRequest,
    Weights,
    stream_identity,
    stream_watermark,
    weights_fingerprint,
)
from argus_echo.contract.stt import TRANSCRIBE_PATH, Transcription

#: The clip ``check --transcribe`` sends by default: President Kennedy's 1961 inaugural address (11 s, public domain
#: as a work of the US federal government), 16 kHz mono FLAC.
BUNDLED_CLIP = "jfk.flac"
BUNDLED_CLIP_WORDS = ("ask", "country")


@dataclass
class Finding:
    name: str
    ok: bool
    detail: str


@dataclass
class Report:
    url: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(f.ok for f in self.findings)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.findings.append(Finding(name, ok, detail))


def _get_json(client: httpx.Client, report: Report, path: str) -> object | None:
    try:
        r = client.get(path)
    except httpx.HTTPError as exc:
        report.add(f"GET {path}", False, f"request failed: {exc}")
        return None
    if r.status_code != 200:
        report.add(f"GET {path}", False, f"HTTP {r.status_code}: {r.text[:200]}")
        return None
    try:
        return r.json()
    except ValueError:
        report.add(f"GET {path}", False, "body is not JSON")
        return None


def _named_capabilities(health: dict) -> tuple[tuple[str, ...], str]:
    """The capabilities *health* names, or ``DEFAULT_CAPABILITIES`` and why ``check`` fell back to them."""
    if "capabilities" not in health:
        return DEFAULT_CAPABILITIES, "/health has no `capabilities`"
    named = health["capabilities"]
    if not isinstance(named, list) or not all(isinstance(c, str) for c in named):
        return DEFAULT_CAPABILITIES, "/health `capabilities` is not a list of strings"
    if not named:
        return DEFAULT_CAPABILITIES, "/health `capabilities` is empty"
    return tuple(named), ""


def check(
    url: str,
    *,
    speak: str | None = None,
    speaker: str | None = None,
    timeout: float = 30.0,
    speak_timeout: float = 600.0,
    transcribe: bool | str | Path = False,
    token: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Report:
    """Run the checks against the engine at *url* and return what each found.

    *transcribe* posts a clip to an ``stt`` engine: ``True`` for the bundled one, or a path to a WAV or FLAC file.
    *token* is sent as the bearer token of the *speak* request only, for an engine whose synthesis needs one (Grok).
    """
    url = url.rstrip("/")
    report = Report(url)
    with httpx.Client(base_url=url, timeout=timeout, transport=transport) as client:
        loaded = False
        capabilities: tuple[str, ...] = DEFAULT_CAPABILITIES
        fallback = "/health could not be read"
        body = _get_json(client, report, "/health")
        if body is not None:
            try:
                health = ResidentHealth.model_validate(body)
            except ValidationError as exc:
                report.add("GET /health", False, f"not argus-cortex ResidentHealth: {exc.errors()[0]['msg']}")
            else:
                extra = body if isinstance(body, dict) else {}
                engine = extra.get("engine") or "?"
                loaded = health.model_state in ("gpu", "cpu")
                capabilities, fallback = _named_capabilities(extra)
                report.add(
                    "GET /health",
                    True,
                    f"engine={engine} model={extra.get('model')} model_state={health.model_state} busy={health.busy} "
                    f"capabilities={'none named' if fallback else ','.join(capabilities)}",
                )
                _check_service(report, extra)
                _check_support(report, extra)
                _check_identity(report, extra)

        if fallback:
            served = ",".join(capabilities)
            report.add(
                "capabilities", True, f"fallback: {fallback}, so checking it as {served}, which it may not serve"
            )
        if "tts" in capabilities:
            _check_tts(
                client, report, loaded=loaded, speak=speak, speaker=speaker, speak_timeout=speak_timeout, token=token
            )
        if "stt" in capabilities:
            if transcribe:
                clip = None if transcribe is True else Path(transcribe)
                _check_transcribe(client, report, clip, speak_timeout)
            else:
                report.add(f"POST {TRANSCRIBE_PATH}", True, "skipped: transcribing loads the model (--transcribe)")
    return report


def _check_service(report: Report, health: dict) -> None:
    """Report who the engine says it is when ``/health`` is also argus-cortex's ``ServiceHealth`` (engines since
    argus-cortex 0.16; it carries ``service_version``). An older engine sends none of it and is not failed for that."""
    if "service_version" not in health:
        return
    try:
        service = ServiceHealth.model_validate(health)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"]) or "body"
        report.add("service", False, f"not argus-cortex ServiceHealth: {where}: {error['msg']}")
        return
    failed = sorted(name for name, result in service.checks.items() if not result.ok and result.required)
    detail = f"{service.service} {service.version} status={service.status} peer={service.peer or 'unset'}"
    if failed:
        detail += f"; failed checks: {', '.join(failed)}"
    report.add("service", True, detail)


def _check_support(report: Report, health: dict) -> None:
    """Report the languages and honoured request fields ``/health`` lists (:class:`EngineSupport`). An engine from
    before they were added sends neither and is not failed for that. A list that isn't strings, an empty string, an
    explicit null for a field the engine did send, or no languages at all fails."""
    if "languages" not in health and "honoured_fields" not in health:
        return
    try:
        support = EngineSupport.model_validate(health)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"]) or "body"
        report.add("support", False, f"malformed {where}: {error['msg']}")
        return
    parts, ok = [], True
    for name, values in (("languages", support.languages), ("honoured_fields", support.honoured_fields)):
        if values is None:
            if name in health:  # the key is there but explicitly null, so nothing was named: that fails
                ok = False
                parts.append(f"{name} is null")
            continue
        if (name == "languages" and not values) or not all(v.strip() for v in values):
            ok = False
            parts.append(f"{name} is empty or names an empty value")
        else:
            parts.append(f"{name}={','.join(values)}")
    report.add("support", ok, "; ".join(parts) or "neither languages nor honoured_fields was named")


def _check_identity(report: Report, health: dict) -> None:
    """Report the image identity and the loaded weights from ``/health`` when the engine sends them. Read-only: it
    never loads a checkpoint (``POST /admin/load``) to have something to report."""
    if "image" in health:
        try:
            image = ImageIdentity.model_validate(health["image"])
        except ValidationError as exc:
            report.add("image", False, f"malformed `image`: {exc.errors()[0]['msg']}")
        else:
            detail = f"version={image.version or 'unset'} revision={image.revision or 'unset'}"
            if image.runtime:
                detail += "; " + " ".join(f"{k}={v or 'none'}" for k, v in image.runtime.items())
            report.add("image", True, detail)
    if "weights" in health:
        try:
            weights = Weights.model_validate(health["weights"])
        except ValidationError as exc:
            report.add("weights", False, f"malformed `weights`: {exc.errors()[0]['msg']}")
            return
        name = f"checkpoint={weights.checkpoint}" if weights.checkpoint else "stock"
        if weights.files is None:
            report.add("weights", True, f"{name}; not loaded since selected, so no hashes yet")
        else:
            hashes = ", ".join(f"{f.name} sha256:{f.sha256}" for f in weights.files)
            detail = f"{name}; {len(weights.files)} file(s): {hashes}"
            ok = True
            if weights.fingerprint is not None:
                detail += f"; fingerprint {weights.fingerprint}"
                if weights.fingerprint != weights_fingerprint(weights.files):
                    ok, detail = False, f"{detail} does not match its files (docs/api.md, Weights fingerprint)"
            for slot, model in sorted((weights.models or {}).items()):
                origin = f"checkpoint={model.checkpoint}" if model.checkpoint else "stock"
                detail += f"; {slot}: {origin} fingerprint {model.fingerprint}"
                if model.fingerprint is not None and model.fingerprint != weights_fingerprint(weights.files, slot):
                    ok, detail = False, f"{detail} does not match its {slot}/ files"
            report.add("weights", ok, detail)


def _check_tts(
    client: httpx.Client,
    report: Report,
    *,
    loaded: bool,
    speak: str | None,
    speaker: str | None,
    speak_timeout: float,
    token: str | None = None,
) -> None:
    # On XTTS and Qwen, /speakers takes a model lease, so it would load an unloaded model.
    if loaded or speak:
        speakers = _get_json(client, report, "/speakers")
        if speakers is not None:
            items = speakers.get("speakers") if isinstance(speakers, dict) else None
            if isinstance(items, list):
                report.add("GET /speakers", True, f"{len(items)} speaker(s)")
            else:
                report.add("GET /speakers", False, "no `speakers` list")
    else:
        report.add("GET /speakers", True, "skipped: the model is not loaded, and listing speakers may load it")

    try:
        r = client.get("/clones")
    except httpx.HTTPError as exc:
        report.add("GET /clones", False, f"request failed: {exc}")
    else:
        if r.status_code == 404:
            report.add("GET /clones", True, "not served by this engine (it keeps no clone list)")
        elif r.status_code != 200:
            report.add("GET /clones", False, f"HTTP {r.status_code}: {r.text[:200]}")
        else:
            try:
                items = r.json().get("clones")
            except (ValueError, AttributeError):
                items = None
            if isinstance(items, list):
                report.add("GET /clones", True, f"{len(items)} clone(s)")
            else:
                report.add("GET /clones", False, "no `clones` list")

    if speak:
        _check_stream(client, report, SynthesiseRequest(text=speak, speaker=speaker), speak_timeout, token)


def _check_transcribe(client: httpx.Client, report: Report, clip: Path | None, timeout: float) -> None:
    name = f"POST {TRANSCRIBE_PATH}"
    if clip is None:
        data, filename = files("argus_echo").joinpath("assets", BUNDLED_CLIP).read_bytes(), BUNDLED_CLIP
    else:
        try:
            data, filename = clip.read_bytes(), clip.name
        except OSError as exc:
            report.add(name, False, f"cannot read {clip}: {exc.strerror}")
            return
    start = time.monotonic()
    try:
        r = client.post(TRANSCRIBE_PATH, files={"audio": (filename, data)}, timeout=timeout)
    except httpx.HTTPError as exc:
        report.add(name, False, f"request failed: {exc}")
        return
    total = time.monotonic() - start
    if r.status_code != 200:
        report.add(name, False, f"HTTP {r.status_code}: {r.text[:200]}")
        return
    try:
        result = Transcription.model_validate(r.json())
    except (ValueError, ValidationError) as exc:
        report.add(name, False, f"not an stt Transcription: {str(exc)[:200]}")
        return
    if not result.text.strip():
        report.add(name, False, "empty transcript")
        return
    if clip is None and not all(w in result.text.lower() for w in BUNDLED_CLIP_WORDS):
        report.add(name, False, f"transcript does not match the bundled clip: {result.text[:120]!r}")
        return
    report.add(
        name,
        True,
        f"{result.duration:.1f} s of {result.language} in {total:.2f} s ({len(result.segments)} segment(s)): "
        f"{result.text[:80]!r}",
    )


def _check_stream(
    client: httpx.Client, report: Report, req: SynthesiseRequest, timeout: float, token: str | None = None
) -> None:
    name = "POST /synthesise/stream"
    if token and (host := plaintext_credential_host(str(client.base_url))):
        # The suite's rule for every token (argus-cortex): never in cleartext to a host nobody allowed.
        report.add(
            name,
            False,
            f"not sending the token to {host} over plain http: use https, or list the host in {PLAIN_HTTP_KEY_HOSTS_VAR}",
        )
        return
    payload = req.model_dump(exclude_none=True)
    start = time.monotonic()
    first: float | None = None
    n_bytes = 0
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with client.stream("POST", "/synthesise/stream", json=payload, timeout=timeout, headers=headers) as r:
            if r.status_code != 200:
                r.read()
                hint = (
                    " (this engine's synthesis needs a consumer token: --token)"
                    if r.status_code == 401 and not token
                    else ""
                )
                report.add(name, False, f"HTTP {r.status_code}: {r.text[:200]}{hint}")
                return
            try:
                fmt = StreamFormat.from_headers(r.headers)
                identity = stream_identity(r.headers)
                watermark = stream_watermark(r.headers)
                width = fmt.sample_width
            except (ValueError, KeyError) as exc:
                report.add(name, False, f"bad stream headers: {exc}")
                return
            for chunk in r.iter_bytes():
                if chunk and first is None:
                    first = time.monotonic() - start
                n_bytes += len(chunk)
    except httpx.HTTPError as exc:
        report.add(name, False, f"request failed: {exc}")
        return
    total = time.monotonic() - start
    if n_bytes == 0:
        report.add(name, False, "no audio")
        return
    if n_bytes % (width * fmt.channels):
        report.add(name, False, f"{n_bytes} bytes is not a whole number of {fmt.audio_format} frames")
        return
    audio_s = fmt.seconds(n_bytes)
    weights = ""
    if identity["weights_fingerprint"]:
        model = f"{identity['model']} " if identity["model"] and identity["model"] != identity["checkpoint"] else ""
        weights = f"; {model}{identity['checkpoint'] or 'stock'} weights {identity['weights_fingerprint']}"
    report.add(
        name,
        True,
        f"{audio_s:.2f} s of {fmt.audio_format} {fmt.sample_rate} Hz x{fmt.channels}; "
        f"first byte {first:.2f} s, total {total:.2f} s (RTF {total / audio_s:.2f}); watermark {watermark}"
        f"{'; unverified' if watermark == 'unknown' else ''}{weights}",
    )
