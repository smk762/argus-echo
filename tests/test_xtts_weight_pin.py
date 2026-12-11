"""The XTTS image must bake one revision of the weights and check their SHA-256s."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ROOT / "engines"
WEIGHTS = ("config.json", "model.pth", "vocab.json", "speakers_xtts.pth")


def _instructions(dockerfile: str) -> list[str]:
    joined = re.sub(r"\s*\\\n\s*", " ", dockerfile)
    return [line.strip() for line in joined.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _verifier():
    path = ENGINES / "xtts" / "verify_xtts_weights.py"
    spec = importlib.util.spec_from_file_location("verify_xtts_weights", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discover_xtts_weight_digests() -> None:
    """Temporary: print the commit and content SHA-256s so the pin can be recorded. Always fails."""

    def get(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "argus-echo-pin"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()

    meta = json.loads(get("https://huggingface.co/api/models/coqui/XTTS-v2"))
    revision = meta["sha"]
    entries = json.loads(get(f"https://huggingface.co/api/models/coqui/XTTS-v2/tree/{revision}?recursive=1"))
    by_name = {entry["path"]: entry for entry in entries if entry.get("type") == "file"}
    lines = [f"revision={revision}", f"gated={meta.get('gated')!r}"]
    for name in WEIGHTS:
        entry = by_name.get(name)
        if entry is None:
            lines.append(f"MISSING {name} paths={sorted(by_name)}")
            continue
        oid = str((entry.get("lfs") or {}).get("oid") or "")
        if oid.startswith("sha256:"):
            lines.append(f"{oid.split(':', 1)[1]}  {name}")
        else:
            blob = get(f"https://huggingface.co/coqui/XTTS-v2/resolve/{revision}/{name}")
            lines.append(f"{hashlib.sha256(blob).hexdigest()}  {name}")
    raise AssertionError("\n".join(lines))


def test_xtts_image_pins_baked_weights_by_sha256() -> None:
    # dev fetches tts_models/.../xtts_v2 by name and never checks the bytes. A swapped upstream artifact
    # would be baked in. The image must fetch one commit and check it against the recorded SHA-256s, and the
    # server must load that directory instead of asking the registry again.
    dockerfile = (ENGINES / "xtts" / "Dockerfile").read_text()
    instructions = _instructions(dockerfile)
    revision = re.search(r"^ARG XTTS_HF_REVISION=(?P<rev>[0-9a-f]{40})\s*$", dockerfile, re.M)
    assert revision, "XTTS_HF_REVISION is not a 40-character commit pin"
    assert not re.fullmatch(r"0{40}", revision.group("rev"))
    bakes = [line for line in instructions if line.startswith("RUN") and "snapshot_download" in line]
    assert len(bakes) == 1, bakes
    assert "revision=" in bakes[0] and "XTTS_HF_REVISION" in bakes[0]
    assert "verify_xtts_weights.py" in bakes[0] and "xtts_v2.sha256" in bakes[0]
    assert "XTTS_WEIGHTS_DIR" in bakes[0]
    pinned = _verifier().parse_manifest((ENGINES / "xtts" / "xtts_v2.sha256").read_text())
    assert set(pinned) >= set(WEIGHTS)
    assert all(not re.fullmatch(r"0{64}", digest) for digest in pinned.values())
    stock = (ENGINES / "xtts" / "xtts_server.py").read_text().split("def _stock_paths", 1)[1].split("\n    def ", 1)[0]
    assert stock.find("XTTS_WEIGHTS_DIR") != -1
    assert stock.find("XTTS_WEIGHTS_DIR") < stock.find("ModelManager")


def test_the_weight_verifier_rejects_a_substituted_file(tmp_path: Path) -> None:
    verifier = _verifier()
    weights = tmp_path / "weights"
    weights.mkdir()
    bodies = {name: f"bytes-of-{name}".encode() for name in WEIGHTS}
    for name, body in bodies.items():
        (weights / name).write_bytes(body)
    manifest = tmp_path / "pin.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(body).hexdigest()}  {name}\n" for name, body in bodies.items()))
    pinned = verifier.parse_manifest(manifest.read_text())
    assert verifier.verify(weights, pinned) == []
    (weights / "model.pth").write_bytes(b"substituted-weights")
    errors = verifier.verify(weights, pinned)
    assert len(errors) == 1 and errors[0].startswith("model.pth:")
    assert verifier.main(["--manifest", str(manifest), "--root", str(weights)]) == 1
