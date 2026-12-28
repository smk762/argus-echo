"""The XTTS image must bake one revision of the weights and check their SHA-256s."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import re
from contextlib import redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ROOT / "engines"
WEIGHTS = ("config.json", "model.pth", "vocab.json", "speakers_xtts.pth")


def _instructions(dockerfile: str) -> list[str]:
    lines = [line for line in dockerfile.replace("\r\n", "\n").splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"\s*\\\n\s*", " ", "\n".join(lines))
    return [line.strip() for line in joined.splitlines() if line.strip()]


def _bake_checks_weights(run: str) -> bool:
    """The bake RUN downloads one revision, then runs the verifier so a mismatch fails the build."""
    download = run.find("snapshot_download")
    verify = run.find("verify_xtts_weights.py")
    if download < 0 or verify < 0 or verify < download:
        return False
    invoked = re.search(r"&&\s*python\s+\S*verify_xtts_weights\.py\b", run)
    if not invoked:
        return False
    # A `||` before the verifier can skip it when the download succeeds; one after it can hide its failure.
    if "||" in run[download:] or ";" in run[invoked.end() :]:
        return False
    return "xtts_v2.sha256" in run and "XTTS_WEIGHTS_DIR" in run


def _verifier():
    path = ENGINES / "xtts" / "verify_xtts_weights.py"
    spec = importlib.util.spec_from_file_location("verify_xtts_weights", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    assert _bake_checks_weights(bakes[0]), bakes[0]
    pinned = _verifier().parse_manifest((ENGINES / "xtts" / "xtts_v2.sha256").read_text())
    assert set(pinned) >= set(WEIGHTS)
    assert all(not re.fullmatch(r"0{64}", digest) for digest in pinned.values())
    stock = (ENGINES / "xtts" / "xtts_server.py").read_text().split("def _stock_paths", 1)[1].split("\n    def ", 1)[0]
    assert stock.find("XTTS_WEIGHTS_DIR") != -1
    assert stock.find("XTTS_WEIGHTS_DIR") < stock.find("ModelManager")


def test_the_weight_pin_check_requires_the_verifier_to_run_and_fail_the_build() -> None:
    good = (
        'RUN python -c "snapshot_download(repo, revision=rev, local_dir=dir)" '
        '&& python /tmp/verify_xtts_weights.py --manifest /tmp/xtts_v2.sha256 --root "${XTTS_WEIGHTS_DIR}"'
    )
    assert _bake_checks_weights(good)
    mentioned = "RUN echo verify_xtts_weights.py xtts_v2.sha256 XTTS_WEIGHTS_DIR && snapshot_download(repo)"
    assert not _bake_checks_weights(mentioned)
    for masked in (
        good + " || true",
        good + " || :",
        good + " || exit 0",
        good + ' || echo "warning"',
        good + " || :;",
        good + "; echo done",
        good + "; cat /dev/null",
    ):
        assert not _bake_checks_weights(masked), masked
    download, verifier = good.split(" && ")
    for skipped in (
        f"{download} || {verifier}",
        f"{download} || (echo retrying && {verifier})",
    ):
        assert not _bake_checks_weights(skipped), skipped
    before = (
        'RUN python /tmp/verify_xtts_weights.py --manifest /tmp/xtts_v2.sha256 --root "${XTTS_WEIGHTS_DIR}" '
        '&& python -c "snapshot_download(repo, revision=rev, local_dir=dir)"'
    )
    assert not _bake_checks_weights(before)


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


def test_a_pin_written_in_uppercase_hex_still_matches(tmp_path: Path) -> None:
    # verify() compared the lowercase digest from sha256_file with the pin as-is, so a correct file
    # was reported as a mismatch whenever the pin was written in another case or with padding.
    verifier = _verifier()
    weights = tmp_path / "weights"
    weights.mkdir()
    bodies = {name: f"bytes-of-{name}".encode() for name in WEIGHTS}
    for name, body in bodies.items():
        (weights / name).write_bytes(body)
    pinned = {name: f"  {hashlib.sha256(body).hexdigest().upper()}  " for name, body in bodies.items()}
    assert verifier.verify(weights, pinned) == []


def test_a_pin_set_without_the_required_files_never_verifies(tmp_path: Path) -> None:
    # verify() answered [] ("match") for an empty pin set: nothing to check, so nothing failed.
    verifier = _verifier()
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in WEIGHTS:
        (weights / name).write_bytes(b"anything")
    assert verifier.verify(weights, {}) == [f"{name}: not pinned" for name in verifier.REQUIRED]
    partial = {"config.json": hashlib.sha256(b"anything").hexdigest()}
    errors = verifier.verify(weights, partial)
    assert errors and all(error.endswith(": not pinned") for error in errors)
    assert "config.json: not pinned" not in errors


def test_conflicting_duplicate_manifest_pins_are_rejected(tmp_path: Path) -> None:
    # A later line for the same filename used to overwrite the earlier pin. Put the
    # conflicting digest first and the matching one last so, without the check, the
    # CLI would accept the file.
    verifier = _verifier()
    weights = tmp_path / "weights"
    weights.mkdir()
    bodies = {name: f"bytes-of-{name}".encode() for name in WEIGHTS}
    for name, body in bodies.items():
        (weights / name).write_bytes(body)
    real = {name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()}
    other = "ab" * 32
    text = f"{other}  model.pth\n" + "".join(f"{real[name]}  {name}\n" for name in WEIGHTS)
    manifest = tmp_path / "pin.sha256"
    manifest.write_text(text)
    captured = io.StringIO()
    with redirect_stderr(captured):
        code = verifier.main(["--manifest", str(manifest), "--root", str(weights)])
    assert code == 1
    assert "repeats model.pth" in captured.getvalue()


def test_the_weight_verifier_normalizes_uppercase_and_whitespace_digests(tmp_path: Path) -> None:
    verifier = _verifier()
    weights = tmp_path / "weights"
    weights.mkdir()
    bodies = {name: f"bytes-of-{name}".encode() for name in WEIGHTS}
    for name, body in bodies.items():
        (weights / name).write_bytes(body)
    upper_padded = {name: f"  {hashlib.sha256(body).hexdigest().upper()}\n" for name, body in bodies.items()}
    assert verifier.verify(weights, upper_padded) == []
    manifest_text = "".join(f"{hashlib.sha256(body).hexdigest().upper()}  {name}\n" for name, body in bodies.items())
    assert verifier.verify(weights, verifier.parse_manifest(manifest_text)) == []
