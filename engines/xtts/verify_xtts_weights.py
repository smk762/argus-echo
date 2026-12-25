"""Fail unless baked XTTS-v2 files match the SHA-256 manifest committed beside the Dockerfile.

The image build downloads the weights, then runs this. A mismatch fails the build, so a
changed or replaced upstream artifact is not baked in.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from argus_cortex.hashing import sha256_file

REQUIRED = ("config.json", "model.pth", "vocab.json", "speakers_xtts.pth")


def parse_manifest(text: str) -> dict[str, str]:
    """``name -> sha256`` from ``<64 hex> <filename>`` lines. Comments and blanks are ignored."""
    pinned: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64 or any(c not in "0123456789abcdefABCDEF" for c in parts[0]):
            raise ValueError(f"manifest line {lineno} is not '<sha256> <filename>': {raw!r}")
        digest, name = parts[0].lower(), parts[1]
        if name != Path(name).name or name.startswith("."):
            raise ValueError(f"manifest line {lineno} names a path, not a file: {name}")
        if name in pinned:
            raise ValueError(f"manifest line {lineno} repeats {name}")
        pinned[name] = digest
    missing = [name for name in REQUIRED if name not in pinned]
    if missing:
        raise ValueError(f"manifest does not pin {missing}")
    return pinned


def verify(root: Path, pinned: dict[str, str]) -> list[str]:
    """Errors for files under *root* whose bytes are not the pinned digest. Empty means they match.

    A pin set that leaves out a required file checks too little to mean "match", so it is an error here as it is
    in parse_manifest: a caller that builds *pinned* some other way can't get an empty answer from an empty pin."""
    missing = [name for name in REQUIRED if name not in pinned]
    if missing:
        return [f"{name}: not pinned" for name in missing]
    errors = []
    for name, digest in sorted(pinned.items()):
        matches = [path for path in root.rglob(name) if path.is_file()]
        if not matches:
            errors.append(f"{name}: not found under {root}")
            continue
        if len(matches) > 1:
            errors.append(f"{name}: found {len(matches)} times under {root}")
            continue
        actual = sha256_file(matches[0])
        expected = digest.strip().lower()
        if actual.strip().lower() != expected:
            errors.append(f"{name}: sha256 {actual} != pinned {expected}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        pinned = parse_manifest(args.manifest.read_text())
    except (OSError, ValueError) as exc:
        print(f"xtts weight pin: {exc}", file=sys.stderr)
        return 1
    if not args.root.is_dir():
        print(f"xtts weight pin: {args.root} is not a directory", file=sys.stderr)
        return 1
    errors = verify(args.root, pinned)
    if errors:
        print("xtts weight pin mismatch:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
