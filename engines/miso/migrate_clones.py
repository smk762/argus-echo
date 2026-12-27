"""One-time: convert this engine's stored clones from ``prompt.pt`` (a pickle) to ``prompt.safetensors``.

    docker compose --profile miso run --rm miso /app/.venv/bin/python migrate_clones.py --dry-run
    docker compose --profile miso run --rm miso /app/.venv/bin/python migrate_clones.py --storage-is-trusted [--keep]

Stop the engine first: this takes none of its locks. For each ``voice_clones/<id>/prompt.pt`` it writes
``prompt.safetensors``, reads that back, and only then deletes the pickle. ``--dry-run`` changes nothing; ``--keep``
leaves the pickles, for going back to an older version. A clone it can't convert is reported and left as it was, and
the exit status is 1. Running it again is safe. Where both files exist, the one written last is the clone: a pickle is
the newer one after ``--keep``, a return to an older version, and the clone being made again there.

This is the only place that unpickles a clone. ``weights_only=True`` narrows what a pickle can do but has known
bypasses (ADR 0012), so run it only on storage that nobody but this engine could write to, and say so with
``--storage-is-trusted``: it refuses to convert without it. Otherwise delete the clones and make them again.
``--dry-run`` opens no pickle, so it needs no flag and can't say whether a clone will convert.
"""

import argparse
import io
import os
import sys

import miso_server as server


def list_keys() -> list[str]:
    return server._storage.list_keys("voice_clones/")


def read(key: str) -> bytes | None:
    return server._storage.get(key) if server._storage.exists(key) else None


def write(key: str, data: bytes) -> None:
    server._storage.put(key, data, "application/octet-stream")


def delete(key: str) -> None:
    server._storage.delete(key)


def modified(key: str) -> float:
    """When storage last wrote this object."""
    store = server._storage
    if isinstance(store, server.LocalStorage):
        return os.path.getmtime(store._path(key))
    return store.client.head_object(Bucket=store.bucket, Key=key)["LastModified"].timestamp()


def where() -> str:
    store = server._storage
    if isinstance(store, server.LocalStorage):
        return store.root
    return f"bucket {store.bucket} at {store.endpoint}"


def load_pickle(data: bytes) -> dict:
    """A stored Miso clone: ``{"ref_audio": Tensor, "ref_text": str, "speaker": int, ...}``."""
    import torch

    prompt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not (isinstance(prompt, dict) and torch.is_tensor(prompt.get("ref_audio"))):
        raise ValueError("not a Miso clone (no ref_audio tensor)")
    if not (isinstance(prompt.get("ref_text", ""), str) and isinstance(prompt.get("speaker", 0), int)):
        raise ValueError("a malformed Miso clone (ref_text or speaker)")
    return prompt


def migrate(*, dry_run: bool = False, keep: bool = False) -> int:
    """Convert every stored pickle; returns how many could not be converted."""
    failed = 0
    keys = sorted(k for k in list_keys() if server._CLONE_KEY_RE.fullmatch(k))
    print(f"{len(keys)} stored pickle(s) in {where()}")
    for key in keys:
        target = server._prompt_object(key)
        try:
            data = read(target)
            converted = data is None or modified(key) > modified(target)
            if converted and not dry_run:  # a dry run never opens a pickle
                data = server._prompt_to_safetensors(load_pickle(read(key)))
            if not (converted and dry_run):
                server._prompt_from_safetensors(data)  # what the server will do with it; raises if it can't use it
            if not dry_run:
                if converted:
                    write(target, data)
                    if read(target) != data:
                        raise RuntimeError(f"{target} did not read back as written")
                if not keep:
                    delete(key)
        except Exception as exc:
            failed += 1
            print(f"FAILED {key}: {exc}", file=sys.stderr)
            continue
        state = "already converted" if not converted else "not opened, so it may still fail" if dry_run else "converted"
        pickle = "kept" if keep else "would be deleted" if dry_run else "deleted"
        print(
            f"{'would migrate' if dry_run else 'migrated'} {key}: "
            f"{state}, pickle {pickle}"
        )
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert stored clones from prompt.pt to prompt.safetensors.")
    parser.add_argument("--dry-run", action="store_true", help="say what would change; write and delete nothing")
    parser.add_argument("--keep", action="store_true", help="leave each prompt.pt in place")
    parser.add_argument(
        "--storage-is-trusted",
        action="store_true",
        help="nobody but this engine could have written to its clone storage; needed to convert, which unpickles",
    )
    args = parser.parse_args(argv)
    if not (args.dry_run or args.storage_is_trusted):
        parser.error(
            "converting unpickles each prompt.pt, which can run code someone else put there. If nobody but this engine "
            "could have written to its clone storage, pass --storage-is-trusted. If you aren't sure, delete the clones "
            "and make them again (docs/voice-cloning.md#migrate-stored-clones)"
        )
    return 1 if migrate(dry_run=args.dry_run, keep=args.keep) else 0


if __name__ == "__main__":
    sys.exit(main())
