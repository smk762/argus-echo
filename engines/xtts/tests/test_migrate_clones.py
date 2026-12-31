"""migrate_clones.py with real torch: stored pickles become prompt.safetensors, and nothing is lost when one can't."""

import datetime
import io
import json

import migrate_clones
import pytest
import safetensors.numpy
import torch
import xtts_server as xs
from botocore.exceptions import ClientError

GPT, SPK = torch.randn(1, 32, 1024), torch.randn(1, 512, 1)
KEY = "voice_clones/old/prompt.pt"  # also the voice_clone_id clients hold
TRUSTED = "--storage-is-trusted"  # a real run refuses to unpickle without it


_PAYLOAD_RAN: list[str] = []


def _payload(marker: str) -> str:
    # Pickle records os.system as posix.system, so patching os.system could never see the payload run.
    _PAYLOAD_RAN.append(marker)
    return marker


class _Evil:
    def __reduce__(self):
        return (_payload, ("pwned",))


def _pickled(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(
        obj, buf
    )  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch -- writes the test's inputs, the attack payload among them
    return buf.getvalue()


class _S3:
    def __init__(self, objects):
        self.objects, self.refuse_delete = objects, False
        self.modified = {key: self._now(0) for key in objects}

    def _now(self, second):
        return datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC) + datetime.timedelta(seconds=second)

    def _get(self, key):
        if key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        return self.objects[key]

    def head_object(self, Bucket, Key):
        self._get(Key)
        return {"LastModified": self.modified[Key]}

    def download_fileobj(self, Bucket, Key, buf):
        buf.write(self._get(Key))

    def put_object(self, Bucket, Key, Body, ContentType=None):
        self.objects[Key] = Body
        self.modified[Key] = self._now(len(self.modified))

    def get_paginator(self, name):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k} for k in sorted(self.objects) if k.startswith(Prefix)]}
        yield {}  # an empty page has no Contents

    def delete_objects(self, Bucket, Delete):
        if self.refuse_delete:
            return {"Errors": [{"Key": Delete["Objects"][0]["Key"], "Code": "AccessDenied"}]}
        for obj in Delete["Objects"]:
            self.objects.pop(obj["Key"], None)
        return {"Deleted": Delete["Objects"]}


@pytest.fixture
def s3(monkeypatch):
    fake = _S3(
        {
            KEY: _pickled({"gpt_cond_latent": GPT, "speaker_embedding": SPK}),
            "voice_clones/old/meta.json": json.dumps({"companion_id": "old", "owner": "argus-mask"}).encode(),
        }
    )
    monkeypatch.setattr(xs, "_get_s3_client", lambda: fake)
    monkeypatch.setattr(xs, "_clone_cache", xs.OrderedDict())
    return fake


def test_a_migrated_clone_loads_and_keeps_its_id_and_owner(s3):
    with pytest.raises(xs.CloneNotMigratedError):
        xs._load_clone_for(KEY, "argus-mask")
    meta = s3.objects["voice_clones/old/meta.json"]
    assert migrate_clones.main([TRUSTED]) == 0
    assert set(s3.objects) == {"voice_clones/old/meta.json", "voice_clones/old/prompt.safetensors"}
    assert s3.objects["voice_clones/old/meta.json"] == meta
    prompt = xs._load_clone_for(KEY, "argus-mask")
    assert torch.equal(prompt["gpt_cond_latent"], GPT) and torch.equal(prompt["speaker_embedding"], SPK)
    assert migrate_clones.main([TRUSTED]) == 0  # again: nothing to do


def test_dry_run_changes_nothing_and_keep_leaves_the_pickle(s3, capsys):
    before = dict(s3.objects)
    assert migrate_clones.main(["--dry-run"]) == 0
    assert s3.objects == before
    assert "pickle would be deleted" in capsys.readouterr().out
    assert migrate_clones.main(["--keep", TRUSTED]) == 0
    assert set(s3.objects) == {*before, "voice_clones/old/prompt.safetensors"}


def _no_unpickling(*args, **kwargs):
    raise AssertionError("unpickled a clone")


def test_a_dry_run_never_opens_a_pickle(s3, monkeypatch, capsys):
    monkeypatch.setattr(torch, "load", _no_unpickling)
    assert migrate_clones.main(["--dry-run"]) == 0
    assert "not opened, so it may still fail" in capsys.readouterr().out


@pytest.mark.parametrize("args", [[], ["--keep"]])
def test_a_real_run_needs_the_storage_to_be_called_trusted(s3, monkeypatch, capsys, args):
    monkeypatch.setattr(torch, "load", _no_unpickling)
    before = dict(s3.objects)
    with pytest.raises(SystemExit) as stop:
        migrate_clones.main(args)
    assert stop.value.code == 2 and "--storage-is-trusted" in capsys.readouterr().err
    assert s3.objects == before


def test_a_clone_made_again_since_is_not_overwritten_by_its_old_pickle(s3):
    newer = xs._prompt_to_safetensors({"gpt_cond_latent": GPT * 2, "speaker_embedding": SPK})
    s3.put_object(None, "voice_clones/old/prompt.safetensors", newer)
    assert migrate_clones.main([TRUSTED]) == 0
    assert s3.objects["voice_clones/old/prompt.safetensors"] == newer
    assert KEY not in s3.objects


def test_a_clone_made_again_by_an_older_version_replaces_the_kept_copy(s3):
    # --keep, back to an older version, the clone made again there, then the upgrade a second time.
    assert migrate_clones.main(["--keep", TRUSTED]) == 0
    s3.put_object(None, KEY, _pickled({"gpt_cond_latent": GPT * 2, "speaker_embedding": SPK}))
    assert migrate_clones.main([TRUSTED]) == 0
    assert torch.equal(xs._load_clone_for(KEY, "argus-mask")["gpt_cond_latent"], GPT * 2)
    assert KEY not in s3.objects


def test_a_run_says_where_it_looked_and_how_many_it_found(s3, capsys):
    s3.objects.clear()
    assert migrate_clones.main([TRUSTED]) == 0
    assert f"0 stored pickle(s) in bucket {xs.S3_BUCKET_NAME} at " in capsys.readouterr().out


@pytest.mark.parametrize(
    "stored",
    [
        {"gpt_cond_latent": _Evil(), "speaker_embedding": SPK},
        [GPT, SPK],
        {"gpt_cond_latent": GPT},
        {"gpt_cond_latent": GPT, "speaker_embedding": "nope"},
        {"gpt_cond_latent": GPT.long(), "speaker_embedding": SPK},
        {"gpt_cond_latent": GPT[:, :, :8], "speaker_embedding": SPK},
        {"gpt_cond_latent": GPT * float("nan"), "speaker_embedding": SPK},
    ],
)
def test_what_cannot_be_converted_is_left_and_fails_the_run(s3, stored):
    _PAYLOAD_RAN.clear()
    bad = "voice_clones/bad/prompt.pt"
    blob = _pickled(stored)
    s3.put_object(None, bad, blob)
    assert migrate_clones.main([TRUSTED]) == 1
    assert _PAYLOAD_RAN == []
    assert s3.objects[bad] == blob and "voice_clones/bad/prompt.safetensors" not in s3.objects
    assert KEY not in s3.objects  # one failure doesn't stop the rest


def test_a_refused_delete_is_reported_and_finished_by_the_next_run(s3, capsys):
    s3.refuse_delete = True
    assert migrate_clones.main([TRUSTED]) == 1
    assert "AccessDenied" in capsys.readouterr().err
    s3.refuse_delete = False
    assert migrate_clones.main([TRUSTED]) == 0
    assert KEY not in s3.objects


def test_the_pickle_stays_when_the_copy_does_not_read_back(s3, monkeypatch):
    real = xs._read_s3_bytes
    monkeypatch.setattr(
        xs, "_read_s3_bytes", lambda key: b"short" if key.endswith(".safetensors") and real(key) else real(key)
    )
    assert migrate_clones.main([TRUSTED]) == 1
    assert KEY in s3.objects
    assert "voice_clones/old/prompt.safetensors" not in s3.objects


def test_readback_failure_restores_preexisting_unusable_target(s3, monkeypatch):
    s3.put_object(None, "voice_clones/old/prompt.safetensors", b"corrupt-preexisting")
    real = xs._read_s3_bytes
    reads = 0

    def flaky_read(key):
        nonlocal reads
        if key.endswith(".safetensors"):
            reads += 1
            if reads == 2:
                return b"short"
        return real(key)

    monkeypatch.setattr(xs, "_read_s3_bytes", flaky_read)
    assert migrate_clones.main([TRUSTED]) == 1
    assert KEY in s3.objects
    assert s3.objects["voice_clones/old/prompt.safetensors"] == b"corrupt-preexisting"


def test_an_unloadable_prompt_object_is_rebuilt_from_the_pickle(s3):
    # A failed earlier write or corrupted object with a newer timestamp must not block recovery from the pickle.
    s3.put_object(None, "voice_clones/old/prompt.safetensors", b"corrupt-safetensors")
    assert migrate_clones.main([TRUSTED]) == 0
    assert KEY not in s3.objects
    prompt = xs._load_clone_for(KEY, "argus-mask")
    assert torch.equal(prompt["gpt_cond_latent"], GPT) and torch.equal(prompt["speaker_embedding"], SPK)


@pytest.mark.parametrize("fails", ["the server", "the parser"])
def test_a_failure_that_is_not_the_files_leaves_both(s3, monkeypatch, capsys, fails):
    # The stored clone is good and the newer of the two: taking it for corrupt would replace it with the old pickle.
    target = "voice_clones/old/prompt.safetensors"
    s3.put_object(None, target, xs._prompt_to_safetensors({"gpt_cond_latent": GPT * 0.5, "speaker_embedding": SPK}))
    before = dict(s3.objects)
    owner, name = (xs, "_prompt_from_safetensors") if fails == "the server" else (safetensors.numpy, "load")
    real, calls = getattr(owner, name), []

    def fails_once(data):  # as when memory is short for a moment
        calls.append(data)
        if len(calls) == 1:
            raise MemoryError("out of memory")
        return real(data)

    monkeypatch.setattr(owner, name, fails_once)
    assert migrate_clones.main([TRUSTED]) == 1
    assert "out of memory" in capsys.readouterr().err
    assert s3.objects == before


def test_a_dry_run_says_which_of_two_files_it_would_keep_and_their_dates(s3, capsys):
    assert migrate_clones.main(["--keep", TRUSTED]) == 0
    capsys.readouterr()
    assert migrate_clones.main(["--dry-run"]) == 0
    line = capsys.readouterr().out.splitlines()[-1]
    dates = [s3.modified[k].isoformat(timespec="seconds") for k in (KEY, "voice_clones/old/prompt.safetensors")]
    assert f"prompt.safetensors is the clone by its date (prompt.pt {dates[0]}, prompt.safetensors {dates[1]})" in line


def test_an_older_clone_is_not_put_back_over_a_newer_pickle(s3, monkeypatch):
    # Put back, it would be the newer file, and the next run would keep it and delete the pickle.
    target = "voice_clones/old/prompt.safetensors"
    assert migrate_clones.main(["--keep", TRUSTED]) == 0
    s3.modified[KEY] = s3._now(100)
    real = migrate_clones.write
    monkeypatch.setattr(migrate_clones, "write", lambda key, data: real(key, data + b"x"))
    assert migrate_clones.main([TRUSTED]) == 1
    assert KEY in s3.objects and target not in s3.objects


def test_a_bad_copy_that_cannot_be_removed_is_reported(s3, monkeypatch, capsys):
    def denied(key):
        raise RuntimeError("denied")

    real = migrate_clones.write
    monkeypatch.setattr(migrate_clones, "write", lambda key, data: real(key, data + b"x"))
    monkeypatch.setattr(migrate_clones, "delete", denied)
    assert migrate_clones.main([TRUSTED]) == 1
    assert "prompt.safetensors did not read back as written and could not be removed" in capsys.readouterr().err
    assert KEY in s3.objects


@pytest.mark.parametrize("args", [["--dry-run"], [TRUSTED]])
def test_two_files_with_the_same_date_are_both_left(s3, capsys, args):
    # A copy or a restore can give both one date. Picking either could delete the clone.
    assert migrate_clones.main(["--keep", TRUSTED]) == 0
    s3.modified["voice_clones/old/prompt.safetensors"] = s3.modified[KEY]
    before = dict(s3.objects)
    assert migrate_clones.main(args) == 1
    assert "same date" in capsys.readouterr().err
    assert s3.objects == before
