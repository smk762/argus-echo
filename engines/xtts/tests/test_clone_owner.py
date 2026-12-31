"""An owned clone answers 404 to every other consumer on download, replace and delete; a clone with no recorded owner
stays open to every consumer (smk762/argus-echo#141, docs/api.md#clone-owners). The check runs under the clone's
write lock, so a replace can't overwrite another consumer's clone or take it over."""

import contextlib
import json
import sys
import types

import pytest
import xtts_server as xs
from fastapi.testclient import TestClient
from test_clone_archive import GPT, SPK, _prompt, _zip

MASK, COMPOSER = "mask-token-0123456789abcdef", "composer-token-0123456789abcdef"
TOKENS = f"argus-mask:{MASK},agent-composer:{COMPOSER}"


def test_the_listing_never_names_the_consumer_that_owns_a_clone(env):
    # GET /clones takes no token, and the clone ids it lists are the lookup keys for the gated download, delete,
    # replace and synthesis routes: who owns a clone is behind those, not in the listing.
    _store(env, "alice", "argus-mask")
    r = env.client.get("/clones")
    assert r.status_code == 200, r.text
    (listed,) = r.json()["clones"]
    assert "owner" not in listed
    assert "argus-mask" not in r.text
    assert json.loads(env.s3.objects["voice_clones/alice/meta.json"])["owner"] == "argus-mask"  # stored file intact


class _S3:
    """One bucket, the engine's. A call that names any other bucket fails the test: these tests are about who may
    reach a clone, and a read, listing or delete aimed at the wrong bucket must not pass for the right one."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    @staticmethod
    def _bucket(name):
        assert name == xs.S3_BUCKET_NAME, f"the server used bucket {name!r}, not {xs.S3_BUCKET_NAME!r}"

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError

        self._bucket(Bucket)
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def download_fileobj(self, Bucket, Key, buf):
        from botocore.exceptions import ClientError

        self._bucket(Bucket)
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        buf.write(self.objects[Key])

    def get_paginator(self, name):
        s3 = self

        class P:
            def paginate(self, Bucket, Prefix):
                s3._bucket(Bucket)
                yield {"Contents": [{"Key": k} for k in list(s3.objects) if k.startswith(Prefix)]}

        return P()

    def delete_objects(self, Bucket, Delete):
        self._bucket(Bucket)
        for o in Delete["Objects"]:
            self.objects.pop(o["Key"], None)
        return {"Deleted": list(Delete["Objects"])}


class _Mgr:
    state = xs.ModelState.GPU
    weights = {"checkpoint": None, "files": None}
    active = 0
    _last_used = 0.0

    def identity(self):
        return {"checkpoint": None, "weights_fingerprint": None}

    @contextlib.asynccontextmanager
    async def lease(self, device=None):
        yield "cuda:0"


class _Tensor:
    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def cpu(self):
        return self


@pytest.fixture
def env(monkeypatch, tmp_path):
    s3 = _S3()
    torch = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(xs, "_get_s3_client", lambda: s3)
    monkeypatch.setattr(xs, "_upload_to_s3", lambda data, key, ct="": s3.objects.__setitem__(key, data))
    monkeypatch.setattr(xs, "_to_array", lambda t: getattr(t, "array", t))
    monkeypatch.setattr(xs, "_from_array", lambda a: a)
    monkeypatch.setattr(xs, "_clone_cache", xs.OrderedDict())
    # /clone-voice without a model: preprocessing and the latents are stand-ins.
    monkeypatch.setattr(xs, "_mgr", _Mgr())
    monkeypatch.setattr(xs, "_gpu_fault", None, raising=False)
    monkeypatch.setattr(xs, "_gpu_memory_info", lambda: None)
    monkeypatch.setattr(xs, "PREPROCESS", True)

    def preprocess(raw_path):
        out = tmp_path / f"proc-{len(list(tmp_path.iterdir()))}.wav"
        out.write_bytes(b"")
        return str(out), {"applied": [], "warnings": [], "kept_seconds": 4.0}

    monkeypatch.setattr(xs, "_preprocess_clip", preprocess)
    monkeypatch.setattr(xs, "_conditioning_latents", lambda paths: (_Tensor(GPT), _Tensor(SPK)))
    monkeypatch.setenv("ECHO_CLONE_TOKENS", TOKENS)
    return types.SimpleNamespace(s3=s3, client=TestClient(xs.app, raise_server_exceptions=False))


def _store(env, companion_id, owner):
    env.s3.objects[f"voice_clones/{companion_id}/prompt.safetensors"] = xs._prompt_to_safetensors(
        {"gpt_cond_latent": GPT, "speaker_embedding": SPK}
    )
    meta = {"companion_id": companion_id, "name": companion_id, **({"owner": owner} if owner != "-" else {})}
    env.s3.objects[f"voice_clones/{companion_id}/meta.json"] = json.dumps(meta).encode()


def _auth(token):
    return {"Authorization": f"Bearer {token}"} if token else {}


def _download(env, token, cid="alice"):
    return env.client.get(f"/clones/{cid}/download", headers=_auth(token))


def _delete(env, token, cid="alice"):
    return env.client.delete(f"/clones/{cid}", headers=_auth(token))


def _import(env, token, cid="alice", replace=True):
    data = _zip({"prompt.safetensors": _prompt(), "meta.json": json.dumps({"name": "Imported"})})
    return env.client.post(
        "/clones/import",
        files={"archive": ("a.zip", data, "application/zip")},
        data={"companion_id": cid, "replace": str(replace).lower()},
        headers=_auth(token),
    )


def _clone(env, token, cid="alice"):
    files = [("audio", (f"c{i}.wav", b"x" * 10, "audio/wav")) for i in range(2)]
    return env.client.post("/clone-voice", files=files, data={"companion_id": cid}, headers=_auth(token))


def _meta(env, cid="alice"):
    return json.loads(env.s3.objects[f"voice_clones/{cid}/meta.json"])


def test_another_consumer_gets_404_and_changes_nothing(env):
    _store(env, "alice", "argus-mask")
    before = dict(env.s3.objects)
    assert _download(env, COMPOSER).status_code == 404
    for replace in (True, False):
        assert _import(env, COMPOSER, replace=replace).status_code == 404
    assert _clone(env, COMPOSER).status_code == 404
    assert _delete(env, COMPOSER).status_code == 404
    assert env.s3.objects == before  # not overwritten, not taken over, not deleted
    assert _meta(env)["owner"] == "argus-mask"


def test_the_owner_downloads_replaces_and_deletes(env):
    _store(env, "alice", "argus-mask")
    assert _download(env, MASK).status_code == 200
    r = _import(env, MASK)
    assert r.status_code == 200, r.text
    assert _meta(env)["owner"] == "argus-mask" and _meta(env)["name"] == "Imported"
    r = _clone(env, MASK)
    assert r.status_code == 200, r.text
    assert _meta(env)["owner"] == "argus-mask"
    assert _delete(env, MASK).status_code == 200
    assert not env.s3.objects


@pytest.mark.parametrize("owner", ["-", None])
def test_a_clone_with_no_recorded_owner_stays_open_to_every_consumer(env, owner):
    for cid in ("legacy", "legacy-clone", "legacy-gone"):
        _store(env, cid, owner)
    assert _download(env, COMPOSER, "legacy").status_code == 200
    r = _import(env, COMPOSER, "legacy")
    assert r.status_code == 200, r.text
    assert _meta(env, "legacy")["owner"] == "agent-composer"  # re-created, so now it has an owner
    assert _clone(env, MASK, "legacy-clone").status_code == 200
    assert _meta(env, "legacy-clone")["owner"] == "argus-mask"
    assert _delete(env, MASK, "legacy-gone").status_code == 200


def test_without_tokens_an_owned_clone_stays_closed_and_an_unowned_one_open(env, monkeypatch):
    # ECHO_CLONE_INSECURE names no consumer, so it records no owner and is nobody's owner.
    # raising=False: conftest pops the variable, and this test is the unset state. delenv's default raises KeyError
    # when it was never set.
    monkeypatch.delenv("ECHO_CLONE_TOKENS", raising=False)
    monkeypatch.setenv("ECHO_CLONE_INSECURE", "1")
    _store(env, "alice", "argus-mask")
    _store(env, "bob", "-")
    assert _download(env, None).status_code == 404
    assert _delete(env, None).status_code == 404
    assert _download(env, None, "bob").status_code == 200
    r = _import(env, None, "bob")
    assert r.status_code == 200 and _meta(env, "bob")["owner"] is None
    assert _delete(env, None, "bob").status_code == 200


def test_the_owner_check_runs_under_the_clones_write_lock(env, monkeypatch):
    real, held = xs._owned_by_another, []

    def checked(companion_id, consumer):
        held.append(xs._clone_write_lock(companion_id).locked())
        return real(companion_id, consumer)

    monkeypatch.setattr(xs, "_owned_by_another", checked)
    _store(env, "alice", "argus-mask")
    for call in (_download, _import, _clone, _delete):
        assert call(env, COMPOSER).status_code == 404
    assert held == [True] * 4


@pytest.mark.parametrize("bad_meta", [b"{truncated", b"\xff\xfe", b"[]", b'"str"', b"null"])
def test_corrupt_or_non_object_meta_fails_closed(env, bad_meta):
    _store(env, "alice", "argus-mask")
    env.s3.objects["voice_clones/alice/meta.json"] = bad_meta
    before = dict(env.s3.objects)
    assert _download(env, COMPOSER).status_code == 500
    assert _import(env, COMPOSER, replace=True).status_code == 500
    assert _clone(env, COMPOSER).status_code == 500
    assert _delete(env, COMPOSER).status_code == 500
    assert env.s3.objects == before


# ── synthesis in an owned clone's voice ──────────────────────────────────────


@pytest.fixture
def spoken(env, monkeypatch):
    """The prompts that reached the model: the owner check runs for real, and synthesis stops right after it."""
    prompts = []
    real = xs._load_clone_for

    def load(clone_id, consumer):
        prompts.append(real(clone_id, consumer))
        raise ValueError("reached generation")

    async def acquire(device=None):
        return "cuda:0"

    monkeypatch.setattr(xs, "_load_clone_for", load)
    monkeypatch.setattr(xs._mgr, "acquire", acquire, raising=False)
    monkeypatch.setattr(xs._mgr, "release", lambda: None, raising=False)
    param = types.SimpleNamespace(device="cpu")
    monkeypatch.setattr(xs._mgr, "model", types.SimpleNamespace(parameters=lambda: iter([param])), raising=False)
    return prompts


def _speak(env, path, token, clone_id="voice_clones/alice/prompt.pt"):
    r = env.client.post(path, json={"text": "hello", "voice_clone_id": clone_id}, headers=_auth(token))
    assert r.status_code == 422, r.text
    return r.json()["error"]


@pytest.mark.parametrize("path", ["/synthesise", "/synthesise/stream"])
def test_only_the_owner_synthesises_in_an_owned_clones_voice(env, spoken, path):
    _store(env, "alice", "argus-mask")
    _store(env, "bob", "-")
    refused = "Voice clone not found: voice_clones/alice/prompt.pt"
    for token in (None, COMPOSER, "not-a-token-0123456789"):
        assert _speak(env, path, token) == refused
    assert (
        _speak(env, path, None, "voice_clones/nobody/prompt.pt")
        == "Voice clone not found: voice_clones/nobody/prompt.pt"
    )
    assert spoken == []
    assert _speak(env, path, MASK) == "reached generation"
    # Cached by its owner's request, it is still the owner's alone.
    assert "voice_clones/alice/prompt.pt" in xs._clone_cache
    assert _speak(env, path, COMPOSER) == refused
    assert _speak(env, path, None, "voice_clones/bob/prompt.pt") == "reached generation"
    assert len(spoken) == 2


@pytest.mark.parametrize("path", ["/synthesise", "/synthesise/stream"])
def test_a_bare_companion_id_is_the_same_clone_with_the_same_owner(env, spoken, path):
    _store(env, "alice", "argus-mask")
    for token in (None, COMPOSER, "not-a-token-0123456789"):
        # The same words as for a clone that isn't there, so a refusal doesn't say this one exists.
        assert _speak(env, path, token, "alice") == "Voice clone not found: voice_clones/alice/prompt.pt"
        assert _speak(env, path, token, "nobody") == "Voice clone not found: voice_clones/nobody/prompt.pt"
    assert spoken == []
    assert _speak(env, path, MASK, "alice") == "reached generation"
    # Cached under the clone's key only: a replace or delete evicts that one.
    assert list(xs._clone_cache) == ["voice_clones/alice/prompt.pt"]
    assert _speak(env, path, COMPOSER, "alice") == "Voice clone not found: voice_clones/alice/prompt.pt"
    assert len(spoken) == 1


def test_only_a_clones_own_key_or_id_is_a_voice_clone_id(env):
    # Any other spelling would be looked up without knowing whose clone it is.
    _store(env, "alice", "argus-mask")
    prompt = env.s3.objects["voice_clones/alice/prompt.safetensors"]
    for key in (
        "voice_clones//alice/prompt.pt",
        "/voice_clones/alice/prompt.pt",
        "voice_clones/alice/prompt.pt\n",
        "voice_clones/alice",
        "alice/prompt.pt",
        "../alice",
        "alice\n",
        " alice",
        "a" * 65,
    ):
        env.s3.objects[key] = prompt
        with contextlib.suppress(ValueError):
            env.s3.objects[xs._prompt_object(key)] = prompt
        for consumer in (None, "argus-mask"):
            with pytest.raises(ValueError, match="Voice clone not found"):
                xs._load_clone_for(key, consumer)


def test_the_owner_check_and_the_load_hold_the_clones_write_lock(env, monkeypatch):
    _store(env, "alice", "argus-mask")
    held = []
    for name in ("_owned_by_another", "_get_clone_latents"):
        real = getattr(xs, name)

        def recording(*args, real=real):
            held.append(xs._clone_write_lock("alice").locked())
            return real(*args)

        monkeypatch.setattr(xs, name, recording)
    assert set(xs._load_clone_for("voice_clones/alice/prompt.pt", "argus-mask")) == {
        "gpt_cond_latent",
        "speaker_embedding",
    }
    assert held == [True, True]


def test_a_caller_that_names_no_consumer_gets_no_owned_clone(env, spoken):
    _store(env, "alice", "argus-mask")
    with pytest.raises(ValueError, match="Voice clone not found"):
        xs._resolve_latents(xs.SynthesiseRequest(text="hi", voice_clone_id="voice_clones/alice/prompt.pt"))


@pytest.mark.parametrize("path", ["/synthesise", "/synthesise/stream"])
@pytest.mark.parametrize("broken", ["meta", "s3"])
def test_a_voice_that_cannot_be_checked_is_a_json_500(env, spoken, monkeypatch, path, broken):
    _store(env, "alice", "argus-mask")
    if broken == "meta":
        env.s3.objects["voice_clones/alice/meta.json"] = b"{truncated"
    else:

        def down(*args, **kwargs):
            raise RuntimeError("endpoint http://minio.internal:9000 refused")

        monkeypatch.setattr(env.s3, "download_fileobj", down)
    r = env.client.post(path, json={"text": "hi", "voice_clone_id": "voice_clones/alice/prompt.pt"})
    assert r.status_code == 500
    assert r.json() == {"error": "The requested voice could not be loaded"}
    assert spoken == []


def test_a_half_deleted_clone_keeps_its_owner(env, monkeypatch):
    _store(env, "alice", "argus-mask")
    real, asked = env.s3.delete_objects, []

    def refuse_the_prompt(Bucket, Delete):
        asked.extend(o["Key"] for o in Delete["Objects"])
        bad = [o for o in Delete["Objects"] if "/prompt." in o["Key"]]
        reply = real(Bucket, {"Objects": [o for o in Delete["Objects"] if o not in bad]})
        return {**reply, "Errors": [{"Key": o["Key"], "Code": "AccessDenied"} for o in bad]}

    monkeypatch.setattr(env.s3, "delete_objects", refuse_the_prompt)
    r = _delete(env, MASK)
    assert r.status_code == 500 and "records the owner" in r.json()["error"]
    assert "voice_clones/alice/meta.json" in env.s3.objects
    assert xs._owned_by_another("alice", None)
    monkeypatch.setattr(env.s3, "delete_objects", real)
    assert _delete(env, MASK).status_code == 200  # the owner's next delete finishes it
    assert not [k for k in env.s3.objects if k.startswith("voice_clones/alice/")]


@pytest.mark.parametrize("code", ["SlowDown", "InternalError", "AccessDenied", "500"])
def test_transient_s3_client_errors_are_not_reported_as_clone_not_found(env, spoken, monkeypatch, code):
    from botocore.exceptions import ClientError

    _store(env, "alice", "argus-mask")
    real = env.s3.download_fileobj

    def fail_prompt(bucket, key, buf):
        if key.endswith("prompt.safetensors"):
            raise ClientError({"Error": {"Code": code}}, "GetObject")
        return real(bucket, key, buf)

    monkeypatch.setattr(env.s3, "download_fileobj", fail_prompt)
    with pytest.raises(ClientError):
        xs._get_clone_latents("voice_clones/alice/prompt.pt")
    r = env.client.post(
        "/synthesise",
        json={"text": "hi", "voice_clone_id": "voice_clones/alice/prompt.pt"},
        headers=_auth(MASK),
    )
    assert r.status_code == 500, r.text
    assert r.json() == {"error": "The requested voice could not be loaded"}
    assert spoken == []


def test_prompt_object_maps_bare_voice_clone_id_and_refuses_mangled_keys(env):
    _store(env, "alice", "argus-mask")
    assert xs._prompt_object("voice_clones/alice/prompt.pt") == "voice_clones/alice/prompt.safetensors"
    assert xs._prompt_object("alice") == "voice_clones/alice/prompt.safetensors"
    assert xs._clone_stored("alice") is True
    assert set(xs._get_clone_latents("alice")) == {"gpt_cond_latent", "speaker_embedding"}
    for bad in ("voice_clones/alice", "alice/prompt.pt", "../alice", "voice_clones/alice/meta.json", ""):
        with pytest.raises(ValueError, match="Voice clone not found"):
            xs._prompt_object(bad)
