"""Grok /clone-voice stores a consent record against xAI's voice id; ECHO_REQUIRE_CONSENT=1 refuses without one."""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import grok_server as gs  # noqa: E402
import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_grok_server import KEY, FakeXai  # noqa: E402


@pytest.fixture
def xai(monkeypatch, tmp_path):
    fake = FakeXai()
    monkeypatch.setattr(gs, "transport", httpx.MockTransport(fake))
    monkeypatch.setattr(gs, "DATA_DIR", tmp_path)
    monkeypatch.setattr(gs, "_voices_cache", (None, []))
    monkeypatch.setenv("XAI_API_KEY", KEY)
    yield fake
    asyncio.run(gs._close_client())


@pytest.fixture
def client():
    return TestClient(gs.app, raise_server_exceptions=False)


CONSENT = "consent:" + ("ab" * 32)
VOICE = {
    "voice_id": "nlbqfwie",
    "name": "Narrator",
    "language": "en",
    "created_at": "2026-11-29T00:00:00Z",
}


def _clone(client, **data):
    return client.post(
        "/clone-voice",
        data={"companion_id": "narrator", "voice_name": "Narrator", "language": "en", **data},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
    )


def test_default_off_clones_without_a_consent_id(xai, client):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client)
    assert r.status_code == 201, r.text
    assert r.json()["consent_id"] is None
    assert not (gs.DATA_DIR / "consent.json").exists()


def test_a_consent_id_is_stored_against_xais_voice_id(xai, client):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client, consent_id=CONSENT)
    assert r.status_code == 201, r.text
    assert r.json()["consent_id"] == CONSENT
    assert json.loads((gs.DATA_DIR / "consent.json").read_text()) == {"nlbqfwie": CONSENT}


def test_require_consent_refuses_before_xai_is_called(xai, client, monkeypatch):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "1")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client)
    assert r.status_code == 422
    assert "consent_id" in r.json()["error"]
    assert xai.seen == []


def test_require_consent_accepts_a_clone_that_names_one(xai, client, monkeypatch):
    monkeypatch.setenv("ECHO_REQUIRE_CONSENT", "true")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    r = _clone(client, consent_id=CONSENT)
    assert r.status_code == 201, r.text
    assert json.loads((gs.DATA_DIR / "consent.json").read_text())["nlbqfwie"] == CONSENT


def test_a_malformed_consent_id_is_422_and_xai_is_not_called(xai, client):
    r = _clone(client, consent_id="../etc/passwd")
    assert r.status_code == 422
    assert xai.seen == []


def test_listed_clones_carry_the_stored_consent_id(xai, client):
    (gs.DATA_DIR / "consent.json").write_text(json.dumps({"aaaaaaaa": CONSENT}))
    xai.routes[("GET", "/v1/custom-voices")] = httpx.Response(
        200, json={"voices": [{"voice_id": "aaaaaaaa", "name": "Narrator"}], "pagination_token": None}
    )
    clones = client.get("/clones").json()["clones"]
    assert clones[0]["consent_id"] == CONSENT


def test_delete_clears_the_consent_record(xai, client):
    (gs.DATA_DIR / "consent.json").write_text(json.dumps({"nlbqfwie": CONSENT}))
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(200, json={"deleted": True})
    assert client.delete("/clones/nlbqfwie").status_code == 200
    assert json.loads((gs.DATA_DIR / "consent.json").read_text()) == {}


MASK = {"Authorization": "Bearer mask-token-0123456789abcdef"}


def _owned_clone(client):
    return client.post(
        "/clone-voice",
        data={"companion_id": "narrator", "consent_id": CONSENT},
        files={"audio": ("a.wav", b"RIFF....", "audio/wav")},
        headers=MASK,
    )


def _full_disk(_records):
    raise OSError(28, "No space left on device")


@pytest.fixture
def mask(xai, monkeypatch):
    monkeypatch.setenv("ARGUS_ECHO_CLONE_TOKENS", "argus-mask:mask-token-0123456789abcdef")
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)


def test_a_failed_consent_write_takes_back_the_owner_with_the_voice(xai, client, monkeypatch, mask):
    monkeypatch.setattr(gs, "_write_consents", _full_disk)
    r = _owned_clone(client)
    assert r.status_code == 500 and "consent record" in r.json()["error"] and "deleted" in r.json()["error"]
    assert [q.method for q in xai.seen] == ["POST", "DELETE"]
    assert gs._read_owners() == {}  # no record of a voice that is gone


def test_a_failed_consent_write_keeps_the_owner_of_a_voice_left_at_xai(xai, client, monkeypatch, mask):
    monkeypatch.setattr(gs, "_write_consents", _full_disk)
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(500)
    r = _owned_clone(client)
    assert r.status_code == 500 and "left at xAI" in r.json()["error"]
    assert gs._read_owners() == {"nlbqfwie": "argus-mask"}  # its owner can still delete it


def test_consent_records_that_became_unreadable_during_the_upload_delete_the_voice(xai, client, mask):
    def create(_request):
        (gs.DATA_DIR / "consent.json").write_text("not json")
        return httpx.Response(201, json=VOICE)

    xai.routes[("POST", "/v1/custom-voices")] = create
    assert _owned_clone(client).status_code == 500
    assert [q.method for q in xai.seen] == ["POST", "DELETE"]


def test_deeply_nested_consent_records_during_the_upload_delete_the_voice(xai, client, mask):
    depth = sys.getrecursionlimit() + 500

    def create(_request):
        (gs.DATA_DIR / "consent.json").write_text("[" * depth + "]" * depth)
        return httpx.Response(201, json=VOICE)

    xai.routes[("POST", "/v1/custom-voices")] = create
    r = _owned_clone(client)
    assert r.status_code == 500 and "consent record" in r.json()["error"] and "deleted" in r.json()["error"]
    assert [q.method for q in xai.seen] == ["POST", "DELETE"]


def test_deeply_nested_owner_records_during_the_upload_report_left_at_xai(xai, client, mask):
    depth = sys.getrecursionlimit() + 500

    def create(_request):
        (gs.DATA_DIR / "owners.json").write_text("[" * depth + "]" * depth)
        return httpx.Response(201, json=VOICE)

    xai.routes[("POST", "/v1/custom-voices")] = create
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(500)
    r = _owned_clone(client)
    assert r.status_code == 500 and "left at xAI" in r.json()["error"] and "nlbqfwie" in r.json()["error"]
    assert [q.method for q in xai.seen] == ["POST", "DELETE"]


def test_unexpected_read_failure_during_the_upload_deletes_the_voice(xai, client, monkeypatch, mask):
    def boom():
        raise RuntimeError("boom")

    def create(_request):
        monkeypatch.setattr(gs, "_read_owners", boom)
        return httpx.Response(201, json=VOICE)

    xai.routes[("POST", "/v1/custom-voices")] = create
    r = _owned_clone(client)
    assert r.status_code == 500 and "owner" in r.json()["error"] and "deleted" in r.json()["error"]
    assert [q.method for q in xai.seen] == ["POST", "DELETE"]


@pytest.mark.parametrize("writer", ["_write_owners", "_write_consents"])
def test_xai_is_never_called_while_the_records_are_locked(xai, client, monkeypatch, mask, writer):
    locked = []

    def delete(_request):
        locked.append(gs._owners_lock.locked())
        return httpx.Response(204)

    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = delete
    with monkeypatch.context() as m:
        m.setattr(gs, writer, _full_disk)
        assert _owned_clone(client).status_code == 500  # deletes the voice it could not record
    assert _owned_clone(client).status_code == 201
    assert client.delete("/clones/nlbqfwie", headers=MASK).status_code == 200
    assert locked == [False, False]


def test_a_delete_whose_consent_clean_up_failed_is_finished_by_a_retry(xai, client, monkeypatch, mask):
    assert _owned_clone(client).status_code == 201
    with monkeypatch.context() as m:
        m.setattr(gs, "_write_consents", _full_disk)
        assert client.delete("/clones/nlbqfwie", headers=MASK).status_code == 500
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(404)  # already gone at xAI
    assert client.delete("/clones/nlbqfwie", headers=MASK).status_code == 200
    assert gs._read_owners() == {} and gs._read_consents() == {}


def test_the_anonymous_callers_retry_clears_a_consent_record_left_behind(xai, client, monkeypatch):
    xai.routes[("POST", "/v1/custom-voices")] = httpx.Response(201, json=VOICE)
    assert _clone(client, consent_id=CONSENT).status_code == 201
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(204)
    with monkeypatch.context() as m:
        m.setattr(gs, "_write_consents", _full_disk)
        assert client.delete("/clones/nlbqfwie").status_code == 500
    xai.routes[("DELETE", "/v1/custom-voices/nlbqfwie")] = httpx.Response(404)
    assert client.delete("/clones/nlbqfwie").status_code == 200
    assert gs._read_consents() == {}
    assert client.delete("/clones/nlbqfwie").status_code == 404  # nothing recorded any more
