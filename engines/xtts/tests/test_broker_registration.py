"""With ARGUS_GPU_BROKER_URL set, the lifespan registers gpu-tenant.yaml with argus-iris and signs off on the way
out; unset, it sends nothing."""

import asyncio
import json
from pathlib import Path

import httpx
import xtts_server as SERVER

REPO = Path(__file__).resolve().parents[3]
RESIDENT = "xtts"


def _lifespan_requests(monkeypatch, **env):
    """Run the app's lifespan with *env* and a fake broker; return the (method, path, headers, body) it received."""
    for key in ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_TENANT", "ARGUS_GPU_TENANT_MANIFEST", "ARGUS_GPU_BROKER_URL"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(SERVER, "_require_s3_credentials", lambda: None)  # no S3 here
    monkeypatch.setattr(SERVER, "_release_cuda_cache", lambda: None)  # shutdown's unload; no torch here
    monkeypatch.chdir(REPO)  # where the manifest is found, as /app/gpu-tenant.yaml is in the image
    seen = []

    def broker(request):
        seen.append((request.method, request.url.path, request.headers, request.content))
        return httpx.Response(200, json={})

    real = SERVER.coordinator_from_env

    def with_fake_broker():
        coordinator = real()
        coordinator._async_transport = httpx.MockTransport(broker)  # the only way in that coordinator_from_env leaves
        return coordinator

    monkeypatch.setattr(SERVER, "coordinator_from_env", with_fake_broker)

    async def run():
        async with SERVER.lifespan(SERVER.app):
            for _ in range(200):
                if seen:
                    break
                await asyncio.sleep(0.01)

    asyncio.run(run())
    return seen


def test_the_lifespan_registers_the_manifest_with_the_broker_and_signs_off(monkeypatch):
    seen = _lifespan_requests(
        monkeypatch, ARGUS_GPU_BROKER_URL="https://iris.test:8120", ARGUS_GPU_BROKER_TOKEN="bt", ARGUS_ADMIN_TOKEN="at"
    )
    assert [(method, path) for method, path, *_ in seen] == [("POST", "/tenants"), ("DELETE", "/tenants/argus-echo")]
    _, _, headers, content = seen[0]
    manifest = json.loads(content)
    assert manifest["tenant"] == "argus-echo"
    assert RESIDENT in {r["name"] for r in manifest["residents"]}
    assert headers["authorization"] == "Bearer bt"
    assert headers["x-argus-admin-token"] == "at"  # iris calls /admin/* with it


def test_the_lifespan_registers_nothing_without_a_broker_url(monkeypatch):
    assert _lifespan_requests(monkeypatch, ARGUS_ADMIN_TOKEN="at") == []


def test_a_token_is_never_handed_to_a_plain_http_broker(monkeypatch):
    # argus-cortex's broker client drops both tokens over plain http to a host nobody allowed (0.20).
    seen = _lifespan_requests(
        monkeypatch,
        ARGUS_GPU_BROKER_URL="http://iris.test:8120",
        ARGUS_GPU_BROKER_TOKEN="bt",
        ARGUS_ADMIN_TOKEN="at",
    )
    for _method, _path, headers, _content in seen:
        assert "authorization" not in headers
        assert "x-argus-admin-token" not in headers


def test_an_allow_listed_plain_http_broker_gets_the_tokens(monkeypatch):
    seen = _lifespan_requests(
        monkeypatch,
        ARGUS_GPU_BROKER_URL="http://iris.test:8120",
        ARGUS_GPU_BROKER_TOKEN="bt",
        ARGUS_ADMIN_TOKEN="at",
        ARGUS_PLAIN_HTTP_KEY_HOSTS="iris.test:8120",
    )
    assert seen, "the broker was never called"
    _, _, headers, _ = seen[0]
    assert headers["authorization"] == "Bearer bt"
    assert headers["x-argus-admin-token"] == "at"


def test_whitespace_only_s3_credentials_fail_startup_check_and_client_strips_values(monkeypatch):
    import boto3
    import pytest

    monkeypatch.setattr(SERVER, "S3_ENDPOINT_URL", "  http://minio.local:9000  ")
    monkeypatch.setattr(SERVER, "S3_BUCKET_NAME", "voice")
    monkeypatch.setattr(SERVER, "S3_PUBLIC_URL", "")
    monkeypatch.setattr(SERVER, "_s3_client", None)

    for key_id, secret in (("   ", "valid-secret"), ("valid-key", "\t\n")):
        monkeypatch.setattr(SERVER, "S3_ACCESS_KEY_ID", key_id)
        monkeypatch.setattr(SERVER, "S3_SECRET_ACCESS_KEY", secret)

        async def startup():
            async with SERVER.lifespan(SERVER.app):
                pass

        with pytest.raises(RuntimeError, match="S3_ACCESS_KEY_ID"):
            asyncio.run(startup())

    captured = {}

    def fake_client(service, **kwargs):
        captured["service"] = service
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(boto3, "client", fake_client)
    monkeypatch.setattr(SERVER, "S3_ACCESS_KEY_ID", "  padded-key  ")
    monkeypatch.setattr(SERVER, "S3_SECRET_ACCESS_KEY", "  padded-secret\n")
    monkeypatch.setattr(SERVER, "_s3_client", None)
    SERVER._get_s3_client()
    assert captured == {
        "service": "s3",
        "endpoint_url": "http://minio.local:9000",
        "aws_access_key_id": "padded-key",
        "aws_secret_access_key": "padded-secret",
    }
