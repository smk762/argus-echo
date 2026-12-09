"""With ARGUS_GPU_BROKER_URL set, the lifespan registers gpu-tenant.yaml with argus-iris and signs off on the way
out; unset, it sends nothing. Torch is stubbed as in test_health; no model loads."""

import asyncio
import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

if "torch" not in sys.modules:
    _torch = types.ModuleType("torch")
    _torch.device = lambda d: d
    _torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    sys.modules["torch"] = _torch

import httpx  # noqa: E402
import structlog  # noqa: E402
import tts_server as SERVER  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RESIDENT = "qwen"


def _lifespan_requests(monkeypatch, **env):
    """Run the app's lifespan with *env* and a fake broker; return the (method, path, headers, body) it received."""
    for key in ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_TENANT", "ARGUS_GPU_TENANT_MANIFEST", "ARGUS_GPU_BROKER_URL"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(SERVER, "_require_s3_credentials", lambda: None)  # no S3 here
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
    # argus-cortex 0.19 would send ARGUS_GPU_BROKER_TOKEN and the admin token over plain http; the engine refuses.
    with structlog.testing.capture_logs() as logs:
        seen = _lifespan_requests(
            monkeypatch, ARGUS_GPU_BROKER_URL="http://iris.test:8120", ARGUS_GPU_BROKER_TOKEN="bt", ARGUS_ADMIN_TOKEN="at"
        )
    assert seen == []
    refused = [e for e in logs if e["event"] == "gpu_broker_plain_http_refused"]
    assert [e["broker"] for e in refused] == ["iris.test:8120"]
    assert not {"bt", "at"} & {str(value) for event in logs for value in event.values()}


def test_plain_http_is_fine_without_a_token_and_for_an_allow_listed_or_loopback_host(monkeypatch):
    # Nothing secret crosses the network without a token, so the broker is used as configured.
    for key in ("ARGUS_GPU_BROKER_TOKEN", "ARGUS_ADMIN_TOKEN", "ARGUS_PLAIN_HTTP_KEY_HOSTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "http://iris.test:8120")
    assert SERVER._plaintext_broker_host() is None
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "at")
    assert SERVER._plaintext_broker_host() == "iris.test:8120"
    for listed in ("iris.test", "iris.test:8120", "other.test, iris.test:8120"):
        monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", listed)
        assert SERVER._plaintext_broker_host() is None, listed
    monkeypatch.setenv("ARGUS_PLAIN_HTTP_KEY_HOSTS", "iris.test:9999")
    assert SERVER._plaintext_broker_host() == "iris.test:8120"
    monkeypatch.delenv("ARGUS_PLAIN_HTTP_KEY_HOSTS")
    for url in ("https://iris.test", "http://127.0.0.1:8120", "http://localhost:8120", "http://[::1]:8120"):
        monkeypatch.setenv("ARGUS_GPU_BROKER_URL", url)
        assert SERVER._plaintext_broker_host() is None, url
