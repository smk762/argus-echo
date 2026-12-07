from typing import Any

import httpx
from argus_cortex.backends import RemoteBackend
from fastapi import APIRouter

router = APIRouter()


class OllamaBackend(RemoteBackend):
    path = "/api/chat"

    def send(self, body: dict) -> Any:
        return self.post_json("/api/chat", body)

    def send_path(self, body: dict) -> Any:
        return self.post_json(self.path, body)


class Writer(RemoteBackend):
    PATH = "/v1/chat/completions"

    def write(self, body: dict, node_url: str) -> Any:
        return self.post_json(self.PATH, body, idempotent=False, base_url=node_url)


class Captioner:
    def __init__(self, remote: RemoteBackend) -> None:
        self._remote = remote

    def caption(self, payload: dict) -> Any:
        # Composition: the call still goes through RemoteBackend.
        return self._remote.post_json("/chat/completions", payload)


@router.post("/chat/completions")
async def serve_chat(body: dict) -> dict:
    # Serving the route is not calling a model.
    return {"choices": []}


def other_routes(base: str) -> list[httpx.Response]:
    # Endpoints that aren't model calls.
    return [
        httpx.get(f"{base}/api/tags", timeout=5),
        httpx.get(f"{base}/health", timeout=5),
        httpx.post(f"{base}/api/chat/history", json={}, timeout=5),
    ]


def describe() -> str:
    return "POST /api/chat with stream: false"
