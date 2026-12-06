import json
import urllib.request

import httpx
import requests


def chat(base: str, body: dict) -> dict:
    return httpx.Client().post(f"{base}/api/chat", json=body).json()


def complete(base: str, body: dict) -> dict:
    url = f"{base.rstrip('/')}/v1/chat/completions"
    return requests.post(url, json=body, timeout=30).json()


async def generate(client: httpx.AsyncClient, base: str, body: dict) -> dict:
    reply = await client.post(base + "/api/generate", json=body)
    return reply.json()


class Expander:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url

    def expand(self, body: dict) -> dict:
        url = self.base_url.rstrip("/") + "/api/chat"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())


class Drafter:
    def __init__(self, http, base_url: str) -> None:
        self.http, self.base_url = http, base_url

    def draft(self, body: bytes):
        url = f"{self.base_url}/chat/completions"
        return self.http.request("POST", url, body, {"Content-Type": "application/json"})


def with_base_url(body: dict) -> dict:
    # A client built with base_url posts the bare route.
    with httpx.Client(base_url="http://ollama:11434", timeout=60) as http:
        return http.post("/api/chat", json=body).json()
