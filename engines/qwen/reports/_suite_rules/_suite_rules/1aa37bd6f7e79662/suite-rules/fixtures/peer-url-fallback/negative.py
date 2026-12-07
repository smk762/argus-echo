import os

from argus_cortex import settings
from argus_cortex.peers import apeer_url, peer_env, peer_url, resolve_peer
from pydantic import BaseModel, Field

URL_ENV = "ARGUS_CURATOR_NUDENET_URL"


def nudenet_url() -> str | None:
    # The stage's own name first, then ARGUS_NUDENET_URL.
    return peer_url("nudenet", URL_ENV)


def singguard_url() -> str | None:
    peer = resolve_peer("singguard", "ARGUS_CURATOR_SINGGUARD_URL")
    return peer.url if peer else None


async def ocr_url() -> str | None:
    return await apeer_url("ocr", "LENS_OCR_URL")


def suite_wide() -> str | None:
    # The suite-wide name itself is the fallback, not a stage's copy of it.
    return os.environ.get("ARGUS_NUDENET_URL") or settings.get(peer_env("darkroom"))


def not_peers() -> list[str | None]:
    # URLs that name no peer: storage, a database, a webhook, the broker, a service's own public URL.
    return [
        os.environ.get("S3_ENDPOINT_URL"),
        os.environ.get("CORTEX_PG_URL"),
        os.getenv("DISCORD_WEBHOOK_URL"),
        settings.get("ARGUS_GPU_BROKER_URL"),
        os.getenv("MISO_PUBLIC_URL"),
        os.environ.get("ARGUS_PUPPET_AGE_URL"),
        os.environ.get("ARGUS_CURATOR_NUDENET_TIMEOUT"),
    ]


def configure(url: str) -> None:
    # Setting or removing the variable is not a read.
    os.environ["ARGUS_CURATOR_NUDENET_URL"] = url
    del os.environ["ARGUS_CURATOR_NUDENET_URL"]


def explain() -> str:
    return f"set {URL_ENV} (or the suite-wide {peer_env('nudenet')})"


class Settings(BaseModel):
    nudenet_url: str | None = Field(None, description="default: ARGUS_CURATOR_NUDENET_URL, then ARGUS_NUDENET_URL")
    store_url: str | None = Field(None, alias="CORTEX_PG_URL")
