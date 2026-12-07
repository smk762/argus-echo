import os

from argus_cortex import settings
from pydantic import AliasChoices, BaseModel, Field

URL_ENV = "ARGUS_CURATOR_ERAX_URL"


def nudenet_url() -> str | None:
    return os.environ.get("ARGUS_CURATOR_NUDENET_URL")


def singguard_url() -> str:
    return os.environ["ARGUS_CURATOR_SINGGUARD_URL"].rstrip("/")


def ocr_url() -> str:
    return os.getenv("LENS_OCR_URL", "")


def tts_url() -> str:
    return settings.get("ARGUS_MASK_TTS_URL") or ""


def darkroom_url(env: dict[str, str]) -> str:
    # A bare <PEER>_URL is a per-service name too: ARGUS_DARKROOM_URL never reaches it.
    return env.get("DARKROOM_URL", "http://127.0.0.1:8200")


def erax_url() -> str | None:
    return os.environ.get(URL_ENV)


class Peers(BaseModel):
    puppet_url: str | None = Field(None, alias="PROOF_PUPPET_URL")
    echo_url: str | None = Field(default=None, validation_alias="PROOF_ECHO_URL")
    comfyui_url: str | None = Field(None, validation_alias=AliasChoices("comfyui_url", "ATLAS_COMFYUI_URL"))
