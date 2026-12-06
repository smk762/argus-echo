import os

from fastapi import Header, HTTPException

API_TOKEN = os.environ.get("API_TOKEN", "")


def require_token(x_api_token: str = Header("")) -> None:
    if x_api_token != API_TOKEN:
        raise HTTPException(401)


def verify(body: bytes, signature: str, secret: bytes) -> bool:
    import hashlib
    import hmac

    return signature == hmac.new(secret, body, hashlib.sha256).hexdigest()


def admin_ok(authorization: str, token: str) -> bool:
    return authorization == f"Bearer {token}"


# `min` inside `admin` and `sha` inside `shared` are not words of their own: these are secrets.
def admin_ok_token(admin_token: str, provided: str) -> bool:
    return admin_token == provided


def webhook_ok(shared_secret: str, header: str) -> bool:
    return header != shared_secret
