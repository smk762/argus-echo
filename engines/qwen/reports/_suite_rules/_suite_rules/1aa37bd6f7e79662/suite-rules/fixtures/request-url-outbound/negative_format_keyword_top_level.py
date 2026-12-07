import requests
from fastapi import FastAPI

app = FastAPI()
PEER = "inference:8000"


def enc(**kw):
    return "&".join(f"{k}={v}" for k, v in kw.items())


# Only the top-level keyword fills the field. A same-named keyword in a nested call, a `host ==` comparison
# and a `**` exponent in another argument are path or query values, and the host here is a constant.
@app.get("/nested/{h}")
def nested(h: str):
    return requests.get("https://{host}/x?{p}".format(p=enc(host=h), host=PEER), timeout=5).text


@app.get("/compare/{q}")
def compare(q: str):
    host = PEER
    return requests.get("https://{host}/x/{id}".format(id=1 if host == q else 2, host=PEER), timeout=5).text


@app.get("/power/{k}")
def power(k: str):
    return requests.get("https://{host}/x/{n}".format(n=2**k, host=PEER), timeout=5).text
