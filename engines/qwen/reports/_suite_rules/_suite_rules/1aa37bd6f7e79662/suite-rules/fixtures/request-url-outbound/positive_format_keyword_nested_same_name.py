import requests
from fastapi import FastAPI

app = FastAPI()
PEER = "inference:8000"


def enc(**kw):
    return "&".join(f"{k}={v}" for k, v in kw.items())


# An earlier argument's nested call has its own `host=` keyword. The field is filled by the top-level one.
@app.get("/kw")
def kw(h: str):
    return requests.get("https://{host}/x?{p}".format(p=enc(host=PEER), host=h), timeout=5).text
