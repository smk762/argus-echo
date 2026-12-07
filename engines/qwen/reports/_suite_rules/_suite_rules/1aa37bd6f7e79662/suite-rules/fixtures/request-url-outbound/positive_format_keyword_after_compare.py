import requests
from fastapi import FastAPI

app = FastAPI()
PEER = "inference:8000"


# `host == ...` in an earlier argument is a comparison, not the keyword that fills the field.
@app.get("/kw")
def kw(h: str):
    host = PEER
    return requests.get("https://{host}/x/{id}".format(id=1 if host == "a" else 2, host=h), timeout=5).text
