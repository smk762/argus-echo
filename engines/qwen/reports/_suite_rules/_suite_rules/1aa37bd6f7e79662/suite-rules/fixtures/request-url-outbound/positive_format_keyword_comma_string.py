import requests
from fastapi import FastAPI

app = FastAPI()
PEER = "inference:8000"


# A comma inside a string doesn't end the keyword's value: all of `PEER if "," in h else h` fills the host.
@app.get("/kw")
def kw(h: str):
    return requests.get("https://{host}/x".format(host=PEER if "," in h else h), timeout=5).text
