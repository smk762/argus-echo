import requests
from fastapi import FastAPI

app = FastAPI()


@app.get("/kw")
def kw(host: str):
    # A keyword argument fills the host: "https://{host}/api".format(host=host) chooses it.
    return requests.get("https://{host}/api/{id}".format(id=1, host=host), timeout=5).text
