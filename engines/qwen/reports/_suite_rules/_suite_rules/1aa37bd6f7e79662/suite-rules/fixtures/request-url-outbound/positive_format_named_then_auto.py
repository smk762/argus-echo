import requests
from fastapi import FastAPI

app = FastAPI()


@app.get("/mixed")
def mixed(host: str):
    # `{scheme}` is named: the `{}` after it is positional argument 0.
    return requests.get("{scheme}://{}/x".format(host, scheme="https"), timeout=5).text
