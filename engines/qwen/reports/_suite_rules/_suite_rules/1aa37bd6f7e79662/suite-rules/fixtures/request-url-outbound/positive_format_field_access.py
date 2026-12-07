import requests
from fastapi import FastAPI

app = FastAPI()


@app.post("/index")
def index(cfg: dict):
    # `{[host]}` and `{.netloc}` take the next positional argument too.
    return requests.get("https://{[host]}/x".format(cfg), timeout=5).text
