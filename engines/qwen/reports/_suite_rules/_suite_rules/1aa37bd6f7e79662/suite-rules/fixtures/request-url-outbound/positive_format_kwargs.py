import requests
from fastapi import FastAPI

app = FastAPI()


@app.post("/kwargs")
def kwargs(params: dict):
    return requests.get("https://{host}/api".format(**params), timeout=5).text
