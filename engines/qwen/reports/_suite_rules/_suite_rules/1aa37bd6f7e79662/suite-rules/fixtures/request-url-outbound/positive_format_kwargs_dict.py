import requests
from fastapi import FastAPI

app = FastAPI()


@app.get("/kwargs")
def kwargs(host: str):
    # A dict literal unpacked into format() fills the host.
    return requests.get("https://{host}/api".format(**{"host": host}), timeout=5).text
