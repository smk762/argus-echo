import requests
from fastapi import FastAPI

app = FastAPI()
A, B, C, D = "a", "b", "c", "d"


@app.get("/many")
def many(host: str):
    # The fifth hole in the authority: past the holes the rule tells apart, so the whole template is the sink.
    return requests.get(f"https://{A}{B}{C}{D}{host}/x", timeout=5).text
