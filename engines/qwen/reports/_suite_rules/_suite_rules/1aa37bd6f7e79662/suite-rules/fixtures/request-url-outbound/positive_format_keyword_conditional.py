import requests
from fastapi import FastAPI

app = FastAPI()
DEFAULT_HOST = "api.example.com"


@app.get("/kw")
def kw(host: str):
    # The keyword that fills the host is an expression whose first token is not the request's value.
    return requests.get("https://{host}/api".format(host=DEFAULT_HOST if not host else host), timeout=5).text
