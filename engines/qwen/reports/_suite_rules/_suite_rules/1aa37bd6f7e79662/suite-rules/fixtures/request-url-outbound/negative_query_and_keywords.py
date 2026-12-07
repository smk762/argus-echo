import requests
from fastapi import FastAPI

app = FastAPI()
PEER = "inference:8000"


@app.get("/login")
def login(next_url: str):
    # The host is pinned; request input only fills the query or the fragment.
    return requests.get(f"https://api.example.com?next={next_url}", timeout=5).text


@app.get("/frag")
def frag(section: str):
    return requests.get(f"https://example.com#{section}", timeout=5).text


@app.get("/query")
def query(q: str):
    return requests.get("https://api.example.com?q=" + q, timeout=5).text


@app.get("/users/{uid}")
def user(uid: str):
    # The keyword that fills the host is a constant; the request's value fills the path.
    return requests.get("https://{host}/users/{uid}".format(host=PEER, uid=uid), timeout=5).text


@app.get("/orgs/{org}")
def org(org: str):
    return requests.get("https://api.example.com/{}?{}".format(org, "x=1"), timeout=5).text
