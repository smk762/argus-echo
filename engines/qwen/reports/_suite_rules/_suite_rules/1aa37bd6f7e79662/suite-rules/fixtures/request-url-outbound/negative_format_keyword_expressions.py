import requests
from fastapi import FastAPI

app = FastAPI()
PEER = "inference:8000"


# The keyword or dict entry that fills the host is a constant; the request's value only fills the path,
# even when it goes through a call.
@app.get("/users/{uid}")
def user(uid: str):
    return requests.get("https://{host}/users/{uid}".format(host=str(PEER), uid=str(uid)), timeout=5).text


@app.get("/orgs/{org}")
def org(org: str):
    return requests.get("https://{host}/orgs/{org}".format(**{"host": PEER.lower()}, org=org.strip()), timeout=5).text


@app.get("/teams/{team}")
def team(team: str):
    return requests.get("https://{host}/teams/{team}".format(host=PEER, team=dict(id=team)["id"]), timeout=5).text


@app.get("/repos/{repo}")
def repo(repo: str):
    return requests.get("https://{host}/repos/{repo}".format(**{"host": PEER, "repo": repo}), timeout=5).text
