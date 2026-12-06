import os

from argus_cortex.fs import safe_join
from fastapi import FastAPI

app = FastAPI()
ROOT = "/srv/uploads"


@app.get("/fixed/{name}")
def fixed(name: str):
    # The request value isn't in the joined path.
    return open(os.path.join(ROOT, "index.txt")).read()


@app.get("/checked/{name}")
def checked(name: str):
    # safe_join raises for a path outside ROOT; joining a constant under its result stays inside.
    return open(os.path.join(safe_join(ROOT, name), "meta.json")).read()


@app.get("/converted/{name}")
def converted(name: str):
    # The request value never reaches the converted path: str() and Path() keep what they are given, nothing more.
    return open(str(os.path.join(ROOT, "index.txt"))).read()


@app.get("/numbered/{page}")
def numbered(page: str):
    # int() clears the value, so a template filled with it is safe.
    return open("/srv/pages/{}.html".format(int(page))).read()
