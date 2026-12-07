from pathlib import Path

from fastapi import FastAPI

app = FastAPI()
ROOT = Path("/srv/uploads")


# joinpath() and with_suffix() keep the value they are built from.
@app.get("/files/{name}")
def download(name: str):
    p = ROOT.joinpath(name).with_suffix(".json")
    return p.read_text()
