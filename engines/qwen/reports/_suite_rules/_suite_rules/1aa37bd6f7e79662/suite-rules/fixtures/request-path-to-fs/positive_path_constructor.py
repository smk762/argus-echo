from pathlib import Path

from fastapi import FastAPI

app = FastAPI()
ROOT = Path("/srv/uploads")


# Path(name) built on its own line, then used: the constructor keeps the value.
@app.get("/files/{name}")
def download(name: str):
    p = Path(ROOT, name)
    return p.read_text()
