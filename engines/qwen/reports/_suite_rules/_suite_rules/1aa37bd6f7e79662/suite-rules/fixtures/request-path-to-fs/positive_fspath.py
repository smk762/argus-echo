import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI()
ROOT = Path("/srv/uploads")


# os.fspath() hands back the same path.
@app.get("/files/{name}")
def download(name: str):
    path = os.fspath(ROOT / name)
    return FileResponse(path)
