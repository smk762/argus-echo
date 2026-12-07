from pathlib import Path

from fastapi import FastAPI

app = FastAPI()
ROOT = Path("/srv/uploads")


# str() of a joined path is still the path the caller chose.
@app.get("/files/{name}")
def download(name: str):
    return open(str(ROOT / name)).read()
