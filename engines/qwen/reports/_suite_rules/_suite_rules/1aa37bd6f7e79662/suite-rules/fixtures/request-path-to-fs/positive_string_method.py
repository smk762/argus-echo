from pathlib import Path

from fastapi import FastAPI

app = FastAPI()
ROOT = Path("/srv/uploads")


# Trimming or re-casing a string confines nothing.
@app.get("/files/{name}")
def download(name: str):
    clean = name.strip().lower()
    return open(ROOT / clean).read()
