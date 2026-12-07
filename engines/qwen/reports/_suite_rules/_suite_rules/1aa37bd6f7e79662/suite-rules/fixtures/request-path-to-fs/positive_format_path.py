from pathlib import Path

from fastapi import FastAPI

app = FastAPI()
ROOT = Path("/srv/uploads")


# A path template filled with str.format keeps what the caller sent: "../../etc/passwd" climbs out.
@app.get("/files/{name}")
def download(name: str):
    return open("/srv/uploads/{}".format(name)).read()
