"""Uvicorn entrypoint to launch the VoxSense Speech Emotion Recognition Website."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("web.server:app", host="127.0.0.1", port=8000, reload=False)
