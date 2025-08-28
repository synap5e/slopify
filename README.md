# Sonics Inference Server

Simple FastAPI server allowing running [sonics](https://github.com/awsaf49/sonics) (AI music detector) on spotify tracks.

Running

```powershell
uv run fastapi dev --host 0.0.0.0 .\server.py
```

Endpoints
- GET /health — quick health check
- GET /infer?url=<url> — run inference on an HTTP URL or Spotify URL
- GET /infer?track_id=<id> — run inference by Spotify track id

Swagger UI will be available at /docs when the server is running.

Notes
- The server lazily loads the sonics model on first inference request. Set `SONICS_MODEL` env var to change the model id.
- The Spotify API credentials (SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET) should be set in environment or `.env` if you want the Spotipy path to work.
