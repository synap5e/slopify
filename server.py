from typing import Optional
import os
import tempfile
import requests
from loguru import logger
from fastapi import FastAPI, HTTPException

from diskcache import Cache

# Import helper functions from existing script
from run_inference import download_spotify_preview, resample_to_16k, run_on_file

app = FastAPI(title='Sonics Inference API', version='1.0')

# Lazy-loaded model (singleton)
_model = None

# configure diskcache (uses temp dir by default)
_diskcache_dir = os.getenv('SONICS_DISKCACHE_DIR', os.path.join(tempfile.gettempdir(), 'sonics_cache'))
cache = Cache(_diskcache_dir)

def get_model():
    global _model
    if _model is None:
        # Importing here so the server can start even if model download is slow
        from sonics import HFAudioClassifier
        model_name = os.getenv('SONICS_MODEL', 'awsaf49/sonics-spectttra-alpha-120s')
        _model = HFAudioClassifier.from_pretrained(model_name)
    return _model


@app.get('/health', tags=['health'])
def health():
    return {'status': 'ok'}


def _cache_key_builder(url: Optional[str], track_id: Optional[str]):
    """Small helper to build a cache key from inputs."""
    return f"url={url!s}|track_id={track_id!s}"


def _compute_inference(url: Optional[str], track_id: Optional[str]):
    """Core inference implementation (not cached here)."""
    if sum([1 for v in (url, track_id) if v]) != 1:
        raise HTTPException(status_code=400, detail='Provide exactly one of url or track_id')

    tmp_paths = []
    try:
        if track_id:
            src = f'https://open.spotify.com/track/{track_id}'
        elif url:
            src = url

        logger.info(f'Processing source: {src}')

        # Resolve source to a local WAV at 16k
        wav_path = None
        if src.startswith('http') and 'spotify' in src:
            # download preview (may use Spotipy and/or embed fallback)
            preview_path = download_spotify_preview(src)
            tmp_paths.append(preview_path)
            wav_path = resample_to_16k(preview_path)
            tmp_paths.append(wav_path)
        elif src.startswith('http'):
            # generic URL: download then resample
            fd, tmpfile = tempfile.mkstemp(suffix=os.path.splitext(src)[-1] or '.mp3')
            os.close(fd)
            r = requests.get(src, stream=True, timeout=15)
            r.raise_for_status()
            with open(tmpfile, 'wb') as f:
                for chunk in r.iter_content(1024 * 64):
                    f.write(chunk)
            tmp_paths.append(tmpfile)
            wav_path = resample_to_16k(tmpfile)
            tmp_paths.append(wav_path)
        else:
            raise HTTPException(status_code=400, detail='Invalid URL format')

        model = get_model()
        result = run_on_file(wav_path, model)

        return {'input': track_id or url, 'result': result}
    finally:
        # clean up temp files
        for p in tmp_paths:
            try:
                os.remove(p)
            except Exception:
                logger.warning(f'Failed to remove temp file {p}')


# If we have a cache, wrap the compute function; otherwise call directly.
if cache is not None:
    # use memoize with a custom key so None vs 'None' is handled consistently
    @cache.memoize(tag='get_inference')
    def get_inference(url: Optional[str] = None, track_id: Optional[str] = None):
        return _compute_inference(url, track_id)
else:
    def get_inference(url: Optional[str] = None, track_id: Optional[str] = None):
        return _compute_inference(url, track_id)


@app.get('/infer', tags=['inference'])
def infer(url: Optional[str] = None, track_id: Optional[str] = None):
    """Handler now delegates to the cached `get_inference` function."""
    try:
        return get_inference(url=url, track_id=track_id)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
