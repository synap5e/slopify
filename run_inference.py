import os
import math
import json
from pprint import pprint
import torch
import hashlib
try:
    from diskcache import Cache
except Exception:
    Cache = None
import soundfile as sf
import numpy as np
import argparse
import tempfile
import requests
from urllib.parse import urlparse
from dotenv import load_dotenv
try:
    from loguru import logger
except Exception:
    # Provide a lightweight adapter that mimics the small `logger.info('msg {}', arg)`
    # usage in this file so imports don't fail when loguru isn't installed.
    import logging as _logging

    _logging.basicConfig(level=_logging.INFO)
    _std_logger = _logging.getLogger('run_inference')

    class _LoggerAdapter:
        def __init__(self, l):
            self._l = l

        def _format_msg(self, msg, *args):
            # try to emulate loguru-style formatting logger.info('x {}', v)
            try:
                if args:
                    return msg.format(*args)
            except Exception:
                pass
            return msg

        def info(self, msg, *args, **kwargs):
            self._l.info(self._format_msg(msg, *args))

        def warning(self, msg, *args, **kwargs):
            self._l.warning(self._format_msg(msg, *args))

        def error(self, msg, *args, **kwargs):
            self._l.error(self._format_msg(msg, *args))

        def debug(self, msg, *args, **kwargs):
            self._l.debug(self._format_msg(msg, *args))

        def exception(self, msg, *args, **kwargs):
            self._l.exception(self._format_msg(msg, *args))

    logger = _LoggerAdapter(_std_logger)

# Load environment variables from .env if present
load_dotenv()

# note: spotipy is imported lazily inside download_spotify_preview when needed

# Generate a test sine wave (10s, 16kHz)
SR = 16000
DURATION = 10.0
FREQ = 440.0

def generate_sine(path):
    t = np.linspace(0, DURATION, int(SR * DURATION), endpoint=False)
    x = 0.1 * np.sin(2 * math.pi * FREQ * t)
    sf.write(path, x, SR)


def download_spotify_preview(track_url: str) -> str:
    """Return local path to downloaded preview mp3 for a Spotify track URL.
    Tries Spotipy client credentials flow if SPOTIPY_AVAILABLE and env vars set, otherwise falls back to HTTP scraping of the track page (fragile).
    """
    def extract_spotify_track_id(url_or_uri: str) -> str:
        # Accept forms like:
        #  - https://open.spotify.com/track/<id>
        #  - https://open.spotify.com/track/<id>?si=...
        #  - spotify:track:<id>
        #  - https://play.spotify.com/track/<id>
        if not url_or_uri or not isinstance(url_or_uri, str):
            return ''

        # spotify URI form
        if url_or_uri.startswith('spotify:'):
            parts = url_or_uri.split(':')
            if len(parts) >= 3 and parts[1] == 'track':
                return parts[2]

        parsed = urlparse(url_or_uri)
        netloc = (parsed.netloc or '').lower()
        path = (parsed.path or '')

        # Basic host check to make sure it's a spotify link/host
        if 'spotify' not in netloc and not url_or_uri.startswith('spotify:'):
            return ''

        # path may be like /track/<id> or /embed/track/<id>
        segments = [s for s in path.split('/') if s]
        track_id = ''
        if len(segments) >= 2:
            # find the segment after a 'track' segment if present
            for i, seg in enumerate(segments):
                if seg.lower() == 'track' and i + 1 < len(segments):
                    track_id = segments[i + 1]
                    break
        if not track_id and len(segments) > 0:
            # fallback to last non-empty segment
            track_id = segments[-1]

        # Strip common suffixes/query remnants (defensive)
        track_id = track_id.split('?')[0].split('#')[0].strip()
        return track_id

    track_id = extract_spotify_track_id(track_url)
    if not track_id:
        raise ValueError(f'Not a Spotify track URL/URI or could not extract id from: {track_url!r}')

    preview_url = None

    # Try Spotipy if available. Import inside function to ensure runtime availability.
    try:
        import spotipy
    except Exception as e:
        raise RuntimeError('spotipy must be installed to download Spotify previews') from e

    cid = os.getenv('SPOTIFY_CLIENT_ID')
    csec = os.getenv('SPOTIFY_CLIENT_SECRET')
    if not cid or not csec:
        raise RuntimeError('SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET must be set in environment or .env')

    creds = spotipy.oauth2.SpotifyClientCredentials(client_id=cid, client_secret=csec)
    sp = spotipy.Spotify(auth_manager=creds)

    try:
        meta = sp.track(track_id)
    except Exception as e:
        # include the extracted id in the error for debugging
        raise RuntimeError(f'Error fetching track metadata for id {track_id!r}: {e}') from e

    preview_url = None
    if isinstance(meta, dict):
        preview_url = meta.get('preview_url')
    else:
        # defensive: if Spotipy returned something unexpected
        raise RuntimeError(f'Unexpected track metadata type: {type(meta)}, content: {meta!r}')

    if not preview_url:
        # Try a fallback: the embed page contains a JSON blob with an audioPreview.url
        try:
            embed_url = f'https://open.spotify.com/embed/track/{track_id}'
            headers = {
                'User-Agent': 'Mozilla/5.0 (compatible; run_inference/1.0; +https://example.local)'
            }
            r = requests.get(embed_url, headers=headers, timeout=10)
            r.raise_for_status()
            text = r.text

            # Extract the JSON inside <script id="__NEXT_DATA__" type="application/json"> ... </script>
            import re
            m = re.search(r"<script[^>]*id=\"__NEXT_DATA__\"[^>]*>(.*?)</script>", text, re.S | re.I)
            embedded_json = None
            if m:
                try:
                    embedded_json = json.loads(m.group(1))
                except Exception:
                    embedded_json = None

            def deep_get(d, path):
                cur = d
                try:
                    for key in path:
                        if isinstance(cur, dict):
                            cur = cur.get(key)
                        else:
                            return None
                    return cur
                except Exception:
                    return None

            preview_url = None
            if embedded_json:
                # common path as observed in embed pages
                candidate = deep_get(embedded_json, ['props', 'pageProps', 'state', 'data', 'entity', 'audioPreview', 'url'])
                if candidate:
                    preview_url = candidate

            if preview_url:
                logger.info(f'Found embed preview URL for track {track_id}: {preview_url}')
            else:
                # include some helpful metadata if available
                try:
                    track_name = meta.get('name')
                    artists = [a.get('name') for a in meta.get('artists', [])]
                except Exception:
                    track_name = None
                    artists = None
                raise RuntimeError(
                    f"Track id {track_id!r} has no preview_url (value={None!r})."
                    f" Track name: {track_name!r}, artists: {artists!r}."
                    " Some tracks do not provide 30s preview clips — provide a local audio file or a direct audio URL instead."
                )
        except Exception as e:
            # If the fallback fails, raise a helpful error including the exception
            raise RuntimeError(f'Could not obtain preview URL for track id {track_id!r} via Spotipy or embed fallback: {e}') from e

    tmpfd, tmpname = tempfile.mkstemp(suffix='.mp3')
    os.close(tmpfd)
    logger.info('Downloading preview to {}', tmpname)
    r = requests.get(preview_url, stream=True)
    r.raise_for_status()
    with open(tmpname, 'wb') as f:
        for chunk in r.iter_content(1024 * 64):
            f.write(chunk)
    return tmpname


def resample_to_16k(in_path: str) -> str:
    # Load with soundfile or librosa and resample to 16k; write to a temp wav
    import librosa
    y, sr = librosa.load(in_path, sr=None, mono=True)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    out_fd, out_path = tempfile.mkstemp(suffix='.wav')
    os.close(out_fd)
    sf.write(out_path, y, SR)
    return out_path


def run_on_file(wav_path: str, model):
    wav, sr = sf.read(wav_path)
    if wav.ndim > 1:
        # mix down to mono
        wav = np.mean(wav, axis=1)
    if sr != SR:
        # Resample quickly using librosa
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        sr = SR

    tensor = torch.from_numpy(wav).float().unsqueeze(0)  # (batch, time)
    with torch.no_grad():
        logits = model(tensor)

    logits = logits.cpu().squeeze().numpy()
    # If multiple logits, softmax; if single logit, sigmoid
    if logits.shape == () or (isinstance(logits, float) or logits.ndim == 0):
        # single logit
        logit = float(logits)
        prob = float(torch.sigmoid(torch.tensor(logit)).item())
        result = {"logits": logit, "probability": prob, "method": "sigmoid"}
    else:
        # multiple logits
        import torch as _torch
        _l = _torch.tensor(logits)
        probs = _torch.softmax(_l, dim=-1).cpu().numpy().tolist()
        result = {"logits": logits.tolist(), "probability": probs, "method": "softmax"}

    return result


def _make_cache_key(model_name: str, wav_path: str) -> str:
    """Create a cache key from the model name and the SHA256 of the audio file bytes."""
    h = hashlib.sha256()
    # include model name for model-specific caches
    h.update(model_name.encode('utf-8'))
    # read file in chunks
    with open(wav_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def run_on_file_cached(wav_path: str, model, model_name: str):
    """Run inference with a diskcache-backed cache.

    Requires `diskcache` to be available. If not available, falls back to direct inference.
    """
    key = _make_cache_key(model_name, wav_path)

    if Cache is None:
        logger.warning('diskcache not installed, running without cache')
        result = run_on_file(wav_path, model)
        return {'log': 'inference', 'result': result, '_cached': False}

    cache_dir = os.path.join(os.path.dirname(__file__), '.cache', 'inferences')
    with Cache(cache_dir) as cache:
        cached = cache.get(key, default=None)
        if cached is not None:
            if isinstance(cached, dict):
                cached['_cached'] = True
            return cached

        # Miss: run inference
        result = run_on_file(wav_path, model)
        out = {'log': 'inference', 'result': result, '_cached': False}
        try:
            cache.set(key, out)
        except Exception:
            logger.warning('Failed to write inference cache for key {}', key)
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', nargs='?', default=None, help='Path to audio file or Spotify track URL')
    parser.add_argument('--out', default='sonics_result.json', help='Output JSON file')
    args = parser.parse_args()

    if args.source is None:
        # fallback to generating the test sine
        wav_path = os.path.join(os.path.dirname(__file__), 'test_sine.wav')
        if not os.path.exists(wav_path):
            logger.info('Generating test audio...')
            generate_sine(wav_path)
        else:
            logger.info('Using existing test audio: {}', wav_path)
    else:
        if args.source.startswith('http') and 'spotify' in args.source:
            logger.info('Source is a Spotify URL; downloading preview...')
            preview = download_spotify_preview(args.source)
            logger.info('Downloaded preview to {}', preview)
            wav_path = resample_to_16k(preview)
        elif args.source.startswith('http'):
            # Generic URL — try to download
            logger.info('Downloading audio from URL...')
            tmpfd, tmpname = tempfile.mkstemp(suffix=os.path.splitext(urlparse(args.source).path)[-1] or '.mp3')
            os.close(tmpfd)
            r = requests.get(args.source, stream=True)
            r.raise_for_status()
            with open(tmpname, 'wb') as f:
                for chunk in r.iter_content(1024 * 64):
                    f.write(chunk)
            wav_path = resample_to_16k(tmpname)
        else:
            # Local file
            wav_path = args.source

    logger.info('Importing sonics...')
    from sonics import HFAudioClassifier

    logger.info('Loading model (this will download weights if not cached)...')
    model = HFAudioClassifier.from_pretrained('awsaf49/sonics-spectttra-alpha-120s')

    logger.info('Running inference on {}', wav_path)
    result = run_on_file(wav_path, model)

    out = {
        'input': args.source or 'generated_sine',
        'result': result,
    }

    logger.info('Writing JSON to {}', args.out)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    logger.info(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
