#!/usr/bin/env python
"""List your Spotify "Liked Songs" (saved tracks) and save to JSON.

Requires environment variables (or .env):
  SPOTIPY_CLIENT_ID or SPOTIFY_CLIENT_ID
  SPOTIPY_CLIENT_SECRET or SPOTIFY_CLIENT_SECRET
  SPOTIPY_REDIRECT_URI or SPOTIFY_REDIRECT_URI

Usage:
  python list_spotify_liked.py

If headless, the script will print the auth URL and prompt you to paste the redirect URL.
"""
import os
import sys
import json
import argparse
import time
from datetime import datetime
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

logger.remove()
log_level = (os.getenv('LOG_LEVEL') or 'INFO').upper()
logger.add(sys.stderr, level=log_level)

try:
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
except Exception as e:
    logger.error('spotipy is not installed or failed to import: {}', e)
    logger.error('Install with: pip install spotipy python-dotenv')
    sys.exit(2)


def check_env():
    cid = os.getenv('SPOTIPY_CLIENT_ID') or os.getenv('SPOTIFY_CLIENT_ID')
    csec = os.getenv('SPOTIPY_CLIENT_SECRET') or os.getenv('SPOTIFY_CLIENT_SECRET')
    redirect = os.getenv('SPOTIPY_REDIRECT_URI') or os.getenv('SPOTIFY_REDIRECT_URI')
    return cid, csec, redirect


def fetch_liked_tracks(sp):
    items = []
    limit = 50
    offset = 0
    while True:
        resp = sp.current_user_saved_tracks(limit=limit, offset=offset)
        for entry in resp.get('items', []):
            added_at = entry.get('added_at')
            track = entry.get('track') or {}
            track_obj = {
                'id': track.get('id'),
                'name': track.get('name'),
                'artists': [a.get('name') for a in track.get('artists', [])],
                'album': track.get('album', {}).get('name'),
                'duration_ms': track.get('duration_ms'),
                'added_at': added_at,
            }
            items.append(track_obj)
        if len(resp.get('items', [])) < limit:
            break
        offset += limit
    return items


def main():
    parser = argparse.ArgumentParser(description='List Spotify liked tracks and optionally submit track ids to an inference URL')
    parser.add_argument('--url', '-u', help='Inference URL to submit each track id to (e.g. http://host:8000/infer)')
    parser.add_argument('--delay', '-d', type=float, default=0.0, help='Delay (seconds) between requests to rate limit')
    parser.add_argument('--timeout', '-T', type=float, default=float(os.getenv('SPOTIFY_REQUEST_TIMEOUT') or 60.0), help='Request timeout in seconds for Spotify and inference requests (default: 60)')
    parser.add_argument('--threshold', '-t', type=float, default=0.8, help='Probability threshold to warn (default: 0.8)')
    parser.add_argument('--input-file', '-i', default='spotify_liked_tracks.json', help='Path to JSON file of tracks to read instead of fetching')
    parser.add_argument('--no-fetch', action='store_true', help='Do not fetch from Spotify; read from --input-file')
    args = parser.parse_args()

    tracks = None

    # If user requested to read from file (or no-fetch), try to load the JSON first.
    if args.no_fetch or os.path.exists(args.input_file):
        try:
            with open(args.input_file, 'r', encoding='utf-8') as f:
                tracks = json.load(f)
            logger.info('Loaded {} tracks from {}', len(tracks), args.input_file)
        except Exception as e:
            logger.warning('Failed to read input file {}: {}', args.input_file, e)
            tracks = None

    # If we didn't load tracks from file, attempt to fetch from Spotify
    if tracks is None:
        cid, csec, redirect = check_env()
        if not cid or not csec or not redirect:
            logger.error('Missing Spotify credentials. Please set SPOTIPY_CLIENT_ID, SPOTIPY_CLIENT_SECRET and SPOTIPY_REDIRECT_URI (or SPOTIFY_... variants)')
            sys.exit(1)

        scope = 'user-library-read playlist-read-private playlist-read-collaborative'

        auth_manager = SpotifyOAuth(client_id=cid, client_secret=csec, redirect_uri=redirect, scope=scope)
        sp = None

        try:
            # pass requests_timeout so underlying requests calls use a longer timeout
            sp = spotipy.Spotify(auth_manager=auth_manager, requests_timeout=args.timeout)
            user = sp.current_user()
        except Exception:
            # If interactive auth required, prompt the user for the redirect URL
            logger.info('Interactive authorization required. Open the URL below in a browser and paste the full redirect URL after approval.')
            auth_url = auth_manager.get_authorize_url()
            logger.info('\nAuthorize URL:\n')
            logger.info(auth_url)
            redirect_response = input('\nEnter the URL you were redirected to: ').strip()
            try:
                token_info = auth_manager.get_access_token(redirect_response)
            except Exception as e2:
                logger.error('Failed to obtain token from redirect URL: {}', e2)
                sys.exit(3)
            sp = spotipy.Spotify(auth=token_info['access_token'], requests_timeout=args.timeout)
            user = sp.current_user()

        logger.info("Logged in as: {} (id={})", user.get('display_name'), user.get('id'))

        logger.info('Fetching saved tracks (this may take a while if you have many)...')
        tracks = fetch_liked_tracks(sp)
        logger.info('Found {} saved tracks', len(tracks))

        out_path = args.input_file
        try:
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(tracks, f, indent=2, ensure_ascii=False)
            logger.info('Saved liked tracks to {}', out_path)
        except Exception as e:
            logger.error('Failed to write JSON: {}', e)

    # Ensure tracks is a list
    if not isinstance(tracks, list):
        logger.error('No tracks available to process')
        sys.exit(2)

    # Sort by added_at most recent first
    def parse_added_at(item):
        a = item.get('added_at')
        if not a:
            return datetime.min
        try:
            # handle trailing Z
            if a.endswith('Z'):
                a2 = a.replace('Z', '+00:00')
            else:
                a2 = a
            return datetime.fromisoformat(a2)
        except Exception:
            return datetime.min

    tracks.sort(key=parse_added_at, reverse=True)

    # If a URL was provided, submit each track id
    if args.url:
        try:
            import requests
        except Exception:
            logger.error('requests library is required to submit to URL. Install with: pip install requests')
            sys.exit(4)

        logger.info('Submitting track ids to {} (delay={}s, warn_threshold={})', args.url, args.delay, args.threshold)
        for idx, tr in enumerate(tracks, 1):
            tid = tr.get('id')
            if not tid:
                logger.debug('Skipping track with no id: {}', tr.get('name'))
                continue
            try:
                resp = requests.get(args.url, params={'track_id': tid}, timeout=args.timeout)
                resp.raise_for_status()
                j = resp.json()
            except Exception as e:
                logger.error('Request failed for track {} ({}): {}', tr.get('name'), tid, e)
                j = None

            # Print a compact result line
            if isinstance(j, dict):
                prob = None
                try:
                    prob = j.get('result', {}).get('probability') if isinstance(j.get('result'), dict) else None
                except Exception:
                    prob = None
                logger.debug('[{}/{}] {} ({}) -> {}', idx, len(tracks), tr.get('name'), tid, j)
                if prob is not None:
                    try:
                        prob_f = float(prob)
                        if prob_f > args.threshold:
                            logger.warning('High probability for {} ({}): {} > {}', tr.get('name'), tid, prob_f, args.threshold)
                    except Exception:
                        pass
            else:
                logger.debug('[{}/{}] {} ({}) -> [non-json response]', idx, len(tracks), tr.get('name'), tid)

            if args.delay and idx != len(tracks):
                time.sleep(max(0.0, args.delay))

    else:
        # No URL provided; print a short summary of top N recent tracks
        logger.info('No URL provided; printing {} most recent tracks', min(20, len(tracks)))
        for tr in tracks[:20]:
            logger.info('{} - {} ({})', tr.get('added_at'), tr.get('name'), ', '.join(tr.get('artists', []) or []))


if __name__ == '__main__':
    main()
