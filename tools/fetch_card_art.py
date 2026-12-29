"""Cache card face images for local recognition from the GI TCG asset service."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
import time
import urllib.request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://static-data.piovium.org/api/v5/image/raw/'


def fetch(art, folder):
    dest = folder / (art + '.png')
    if dest.exists():
        return art, True
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + art, timeout=20) as response:
                data = response.read()
            with Image.open(BytesIO(data)) as image:
                image.convert('RGB').save(dest, 'PNG')
            return art, True
        except Exception:
            if attempt < 2:
                time.sleep(attempt + 1)
    return art, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ids', nargs='*', type=int)
    args = parser.parse_args()
    snapshot = ROOT / 'catalog/local-snapshot'
    cards = json.loads((snapshot / 'action_cards.json').read_text(encoding='utf8'))
    arts = sorted({c['art'] for c in cards if args.ids is None or c['id'] in args.ids})
    folder = snapshot / 'card_art'
    folder.mkdir(parents=True, exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(fetch, art, folder) for art in arts]
        for job in as_completed(jobs):
            art, ok = job.result()
            if not ok:
                failed.append(art)
    print(json.dumps(dict(total=len(arts), saved=len(arts)-len(failed), failed=failed)))


if __name__ == '__main__':
    main()
