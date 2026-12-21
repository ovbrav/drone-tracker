"""Download the demo clips listed in clips/clips.json (480p, from Wikimedia Commons) into clips/.

    python scripts/download_clips.py
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

CLIPS = Path(__file__).resolve().parent.parent / "clips"


def fetch(url: str, tries: int = 4) -> bytes:
    """Download, waiting and retrying when Wikimedia rate-limits us (HTTP 429)."""
    req = urllib.request.Request(url, headers={"User-Agent": "dronetrack-clip-downloader/0.1"})
    for left in range(tries - 1, -1, -1):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or not left:
                raise
            after = e.headers.get("Retry-After", "")
            wait = int(after) if after.isdigit() else 10
            print(f"     rate-limited, retrying in {wait} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def main() -> None:
    failed = []
    for c in json.loads((CLIPS / "clips.json").read_text()):
        dest = CLIPS / c["file"]
        if dest.exists():
            print(f"have {dest.name}")
            continue
        print(f"get  {dest.name}  ({c['license']}, {c['author']})")
        try:
            dest.write_bytes(fetch(c["download"]))
        except urllib.error.HTTPError as e:
            failed.append(dest.name)
            print(f"     failed: HTTP {e.code}")
    if failed:
        raise SystemExit(f"Not downloaded: {', '.join(failed)}. Wait a few minutes and run this again.")


if __name__ == "__main__":
    main()
