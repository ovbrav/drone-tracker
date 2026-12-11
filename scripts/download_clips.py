"""Download the demo clips listed in clips/clips.json (480p, from Wikimedia Commons) into clips/.

    python scripts/download_clips.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

CLIPS = Path(__file__).resolve().parent.parent / "clips"


def main() -> None:
    for c in json.loads((CLIPS / "clips.json").read_text()):
        dest = CLIPS / c["file"]
        if dest.exists():
            print(f"have {dest.name}")
            continue
        print(f"get  {dest.name}  ({c['license']}, {c['author']})")
        req = urllib.request.Request(c["download"], headers={"User-Agent": "dronetrack-clip-downloader/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())


if __name__ == "__main__":
    main()
