"""Shared helpers for the WP1 download scripts (PLAN.md Phase 3 option (c), PyPSA).

Same conventions as scripts/download_entsoe_generation.py:
- existing files are skipped, never overwritten (sources revise data; delete a file to
  re-download it);
- writes are atomic (temp file + rename), so an interrupted run never leaves a partial
  file that the next run would skip as done;
- a failing item is reported and the others still run (`Failures`).

Every file fetched from a URL is also recorded in data/raw/MANIFEST.jsonl (URL, local
path, UTC retrieval time, size, sha256), so the thesis can state exactly which version of
each source was used.
"""

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

MANIFEST = Path("data/raw/MANIFEST.jsonl")
# Generic client name (no personal details in requests to outside services).
HEADERS = {"User-Agent": "thesis-data-download/1.0 (python-requests)"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(out, url, note=""):
    """Append one provenance line for `out` to the manifest."""
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "path": str(out),
        "url": url,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": Path(out).stat().st_size,
        "sha256": sha256(out),
    }
    if note:
        entry["note"] = note
    with MANIFEST.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def get(url, params=None, timeout=120, retries=3):
    """GET with a few retries on network errors and 5xx/429; returns the Response.

    4xx other than 429 are raised at once (a wrong request does not get better by
    retrying)."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout,
                             allow_redirects=True)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            if code is not None and code < 500 and code != 429:
                raise
            if attempt == retries:
                raise
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries:
                raise
        time.sleep(5 * attempt)


def write_atomic(out, data):
    """Write bytes or str to `out` via a temp file + rename."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    if isinstance(data, str):
        tmp.write_text(data, encoding="utf-8")
    else:
        tmp.write_bytes(data)
    tmp.replace(out)


def save_df_atomic(out, df, **to_csv_kw):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    df.to_csv(tmp, **to_csv_kw)
    tmp.replace(out)


def fetch(url, out, params=None, note="", check=None, timeout=120):
    """Download `url` to `out` unless it exists; record it in the manifest.

    `check(content_bytes)` may raise to reject a response (e.g. an HTML error page
    instead of a CSV); nothing is written then."""
    out = Path(out)
    if out.exists():
        print(f"skip {out} (exists; delete it to re-download)")
        return out
    print(f"downloading {out.name} ...", flush=True)
    r = get(url, params=params, timeout=timeout)
    if check is not None:
        check(r.content)
    write_atomic(out, r.content)
    record(out, r.url, note)
    print(f"saved {out} ({len(r.content):,} bytes)")
    return out


class Failures:
    """Collect failures, keep going, exit non-zero at the end if any."""

    def __init__(self):
        self.items = []

    def run(self, name, fn):
        try:
            fn()
        except Exception as e:  # keep going: one failing item must not block the others
            print(f"FAILED {name}: {type(e).__name__}: {e}")
            self.items.append(name)

    def exit(self):
        import sys
        if self.items:
            sys.exit(f"failed: {self.items} (re-run to retry only these)")
        print("all done")


def not_html(content):
    """Reject an HTML page served instead of a data file."""
    head = content[:512].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        raise ValueError("got an HTML page, not a data file")
