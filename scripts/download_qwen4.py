#!/usr/bin/env python3
"""Download a ModelScope model repo with parallel, resumable curl transfers.

Usage:
    python3 scripts/download_qwen4.py --repo Qwen/Qwen4-35B-A3B \
        --local-dir /data/models/Qwen4-35B-A3B --jobs 8
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request


def list_files(repo: str, revision: str) -> list[tuple[str, int]]:
    files: list[tuple[str, int]] = []
    page = 1
    while True:
        url = (
            f"https://modelscope.cn/api/v1/models/{repo}/repo/files?"
            f"Revision={revision}&Root=&PageSize=200&PageNumber={page}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)["Data"]
        for f in data["Files"]:
            if f.get("Type") == "blob":
                files.append((f["Path"], int(f["Size"])))
        if not data.get("HasNext") or not data.get("NextMarker"):
            break
        page += 1
    return files


def download_one(args: tuple[str, int, str, str, str]) -> bool:
    path, size, repo, revision, local_dir = args
    out = os.path.join(local_dir, path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out) == size:
        print(f"SKIP {path}", flush=True)
        return True
    quoted = urllib.parse.quote(path, safe="/")
    url = f"https://modelscope.cn/models/{repo}/resolve/{revision}/{quoted}"
    for attempt in range(1, 6):
        cmd = [
            "curl", "-fsSL", "--retry", "3", "--retry-delay", "3", "-C", "-",
            "-o", out, url,
        ]
        rc = subprocess.run(cmd).returncode
        if rc == 0 and os.path.exists(out) and os.path.getsize(out) == size:
            print(f"DONE {path} {size}", flush=True)
            return True
        print(f"RETRY {path} attempt={attempt} rc={rc}", flush=True)
        time.sleep(3)
    print(f"FAIL {path}", flush=True)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision", default="master")
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    files = list_files(args.repo, args.revision)
    total = sum(s for _, s in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB -> {args.local_dir}", flush=True)
    os.makedirs(args.local_dir, exist_ok=True)
    # small files first so configs/tokenizer are available immediately
    files.sort(key=lambda x: x[1])
    tasks = [(p, s, args.repo, args.revision, args.local_dir) for p, s in files]
    ok = True
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for result in pool.map(download_one, tasks):
            ok = ok and result
    print("ALL_DONE" if ok else "SOME_FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
