#!/usr/bin/env python3
"""8 线程断点续传下载 SM8850 NPU 模型 gemma-4-E2B-it_SM8850.litertlm"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://huggingface.co/mortenfc/gemma-4-litert-npu/resolve/main/gemma-4-E2B-it_SM8850.litertlm"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "sm8850_npu_model.litertlm")
WORKERS = 8
CHUNK = 1024 * 1024  # 1MB per read

def resolve_url_and_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.geturl(), int(resp.headers.get("Content-Length", "0"))

def download_range(final_url, part_path, start, end, idx):
    existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    cur = start + existing
    if cur > end:
        return
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                final_url,
                headers={"Range": f"bytes={cur}-{end}", "User-Agent": "curl/8.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "ab") as f:
                while True:
                    buf = resp.read(CHUNK)
                    if not buf:
                        break
                    f.write(buf)
                    cur += len(buf)
            if cur > end:
                return
        except Exception as e:
            print(f"[part {idx}] retry {attempt+1}: {e}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"part {idx} failed")

def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    final_url, total = resolve_url_and_size(URL)
    print(f"Total size: {total / (1024*1024):.1f} MB, workers={WORKERS}", flush=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) == total:
        print("Already downloaded!", flush=True)
        return

    part_size = (total + WORKERS - 1) // WORKERS
    parts = []
    for i in range(WORKERS):
        s = i * part_size
        e = min(total - 1, (i + 1) * part_size - 1)
        if s <= e:
            parts.append((i, f"{OUT}.part{i}", s, e))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(download_range, final_url, p, s, e, i) for i, p, s, e in parts]
        while any(not f.done() for f in futs):
            done_bytes = sum(os.path.getsize(p) for _, p, _, _ in parts if os.path.exists(p))
            elapsed = max(time.time() - t0, 1.0)
            speed = done_bytes / (1024 * 1024) / elapsed
            pct = done_bytes * 100.0 / total
            print(f"Progress: {pct:5.1f}% ({done_bytes/(1024*1024):.1f}/{total/(1024*1024):.1f} MB) | {speed:.2f} MB/s", flush=True)
            time.sleep(10)
        for f in futs:
            f.result()

    print("Merging parts...", flush=True)
    with open(OUT, "wb") as out_f:
        for _, p, _, _ in parts:
            with open(p, "rb") as pf:
                while True:
                    b = pf.read(8 * 1024 * 1024)
                    if not b:
                        break
                    out_f.write(b)
            os.remove(p)
    print(f"DONE: {OUT} ({os.path.getsize(OUT)/(1024*1024):.1f} MB)", flush=True)

if __name__ == "__main__":
    main()
