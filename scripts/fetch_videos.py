"""Fetch the benchmark videos listed in a split file from their public zips (Python stdlib only).

Only the listed members are read out of the remote zip archives on the Hugging
Face Hub (HTTP range requests), so the 100+ GB archives are never downloaded in
full.  Every fetch is idempotent: a file that already exists with the expected
size is skipped.

    python3 scripts/fetch_videos.py --list data/benchmark/train_videos.json --dest data/downloads/videos
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import threading
import time
import zipfile
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HF = "https://huggingface.co/datasets"
REV = {
    "videomme": "lmms-eval/Video-MME/resolve/ead1408f75b618502df9a1d8e0950166bf0a2a0b",
    "mlvu": "sy1998/MLVU_dev/resolve/96207eb9aa7101e2a495dd147684a7e618c79e12",
    "mvbench": "OpenGVLab/MVBench/resolve/230a2d4fac8900333c61754641c7a13e069ac9c6",
}
ZIPS = {
    "videomme": [f"videos_chunked_{i:02d}.zip" for i in range(1, 21)],
    "mlvu": [f"video_part_{i}.zip" for i in range(1, 9)],
}


def _open(req, tries=6):
    for a in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=300)
        except Exception as exc:  # noqa: BLE001
            if a == tries - 1:
                raise
            print(f"  retry {a + 1}: {exc}", file=sys.stderr)
            time.sleep(3 * (a + 1))


def _range(url: str, start: int, end: int) -> bytes:
    for a in range(6):
        try:
            with _open(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            raise IOError(f"short read {len(data)} of {end - start + 1}")
        except Exception as exc:  # noqa: BLE001
            if a == 5:
                raise
            print(f"  retry range {a + 1}: {exc}", file=sys.stderr)
            time.sleep(3 * (a + 1))
    raise RuntimeError("unreachable")


_RESOLVED: dict = {}
_LOCK = threading.Lock()


def _resolve(url: str, fresh: bool = False) -> tuple[str, int]:
    """Final (CDN) URL of a Hub file; cached for 20 minutes to stay under the Hub's rate limit."""
    with _LOCK:
        hit = _RESOLVED.get(url)
        if hit and not fresh and time.time() - hit[2] < 1200:
            return hit[0], hit[1]
        with _open(urllib.request.Request(url, method="HEAD")) as r:
            _RESOLVED[url] = (r.geturl(), int(r.headers["Content-Length"]), time.time())
        return _RESOLVED[url][0], _RESOLVED[url][1]


def zip_index(url: str, cache: Path) -> dict:
    """Central directory of a remote zip: name -> (method, csize, usize, local header offset)."""
    if cache.exists():
        return json.loads(cache.read_text())
    final, total = _resolve(url)
    tail = _range(final, max(0, total - 65558), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    n = struct.unpack("<H", tail[i + 10:i + 12])[0]
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    j = tail.rfind(b"PK\x06\x06")
    if j >= 0:
        n, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    cd = _range(final, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nl].decode("utf-8", "replace")
        extra = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals, k = extra[q + 4:q + 4 + hl], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]
                    k += 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack("<Q", vals[k:k + 8])[0]
            q += 4 + hl
        if not name.endswith("/"):
            out[name] = [method, csize, usize, lho]
        p += 46 + nl + el + cl
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"url": url, "members": out}))
    return {"url": url, "members": out}


def extract(url: str, member: list, dst: Path) -> None:
    method, csize, usize, off = member
    if dst.exists() and dst.stat().st_size == usize:
        return
    if method not in (0, 8):
        raise ValueError(f"unsupported zip method {method}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(6):
        try:
            final, _ = _resolve(url, fresh=attempt > 0)
            head = _range(final, off, off + 29)
            nl, el = struct.unpack("<HH", head[26:30])
            start = off + 30 + nl + el
            written = 0
            dec = zlib.decompressobj(-15) if method == 8 else None
            with tmp.open("wb") as fh:
                if csize:
                    req = urllib.request.Request(final, headers={"Range": f"bytes={start}-{start + csize - 1}"})
                    with _open(req) as r:
                        while True:
                            block = r.read(1 << 22)
                            if not block:
                                break
                            out = dec.decompress(block) if dec else block
                            fh.write(out)
                            written += len(out)
                    if dec:
                        out = dec.flush()
                        fh.write(out)
                        written += len(out)
            if written != usize:
                raise IOError(f"{dst.name}: size {written} != {usize}")
            os.replace(tmp, dst)
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == 5:
                raise
            print(f"  retry {dst.name} ({attempt + 1}): {exc}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))


WHOLE = {"star", "data0613", "clevrer", "sta", "scene_qa", "vlnqa", "ssv2_video", "Moments_in_Time_Raw",
         "FunQA_test", "tvqa"}  # MVBench archives small enough to fetch whole (one request each)


def fetch_whole(url: str, dst: Path) -> Path:
    final, total = _resolve(url)
    if dst.exists() and dst.stat().st_size == total:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(6):
        try:
            final, total = _resolve(url, fresh=attempt > 0)
            with _open(urllib.request.Request(final)) as r, tmp.open("wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 22)
            if tmp.stat().st_size != total:
                raise IOError("short download")
            os.replace(tmp, dst)
            return dst
        except Exception as exc:  # noqa: BLE001
            if attempt == 5:
                raise
            print(f"  retry {dst.name} ({attempt + 1}): {exc}", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
    return dst


def plan(videos: list[dict], index_dir: Path, dest: Path) -> list[tuple[str, list, Path]]:
    jobs = []
    # VideoMME and MLVU: locate each file in the chunked archives.
    for bench, members_prefix in (("videomme", "data/"), ("mlvu", "")):
        need = {v["file"] for v in videos if v["bench"] == bench}
        if not need:
            continue
        found = {}
        for z in ZIPS[bench]:
            url = f"{HF}/{REV[bench]}/{z}"
            idx = zip_index(url, index_dir / bench / f"{z}.json")
            for name, mem in idx["members"].items():
                base = os.path.basename(name)
                if base in need and base not in found:
                    found[base] = (url, mem)
        missing = need - set(found)
        if missing:
            raise SystemExit(f"{bench}: {len(missing)} videos not found in the archives, e.g. {sorted(missing)[:3]}")
        for base, (url, mem) in found.items():
            jobs.append((url, mem, dest / bench / base))
    # MVBench: one archive per source dataset; Charades clips missing from star.zip are in data0613.zip.
    mv = [v for v in videos if v["bench"] == "mvbench"]
    def present(v: dict) -> bool:
        path = dest / "mvbench" / v["file"]
        return path.is_dir() and any(path.iterdir()) if v["kind"] == "frames" else path.exists()

    whole = sorted({v["zip"] for v in mv if not present(v)} & WHOLE)
    if "star" in whole:
        whole.append("data0613")
    for zname in whole:
        zpath = fetch_whole(f"{HF}/{REV['mvbench']}/video/{zname}.zip", index_dir.parent / ".zips" / f"{zname}.zip")
        print(f"  extracting from {zname}.zip", flush=True)
        with zipfile.ZipFile(zpath) as zf:
            names = set(zf.namelist())
            for v in (x for x in mv if x["zip"] == zname or (zname == "data0613" and x["zip"] == "star")):
                if v["kind"] == "frames":
                    prefix = v["file"].rstrip("/") + "/"
                    hits = [n for n in names if n.startswith(prefix) and not n.endswith("/")]
                else:
                    cand = v["file"] if zname != "data0613" else "data0613/" + v["file"]
                    hits = [cand] if cand in names else []
                for n in hits:
                    out = dest / "mvbench" / (n[len("data0613/"):] if zname == "data0613" else n)
                    if not out.exists() or out.stat().st_size != zf.getinfo(n).file_size:
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(n) as src, out.open("wb") as fh:
                            shutil.copyfileobj(src, fh, 1 << 22)
        zpath.unlink()  # the archive also holds videos of the other split; keep only the listed ones
    for v in (x for x in mv if x["zip"] in WHOLE):
        if not present(v):
            raise SystemExit(f"mvbench: {v['file']} not found in its archive")
    for zname in sorted({v["zip"] for v in mv} - WHOLE):
        url = f"{HF}/{REV['mvbench']}/video/{zname}.zip"
        idx = zip_index(url, index_dir / "mvbench" / f"{zname}.json")["members"]
        alt = None
        for v in (x for x in mv if x["zip"] == zname):
            if v["kind"] == "frames":
                prefix = v["file"].rstrip("/") + "/"
                hits = [n for n in idx if n.startswith(prefix)]
                if not hits:
                    raise SystemExit(f"mvbench: no frames for {v['file']}")
                jobs += [(url, idx[n], dest / "mvbench" / n) for n in hits]
            elif v["file"] in idx:
                jobs.append((url, idx[v["file"]], dest / "mvbench" / v["file"]))
            else:
                if alt is None:
                    alt_url = f"{HF}/{REV['mvbench']}/video/data0613.zip"
                    alt = zip_index(alt_url, index_dir / "mvbench" / "data0613.zip.json")["members"]
                name = "data0613/" + v["file"]
                if name not in alt:
                    raise SystemExit(f"mvbench: {v['file']} not found")
                jobs.append((alt_url, alt[name], dest / "mvbench" / v["file"]))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    videos = json.loads(args.list.read_text())
    index_dir = args.dest / ".zip_index"
    jobs = plan(videos, index_dir, args.dest)
    todo = [j for j in jobs if not (j[2].exists() and j[2].stat().st_size == j[1][2])]
    total = sum(j[1][1] for j in todo)
    print(f"{args.list}: {len(jobs)} files, {len(todo)} to fetch ({total / 1e9:.1f} GB compressed)", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(extract, *j): j for j in todo}
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
