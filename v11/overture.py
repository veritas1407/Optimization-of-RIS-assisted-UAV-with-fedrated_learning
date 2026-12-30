"""Real buildings for any place on Earth, from Overture Maps (free, no account).

Overture publishes 2.5 billion buildings as Parquet files on a public bucket. Only the parts that touch
the wanted square are read: first the index of all files (once per release, about a minute, then
cached), then a few megabytes per place. Data: (c) OpenStreetMap contributors and others, ODbL,
https://docs.overturemaps.org/attribution/.
"""
from __future__ import annotations

import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
CACHE = Path.home() / ".cache" / "ris-uav"


def _get(url, headers=None, params=None, tries=4):
    import requests
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=90)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def _list(prefix, delimiter=None):
    out, token = [], None
    while True:
        p = {"list-type": "2", "prefix": prefix}
        if delimiter:
            p["delimiter"] = delimiter
        if token:
            p["continuation-token"] = token
        t = _get(BUCKET, params=p).text
        if delimiter:
            out += re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>", t)
        else:
            out += [(k, int(z)) for k, z in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", t)]
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            return out
        token = m.group(1).replace("&amp;", "&")


class _Remote(io.RawIOBase):
    """A file on the bucket, read in ranges."""

    def __init__(self, key, size):
        self.url, self.size, self.at, self.parts = BUCKET + key, size, 0, []

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, n, whence=0):
        self.at = n + (0, self.at, self.size)[whence]
        return self.at

    def load(self, a, b):
        self.parts.append((a, _get(self.url, {"Range": f"bytes={a}-{b - 1}"}).content))

    def read(self, n=-1):
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        a, b = self.at, self.at + n
        if n <= 0:
            return b""
        for s, c in self.parts:
            if s <= a and b <= s + len(c):
                self.at = b
                return c[a - s:b - s]
        self.load(a, b)
        self.at = b
        return self.parts[-1][1]


def _open(key, size):
    import pyarrow.parquet as pq
    f = _Remote(key, size)
    f.load(max(size - 1_000_000, 0), size)
    return pq.ParquetFile(f), f


def _index_file(kz):
    key, size = kz
    m = _open(key, size)[0].metadata
    names = [m.row_group(0).column(c).path_in_schema for c in range(m.num_columns)]
    c = [names.index(f"bbox.{k}") for k in ("xmin", "ymin", "xmax", "ymax")]
    rows = []
    for g in range(m.num_row_groups):
        st = [m.row_group(g).column(i).statistics for i in c]
        rows.append([round(v, 5) for v in (st[0].min, st[1].min, st[2].max, st[3].max)])
    return key, size, rows


def index(release=None, log=print):
    release = release or sorted(_list("release/", "/"))[-1].split("/")[1]
    f = CACHE / f"{release}.json"
    if f.exists():
        return json.loads(f.read_text())
    files = [x for x in _list(f"release/{release}/theme=buildings/type=building/") if x[0].endswith(".parquet")]
    log(f"reading the index of {len(files)} files of Overture release {release} (once)")
    with ThreadPoolExecutor(16) as ex:
        out = {"release": release, "files": list(ex.map(_index_file, files))}
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def fetch(lat, lon, size=600.0, release=None, log=print):
    """Buildings touching a square of ``size`` metres: [{"polygon": [[x, y], ...], "height", "known", ...}].

    Coordinates are metres east and north of the square's south-west corner."""
    import numpy as np
    import pyarrow.compute as pc
    from shapely import wkb
    ky = 111_132.95 - 559.85 * math.cos(2 * math.radians(lat))
    kx = 111_412.84 * math.cos(math.radians(lat)) - 93.5 * math.cos(3 * math.radians(lat))
    h = size / 2
    box = (lon - h / kx, lat - h / ky, lon + h / kx, lat + h / ky)
    ix = index(release, log)
    want = [(k, z, g) for k, z, rows in ix["files"] for g, r in enumerate(rows)
            if r[0] <= box[2] and r[2] >= box[0] and r[1] <= box[3] and r[3] >= box[1]]
    out = []
    for key, z, g in want:
        pf, raw = _open(key, z)
        have = set(pf.schema_arrow.names)
        cols = [c for c in ("geometry", "bbox", "height", "num_floors", "facade_material", "class",
                            "is_underground") if c in have]
        t = pf.read_row_group(g, columns=cols)
        b = t["bbox"].combine_chunks()
        f = lambda n: pc.struct_field(b, n)                                        # noqa: E731
        keep = pc.and_(pc.and_(pc.less_equal(f("xmin"), box[2]), pc.greater_equal(f("xmax"), box[0])),
                       pc.and_(pc.less_equal(f("ymin"), box[3]), pc.greater_equal(f("ymax"), box[1])))
        for r in t.filter(keep).to_pylist():
            if r.get("is_underground"):
                continue
            geo = wkb.loads(r["geometry"])
            height, floors = r.get("height"), r.get("num_floors")
            for p in getattr(geo, "geoms", [geo]):
                xy = np.array(p.exterior.coords)[:, :2]
                xy = np.stack([(xy[:, 0] - box[0]) * kx, (xy[:, 1] - box[1]) * ky], 1)
                out.append({"polygon": xy.round(2).tolist(), "known": height is not None or floors is not None,
                            "height": float(height or (floors or 0) * 3.2 or 0) or None,
                            "material": r.get("facade_material"), "class": r.get("class")})
    return {"lat": lat, "lon": lon, "size": size, "release": ix["release"], "buildings": out}
