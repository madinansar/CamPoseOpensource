"""Extract selected files from a large zip on Google Drive (or any URL / local path) without downloading all of it.

Reads the zip's table of contents and then only the bytes of the requested members (HTTP range requests),
writing each one flat into --out_dir. Files that already exist there are skipped.

usage:
  python policy_robosuite/tools/fetch_zip_members.py --drive_id <file id> --out_dir DIR --match 03000.pt 20000.pt
  python policy_robosuite/tools/fetch_zip_members.py --path big.zip --out_dir DIR --match 03000.pt
  add --list to only print the contents.
"""
import argparse
import io
import os
import shutil
import sys
import urllib.request
import zipfile

UA = {"User-Agent": "Mozilla/5.0"}


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"}), timeout=60) as r:
            if r.status != 206:
                raise SystemExit(f"server does not support range requests (HTTP {r.status}); download the zip instead")
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--drive_id", help="Google Drive file id of a zip shared as 'anyone with the link'")
    src.add_argument("--url")
    src.add_argument("--path")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--match", nargs="*", default=[], help="extract members whose name ends with any of these")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.path:
        fobj = open(a.path, "rb")
    else:
        url = a.url or f"https://drive.usercontent.google.com/download?id={a.drive_id}&export=download&confirm=t"
        fobj = io.BufferedReader(HTTPRangeFile(url), buffer_size=8 << 20)
    z = zipfile.ZipFile(fobj)
    members = [i for i in z.infolist() if not i.is_dir()]
    if a.list or not a.match:
        for i in members:
            print(f"{i.file_size / 1e6:9.1f} MB  {i.filename}")
        return
    todo = [i for i in members if any(i.filename.endswith(m) for m in a.match)]
    missing = [m for m in a.match if not any(i.filename.endswith(m) for i in todo)]
    if missing:
        sys.exit(f"not in the zip: {missing}")
    os.makedirs(a.out_dir, exist_ok=True)
    for i in todo:
        out = os.path.join(a.out_dir, os.path.basename(i.filename))
        if os.path.exists(out) and os.path.getsize(out) == i.file_size:
            print("exists:", out)
            continue
        with z.open(i) as src_f, open(out + ".part", "wb") as dst:
            shutil.copyfileobj(src_f, dst, 8 << 20)        # zipfile checks the CRC at the end
        os.replace(out + ".part", out)
        print(f"extracted {i.file_size / 1e6:.0f} MB -> {out}", flush=True)


if __name__ == "__main__":
    main()
