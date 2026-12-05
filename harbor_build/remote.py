"""Range-request file object so pyarrow can read parts of large CDN Parquet files."""
import io, time, requests

CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
_session = requests.Session()


def get(url, headers=None, timeout=120):
    for attempt in range(5):
        try:
            r = _session.get(url, headers=headers or {}, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def listing(folder):
    """[(relative_path, size)] from a CDN folder's _data_file_sizes.txt."""
    out = []
    for line in get(CDN + folder + "/_data_file_sizes.txt").text.splitlines():
        if ".parquet" in line:
            p, n = line.split()
            out.append((folder + "/" + p.removeprefix("./"), int(n)))
    return out


class Remote(io.RawIOBase):
    def __init__(self, rel, size, block=4_000_000):
        self.url, self.size, self.pos, self.block = CDN + rel, size, 0, block
        self.cache = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            lo = i * self.block
            hi = min(self.size, lo + self.block) - 1
            self.cache[i] = get(self.url, {"Range": f"bytes={lo}-{hi}"}).content
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, self.block)
            chunk = self._blk(i)[o:o + n]
            out += chunk; self.pos += len(chunk); n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)
