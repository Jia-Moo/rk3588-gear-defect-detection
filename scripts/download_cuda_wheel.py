"""官方大文件下载的可选分段重试工具（仅 Windows CPython 3.12 / cu128）。"""
import concurrent.futures
import hashlib
from pathlib import Path
import time
import urllib.request

URL = "https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp312-cp312-win_amd64.whl"
SHA256 = "2bb8c05d48ba815b316879a18195d53a6472a03e297d971e916753f8e1053d30"
SIZE = 3273024349
CHUNK = 8*1024*1024


def download():
    folder = Path(__file__).resolve().parents[1] / "runs/downloads"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "torch-2.7.1+cu128-cp312-cp312-win_amd64.whl"
    parts = folder / "torch_parts"
    parts.mkdir(exist_ok=True)

    def part(index):
        start, end = index*CHUNK, min(SIZE, (index+1)*CHUNK)-1
        path = parts / f"{index:04d}.part"
        if path.is_file() and path.stat().st_size == end-start+1:
            return index
        for attempt in range(3):
            try:
                req = urllib.request.Request(URL+f"?segment={index}", headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=30) as response:
                    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                        raise IOError("服务器没有返回请求的文件分段")
                    data = response.read()
                if len(data) != end-start+1:
                    raise IOError("文件分段长度不匹配")
                path.write_bytes(data)
                return index
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1)

    count = (SIZE+CHUNK-1)//CHUNK
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        completed = 0
        for future in concurrent.futures.as_completed([executor.submit(part, i) for i in range(count)]):
            future.result()
            completed += 1
            if completed % 20 == 0 or completed == count:
                print(f"download {completed}/{count}", flush=True)
    digest = hashlib.sha256()
    partial = target.with_suffix(".partial")
    with partial.open("wb") as output:
        for i in range(count):
            data = (parts / f"{i:04d}.part").read_bytes()
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != SHA256:
        raise IOError("官方校验和不匹配，禁止安装该文件")
    if target.exists():
        raise FileExistsError(target)
    partial.rename(target)
    print(f"SHA256 OK: {target}", flush=True)


if __name__ == "__main__":
    download()
