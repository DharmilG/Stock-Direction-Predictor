"""Download prebuilt llama-server (CUDA) into Ollama's expected lib path."""

import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import requests

ASSETS = [
    "https://github.com/ggml-org/llama.cpp/releases/download/b13146/llama-b13146-bin-win-cuda-13.5-x64.zip",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13146/cudart-llama-bin-win-cuda-13.5-x64.zip",
]
DEST = Path(r"C:\Users\Ronny\AppData\Local\Programs\Ollama\lib\ollama")
DEST.mkdir(parents=True, exist_ok=True)
TMP = Path("data/v24_tmp")
TMP.mkdir(parents=True, exist_ok=True)

for url in ASSETS:
    name = url.rsplit("/", 1)[-1]
    path = TMP / name
    if not path.exists() or path.stat().st_size < 1e6:
        print("downloading", name, flush=True)
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
    print(name, path.stat().st_size // (1024 * 1024), "MB; extracting ...", flush=True)
    with zipfile.ZipFile(path) as z:
        z.extractall(DEST)

server = DEST / "llama-server.exe"
print("llama-server present:", server.exists(), server)
if server.exists():
    # show the neighbouring DLLs the binary will need
    dlls = sorted(p.name for p in DEST.glob("*.dll"))
    print("dlls:", dlls[:20], "... total", len(dlls))