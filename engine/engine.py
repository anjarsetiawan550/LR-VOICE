import socket, struct, sys
import numpy as np, soundfile as sf
import onnxruntime as ort

# encoder referensi: potong per 10 dtk, rata-ratakan, lalu simpan hasilnya (durasi bebas)
_run, _cache = ort.InferenceSession.run, {}
def run_cached(self, names, feed, *a):
    name = str(getattr(self, "_model_path", "")).replace("\\", "/").split("/")[-1]
    if not name.startswith(("speaker", "gtm")):
        return _run(self, names, feed, *a)
    key = (name, tuple(hash(np.asarray(v).tobytes()) for v in feed.values()))
    if key not in _cache:
        k, v = next(iter(feed.items()))
        if name.startswith("speaker") and v.shape[-1] > 160000:
            parts = [v[..., i:i + 160000] for i in range(0, v.shape[-1], 160000)]
            parts = [p for p in parts if p.shape[-1] >= 16000]
            outs = [_run(self, names, {**feed, k: p}, *a)[0] for p in parts]
            _cache[key] = [np.average(outs, axis=0, weights=[p.shape[-1] for p in parts]).astype(outs[0].dtype)]
        else:
            _cache[key] = _run(self, names, feed, *a)
    return _cache[key]
ort.InferenceSession.run = run_cached
from huggingface_hub import snapshot_download

root = snapshot_download("moonbox-dev/MeanVC2-ONNX", allow_patterns=["int8/*"])
sys.path.insert(0, root + "/int8")
import pipeline
vc = pipeline.MeanVC2(root + "/int8", "120ms", "cpu")

CTX, FADE = 24000, 640  # konteks 1.5 dtk, crossfade 40 ms

def read(c, n):
    b = b""
    while len(b) < n:
        d = c.recv(n - len(b))
        if not d: raise ConnectionError
        b += d
    return b

def serve(c):
    ref = None
    hist, tail = np.zeros(CTX, np.float32), np.zeros(FADE, np.float32)
    while True:
        kind, size = struct.unpack("<ci", read(c, 5))
        data = read(c, size)
        if kind == b"R":
            try:
                x, rsr = sf.read(data.decode(), dtype="float32", always_2d=True)
                x = x.mean(1)
                t = np.arange(int(len(x) * 16000 / rsr)) * (rsr / 16000)
                ref = (np.interp(t, np.arange(len(x)), x).astype(np.float32), 16000)
                _cache.clear()
                vc(np.zeros(CTX, np.float32), 16000, ref[0], ref[1], steps=2, seed=0)
                c.sendall(b"\1")
            except Exception as e:
                print("Referensi gagal:", e); c.sendall(b"\0")
            continue
        x = np.frombuffer(data, np.float32); n = len(x)
        hist = np.concatenate([hist, x])[-CTX:]
        y = np.zeros(n, np.float32)
        if ref is not None and np.sqrt(np.mean(x * x)) > 0.003:
            w, _ = vc(hist, 16000, ref[0], ref[1], steps=2, seed=0)
            w = np.asarray(w, np.float32).reshape(-1)
            w = np.pad(w, (max(0, CTX - len(w)), 0))[-CTX:]
            seg = w[-n - FADE:-FADE].copy()
            r = np.linspace(0, 1, FADE, dtype=np.float32)
            seg[:FADE] = seg[:FADE] * r + tail * (1 - r)
            tail, y = w[-FADE:].copy(), np.clip(seg, -1, 1)
        else:
            tail = np.zeros(FADE, np.float32)
        c.sendall(y.astype(np.float32).tobytes())

s = socket.create_server(("127.0.0.1", 47800))
print("Engine siap di port 47800")
while True:
    c, _ = s.accept()
    with c:
        try: serve(c)
        except ConnectionError: pass
        except Exception as e: print("Error:", repr(e))
