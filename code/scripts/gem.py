"""Minimal Gemini REST client with disk cache, key rotation, retries and thread pool."""
import json, os, time, hashlib, threading, random
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

KEYS = [k for k in os.environ.get("GEMINI_KEYS", "").split(",") if k]
URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={k}"
VERTEX_PROJECT = os.environ.get("VERTEX_PROJECT", "")
VURL = "https://aiplatform.googleapis.com/v1/projects/{p}/locations/global/publishers/google/models/{m}:generateContent"
_tok = {"t": None, "ts": 0}


def _vertex_token():
    import subprocess
    with _lock:
        if _tok["t"] is None or time.time() - _tok["ts"] > 1800:
            env = {k: v for k, v in os.environ.items() if k != "CLOUDSDK_AUTH_ACCESS_TOKEN"}
            _tok["t"] = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True, env=env).stdout.strip()
            _tok["ts"] = time.time()
        return _tok["t"]
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)
_lock = threading.Lock()
_ki = [0]
LOG = "out/api_calls.jsonl"


def _key():
    with _lock:
        _ki[0] = (_ki[0] + 1) % len(KEYS)
        return KEYS[_ki[0]]


def call(prompt, model, temperature=0.0, json_mode=True, tag="", max_retries=8, seed=None):
    h = hashlib.sha256(json.dumps([prompt, model, temperature, json_mode, seed]).encode()).hexdigest()
    path = os.path.join(CACHE_DIR, h + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["text"]
    cfg = {"temperature": temperature}
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    if seed is not None:
        cfg["seed"] = seed
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg}
    err = None
    for attempt in range(max_retries):
        try:
            if VERTEX_PROJECT:
                r = requests.post(VURL.format(p=VERTEX_PROJECT, m=model), json=body, timeout=180,
                                  headers={"Authorization": "Bearer " + _vertex_token()})
                if r.status_code == 401:
                    _tok["t"] = None
            else:
                r = requests.post(URL.format(m=model, k=_key()), json=body, timeout=180)
            if r.status_code == 200:
                d = r.json()
                parts = d["candidates"][0]["content"].get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                with open(path, "w") as f:
                    json.dump({"text": text, "model": model, "usage": d.get("usageMetadata"),
                               "modelVersion": d.get("modelVersion"), "tag": tag,
                               "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
                with _lock, open(LOG, "a") as f:
                    f.write(json.dumps({"tag": tag, "model": model, "modelVersion": d.get("modelVersion"),
                                        "usage": d.get("usageMetadata"),
                                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
                return text
            err = f"{r.status_code} {r.text[:200]}"
        except Exception as e:  # network / parse
            err = repr(e)[:200]
        time.sleep(min(60, 2 ** attempt + random.random() * 3))
    raise RuntimeError(f"failed after retries: {err}")


def parse_json(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:]
    try:
        return json.loads(t)
    except Exception:
        s, e = t.find("["), t.rfind("]")
        if s >= 0 and e > s:
            return json.loads(t[s:e + 1])
        s, e = t.find("{"), t.rfind("}")
        return json.loads(t[s:e + 1])


def pmap(fn, items, workers=12, desc=""):
    out = [None] * len(items)
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fu in as_completed(futs):
            i = futs[fu]
            try:
                out[i] = fu.result()
            except Exception as e:
                out[i] = {"__error__": repr(e)[:300]}
            done += 1
            if done % max(1, len(items) // 20) == 0 or done == len(items):
                print(f"[{desc}] {done}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    return out
