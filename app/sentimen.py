"""Sentimen ulasan (positif / netral / negatif): TF-IDF + LinearSVC, dilatih di SmSA (IndoNLU, MIT).
Modul ini berdiri sendiri (router sendiri, auth sendiri) supaya tidak mengganggu endpoint lain.
Model dimuat sekali saat start; kalau gagal, service tetap hidup dan endpoint mengembalikan 503."""
import hmac, logging, numpy as np, joblib
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from . import config

log = logging.getLogger("ae.sentimen")
router = APIRouter()
STATE = {"bundle": None, "error": None}
LABEL_ID = {"positive": "positif", "neutral": "netral", "negative": "negatif"}

def load():
    """Muat model. Tidak melempar error: kegagalan dicatat di STATE."""
    try:
        b = joblib.load(config.SENTIMEN_MODEL_PATH)
        STATE["bundle"], STATE["error"] = b, None
    except Exception as e:
        STATE["bundle"], STATE["error"] = None, type(e).__name__
        log.error("model sentimen gagal dimuat: %s", STATE["error"])

def _err(status, code, message):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

def _auth_ok(request: Request) -> bool:
    expected = config.internal_key()
    if not expected: return True  # mode dev: tanpa kunci (sama seperti endpoint lain)
    got = request.headers.get("X-Internal-Key", "")
    return hmac.compare_digest(got.encode(), expected.encode())

def predict_batch(texts):
    pipe = STATE["bundle"]["pipeline"]; clf = pipe.named_steps["clf"]
    s = pipe.decision_function(texts)  # (n, 3) margin LinearSVC
    e = np.exp(s - s.max(axis=1, keepdims=True)); conf = e / e.sum(axis=1, keepdims=True)
    classes = [LABEL_ID.get(c, c) for c in clf.classes_]
    out = []
    for row, crow in zip(s, conf):
        i = int(np.argmax(row))
        out.append({"label": classes[i], "confidence": round(float(crow[i]), 4),
                    "skor": {c: round(float(v), 4) for c, v in zip(classes, row)}})
    return out

def _validate(payload):
    """Kembalikan (daftar_teks, None) atau (None, pesan_error)."""
    if not isinstance(payload, dict) or "teks" not in payload:
        return None, "Body harus JSON dengan field 'teks' berupa teks atau daftar teks."
    raw = payload["teks"]
    items = [raw] if isinstance(raw, str) else raw
    if not isinstance(items, list) or not all(isinstance(t, str) for t in items):
        return None, "Field 'teks' harus berupa teks atau daftar teks."
    if not items: return None, "Daftar teks tidak boleh kosong."
    if len(items) > config.SENTIMEN_MAX_BATCH:
        return None, f"Terlalu banyak teks (maksimal {config.SENTIMEN_MAX_BATCH} per permintaan)."
    cleaned = []
    for i, t in enumerate(items, 1):
        t = " ".join(t.split())
        if not t: return None, f"Teks ke-{i} tidak boleh kosong."
        if len(t) > config.SENTIMEN_MAX_LEN:
            return None, f"Teks ke-{i} terlalu panjang (maksimal {config.SENTIMEN_MAX_LEN} karakter)."
        cleaned.append(t)
    return cleaned, None

@router.post("/api/v1/sentimen")
async def sentimen(request: Request):
    if not _auth_ok(request):
        return _err(401, "UNAUTHORIZED", "Header X-Internal-Key tidak ada atau salah.")
    try:
        payload = await request.json()
    except Exception:
        return _err(422, "VALIDATION_ERROR", "Body harus JSON dengan field 'teks' berupa teks atau daftar teks.")
    texts, msg = _validate(payload)
    if msg: return _err(422, "VALIDATION_ERROR", msg)
    if STATE["bundle"] is None:
        return _err(503, "MODEL_UNAVAILABLE", "Model sentimen belum siap.")
    hasil = await run_in_threadpool(predict_batch, texts)
    log.info("sentimen n=%d label=%s", len(hasil), ",".join(h["label"] for h in hasil))  # tanpa isi teks
    return {"hasil": hasil, "jumlah": len(hasil), "model_version": config.SENTIMEN_MODEL_VERSION}

@router.get("/api/v1/sentimen/status")
def sentimen_status():
    ok = STATE["bundle"] is not None
    return JSONResponse(status_code=200 if ok else 503, content={
        "model_loaded": ok, "model_version": config.SENTIMEN_MODEL_VERSION,
        "labels": ["negatif", "netral", "positif"] if ok else [],
        **({"model_error": STATE["error"]} if not ok else {})})

load()
