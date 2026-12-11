"""RAG: knowledge.json dipecah jadi potongan (chunk), di-embed dengan Gemini embedding
(gemini-embedding-001, 768 dimensi, dinormalisasi), disimpan di indeks FAISS (IndexFlatIP = kosinus).
Per pertanyaan: embed query (1 panggilan API, di-cache), ambil top-k chunk, sisipkan ke prompt.

Prinsip: tidak pernah bikin jawaban lebih buruk dari versi tanpa RAG. Kalau RAG mati, indeks tidak ada/
tidak cocok dengan knowledge.json, atau embedding gagal/timeout, pemanggil memakai prompt FAKTA penuh."""
import hashlib, json, logging, threading
from collections import OrderedDict
import httpx
import numpy as np
from . import config

log = logging.getLogger("ae.rag")
EMBED_API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:{method}"
INDEX_FILE, META_FILE = "index.faiss", "meta.json"


# ---------- chunking ----------
def kb_sha256(path=None):
    return hashlib.sha256((path or config.KNOWLEDGE_PATH).read_bytes()).hexdigest()

def build_chunks(kb):
    """Satu chunk per layanan + ringkasan katalog + topik non-layanan. Isi 100% dari knowledge.json."""
    from .genai import _harga, _durasi, _catatan, rupiah  # impor lokal: hindari impor melingkar
    st, r, c, p, k, ld = kb["studio"], kb["cara_reservasi"], kb["cek_ubah_batal"], kb["pembayaran"], kb["perawatan_keluhan"], kb["layanan_desain"]
    chunks = []
    def add(cid, judul, teks): chunks.append({"id": cid, "judul": judul, "teks": teks.strip()})

    for s in kb["layanan"]:
        cat = _catatan(s.get("catatan"))
        add(s["kode"], f"Layanan {s['nama']}",
            f"- {s['nama']} (kategori {s['kategori']}): harga {_harga(s)}"
            + (" (harga kisaran; mulai dari " + rupiah(s["harga_mulai"]) + ")" if s.get("harga_maks") else "")
            + f", durasi {_durasi(s['durasi_menit'])}." + (f" {cat}" if cat else ""))
    add("katalog", "Daftar semua layanan dan harga (ringkas)",
        "\n".join(f"- {s['nama']}: {_harga(s)}, {_durasi(s['durasi_menit'])}" for s in kb["layanan"])
        + f"\n- Kategori layanan: {', '.join(ld['kategori'])}\n- {ld['cakupan']}")
    add("desain_referensi", "Kebijakan desain custom / gambar referensi",
        f"- {ld['desain_custom']}\n- {ld['cakupan']}")
    artist = [a for a in r["aturan"] if "artist" in a.lower()]
    lain = [a for a in r["aturan"] if "artist" not in a.lower()]
    add("artist", "Artist / nail artist / pekerja studio", "\n".join(f"- {a}" for a in artist))
    add("cara_reservasi", "Cara reservasi / booking",
        "\n".join([f"- {r['tanpa_akun']}", f"- Pesan di halaman {r['halaman_pesan']}:"]
                  + [f"  {i+1}. {s}" for i, s in enumerate(r["langkah"])] + [f"- {r['kode_booking']}"] + [f"- {a}" for a in lain]))
    add("cek_batal", "Cek status, pembatalan, dan jadwal ulang reservasi",
        "\n".join([f"- Halaman cek: {c['halaman_cek']}"] + [f"- {a}" for a in c["aturan"]]))
    add("jam_operasional", "Jam operasional / jam buka (WIB)",
        "\n".join(f"- {j['hari']}: " + (f"{j['jam']}, istirahat {j['istirahat']}" if j["buka"] else "tutup") for j in kb["jam_operasional"]))
    add("hari_libur", "Hari libur / tanggal tutup yang tercatat",
        "\n".join(f"- {h['tanggal']}: {h['keterangan']}" for h in kb["hari_libur_tercatat"]))
    add("lokasi_kontak", "Lokasi, alamat, dan kontak studio",
        f"- {st['nama']} berada di {st['kota']} (alamat lengkap belum ada)\n- Instagram: {st['instagram']}\n- {kb['arahan_kontak']}")
    add("pembayaran", "Pembayaran, metode bayar, DP",
        f"- Metode: {', '.join(p['metode'])}\n- {p['waktu']}\n- {p['dp']}")
    add("perawatan_keluhan", "Keluhan hasil layanan dan perawatan kuku",
        "\n".join([f"- {k['keluhan']}"] + [f"- {x}" for x in k["catatan_katalog"]]))
    return chunks

def doc_text(ch): return f"{ch['judul']}\n{ch['teks']}"


# ---------- embedding (REST Gemini) ----------
class EmbedError(Exception):
    pass

def _normalize(m):
    m = np.asarray(m, dtype="float32")
    n = np.linalg.norm(m, axis=-1, keepdims=True); n[n == 0] = 1.0
    return m / n  # gemini-embedding-001 dengan dimensi < 3072 wajib dinormalisasi manual (dok. Google)

def embed_documents(chunks, client, key, model=None, dim=None, timeout=60):
    model, dim = model or config.EMBED_MODEL, dim or config.EMBED_DIM
    reqs = [{"model": f"models/{model}", "content": {"parts": [{"text": doc_text(ch)}]},
             "taskType": "RETRIEVAL_DOCUMENT", "title": ch["judul"], "outputDimensionality": dim} for ch in chunks]
    resp = client.post(EMBED_API.format(model=model, method="batchEmbedContents"), json={"requests": reqs},
                       headers={"x-goog-api-key": key}, timeout=timeout)
    if resp.status_code != 200: raise EmbedError(f"http_{resp.status_code}")
    vecs = [e["values"] for e in resp.json()["embeddings"]]
    if len(vecs) != len(chunks): raise EmbedError("jumlah_vektor_salah")
    return _normalize(vecs)

def embed_query_remote(text, client=None, key=None, timeout=None):
    model, dim = config.EMBED_MODEL, config.EMBED_DIM
    body = {"model": f"models/{model}", "content": {"parts": [{"text": text}]},
            "taskType": "RETRIEVAL_QUERY", "outputDimensionality": dim}
    own = client is None
    client = client or httpx.Client()
    try:
        resp = client.post(EMBED_API.format(model=model, method="embedContent"), json=body,
                           headers={"x-goog-api-key": key or config.gemini_key()},
                           timeout=timeout or config.rag_timeout())
    except httpx.TimeoutException: raise EmbedError("timeout")
    except httpx.HTTPError: raise EmbedError("network")
    finally:
        if own: client.close()
    if resp.status_code != 200: raise EmbedError(f"http_{resp.status_code}")
    try: v = resp.json()["embedding"]["values"]
    except (KeyError, ValueError): raise EmbedError("bad_response")
    if len(v) != dim: raise EmbedError("dimensi_salah")
    return _normalize([v])[0]


# ---------- retriever ----------
class Retriever:
    """Memuat indeks FAISS + meta sekali (lazy). Thread-safe untuk dipakai di threadpool FastAPI."""
    def __init__(self, rag_dir=None, embed_fn=None, cache_size=256):
        self.rag_dir = rag_dir or config.RAG_DIR
        self.embed_fn = embed_fn or embed_query_remote
        self._lock = threading.Lock()
        self._loaded, self.index, self.chunks, self.meta, self.error = False, None, [], {}, None
        self._cache, self._cache_size = OrderedDict(), cache_size

    def load(self):
        with self._lock:
            if self._loaded: return self.error is None
            self._loaded = True
            try:
                import faiss
                meta = json.loads((self.rag_dir / META_FILE).read_text(encoding="utf-8"))
                if meta.get("kb_sha256") != kb_sha256():
                    raise RuntimeError("indeks_basi")  # knowledge.json berubah tapi indeks belum di-build ulang
                if meta.get("embed_model") != config.EMBED_MODEL or meta.get("dim") != config.EMBED_DIM:
                    raise RuntimeError("model_embedding_beda")
                index = faiss.read_index(str(self.rag_dir / INDEX_FILE))
                if index.ntotal != len(meta["chunks"]) or index.d != meta["dim"]:
                    raise RuntimeError("indeks_rusak")
                self.index, self.chunks, self.meta = index, meta["chunks"], meta
                log.info("rag siap chunks=%d model=%s dim=%d", index.ntotal, meta["embed_model"], index.d)
            except Exception as e:
                self.error = e.args[0] if isinstance(e, RuntimeError) and e.args else type(e).__name__
                log.warning("rag nonaktif (pakai prompt penuh): %s", self.error)
            return self.error is None

    def status(self):
        ok = self.load()
        return {"enabled": config.rag_enabled(), "ready": ok, "chunks": len(self.chunks) if ok else 0,
                "embed_model": config.EMBED_MODEL, "dim": config.EMBED_DIM, "top_k": config.rag_top_k(),
                **({"error": self.error} if not ok else {})}

    def _embed(self, text):
        key = " ".join(text.lower().split())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key); return self._cache[key]
        v = self.embed_fn(text)
        with self._lock:
            self._cache[key] = v
            if len(self._cache) > self._cache_size: self._cache.popitem(last=False)
        return v

    def search(self, text, k=None):
        """Return list[(chunk, skor)] urut skor menurun. Raise EmbedError/RuntimeError kalau gagal."""
        if not self.load(): raise RuntimeError(self.error)
        k = min(k or config.rag_top_k(), len(self.chunks))
        q = np.asarray(self._embed(text), dtype="float32").reshape(1, -1)
        scores, ids = self.index.search(q, k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def retrieve(self, text, k=None):
        """Tidak pernah raise. Return dict(mode='rag'|'penuh', hits, alasan)."""
        if not config.rag_enabled(): return {"mode": "penuh", "hits": [], "alasan": "rag_dimatikan"}
        if not self.load(): return {"mode": "penuh", "hits": [], "alasan": f"indeks_{self.error}"}
        try:
            hits = self.search(text, k)
        except Exception as e:  # EmbedError (timeout/429/jaringan) atau error tak terduga: jangan pernah gagalkan chat
            kind = e.args[0] if isinstance(e, EmbedError) and e.args else type(e).__name__
            log.warning("rag embedding gagal (pakai prompt penuh): %s", kind)
            return {"mode": "penuh", "hits": [], "alasan": f"embedding_{kind}"}
        if not hits or hits[0][1] < config.rag_min_score():
            return {"mode": "penuh", "hits": hits, "alasan": "skor_rendah"}
        return {"mode": "rag", "hits": hits, "alasan": None}


RETRIEVER = Retriever()
