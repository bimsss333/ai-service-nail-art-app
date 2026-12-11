"""Tes RAG offline: indeks FAISS asli di app/data/rag + vektor query asli (disimpan scripts/eval_retrieval.py).
Tidak ada panggilan jaringan; Gemini generate di-mock seperti test_api.py."""
import json, pathlib, shutil
import httpx, numpy as np, pytest
from fastapi.testclient import TestClient
from app import main, genai, config, rag

client = TestClient(main.app)
QDATA = json.loads((pathlib.Path(__file__).parent / "data" / "rag_queries.json").read_text(encoding="utf-8"))
VEC = {q["pertanyaan"]: np.array(q["vektor"], dtype="float32") for q in QDATA["queries"]}
OK_BODY = {"candidates": [{"content": {"parts": [{"text": "Jawaban uji."}]}}]}

class FakeGen:
    def __init__(self, seq): self.seq, self.calls = list(seq), []
    def post(self, url, json=None, timeout=None, headers=None):
        self.calls.append({"url": url, "system": json["systemInstruction"]["parts"][0]["text"]})
        item = self.seq.pop(0)
        if isinstance(item, Exception): raise item
        return httpx.Response(item[0], json=item[1], request=httpx.Request("POST", url))
    def close(self): pass

def fake_embed(text):
    if text in VEC: return VEC[text]
    raise rag.EmbedError("tidak_ada_vektor_uji")

@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-dummy")
    monkeypatch.delenv("AE_INTERNAL_KEY", raising=False)
    monkeypatch.setenv("AE_RAG_ENABLED", "1")
    monkeypatch.setattr(genai.time, "sleep", lambda s: None)
    r = rag.Retriever(embed_fn=fake_embed)
    monkeypatch.setattr(rag, "RETRIEVER", r)
    return r

def use_gen(monkeypatch, seq):
    fake = FakeGen(seq); monkeypatch.setattr(genai.httpx, "Client", lambda: fake); return fake

# --- indeks & chunk ---
def test_indeks_cocok_dengan_knowledge():
    meta = json.loads((config.RAG_DIR / "meta.json").read_text(encoding="utf-8"))
    assert meta["kb_sha256"] == rag.kb_sha256(), "knowledge.json berubah: jalankan scripts/build_rag_index.py"
    assert meta["chunks"] == rag.build_chunks(genai.load_kb())
    assert QDATA["embed_model"] == meta["embed_model"] and QDATA["dim"] == meta["dim"]

def test_chunk_lengkap_dan_tanpa_placeholder():
    ch = rag.build_chunks(genai.load_kb()); ids = [c["id"] for c in ch]
    assert ids[:15] == [f"S{i:02d}" for i in range(1, 16)]
    for wajib in ["katalog", "desain_referensi", "artist", "cara_reservasi", "cek_batal", "jam_operasional",
                  "hari_libur", "lokasi_kontak", "pembayaran", "perawatan_keluhan"]:
        assert wajib in ids
    assert len(set(ids)) == len(ids) and all(c["teks"] and "{" not in c["teks"] for c in ch)
    by = {c["id"]: c["teks"] for c in ch}
    assert "pemilik" in by["artist"] and "tautan" in by["desain_referensi"] and "unggah" not in by["cara_reservasi"].replace("bukan unggah file", "")
    assert "Minggu: tutup" in by["jam_operasional"] and "Rp60.000" in by["S01"]

# --- retrieval: chunk yang benar kembali (vektor query asli) ---
@pytest.mark.parametrize("q", QDATA["queries"], ids=lambda q: q["pertanyaan"][:30])
def test_retrieval_topk_memuat_chunk_benar(env, q):
    ids = [c["id"] for c, _ in env.search(q["pertanyaan"], 4)]
    assert any(i in ids for i in q["harus_ada"]), (q["pertanyaan"], ids)

def test_retrieval_top1_minimal_18_dari_20(env):
    top1 = sum(env.search(q["pertanyaan"], 1)[0][0]["id"] in q["harus_ada"] for q in QDATA["queries"])
    assert top1 >= 18

# --- prompt RAG ---
def test_prompt_rag_aturan_sama_fakta_dipangkas(env):
    kb = genai.load_kb(); hits = env.search("pedicure aja berapa kak", 4)
    p_rag, p_full = genai.build_rag_prompt("harga", True, kb, hits), genai.build_system_prompt("harga", True, kb)
    assert p_rag.split("## FAKTA")[0] == p_full.split("## FAKTA")[0]  # aturan keamanan & label identik
    assert "Rp80.000" in p_rag and "[S02]" in p_rag and "Belum diketahui" in p_rag and kb["arahan_kontak"] in p_rag
    assert len(p_rag) < len(p_full)

def test_prompt_rag_label_ragu(env):
    kb = genai.load_kb(); hits = env.search("saya mau cancel reservasi", 4)
    assert "TIDAK YAKIN" in genai.build_rag_prompt("cek_ubah_batal", False, kb, hits)

# --- endpoint ---
def test_chat_pakai_rag(monkeypatch):
    fake = use_gen(monkeypatch, [(200, OK_BODY)])
    j = client.post("/api/v1/chat", json={"pertanyaan": "nail artist-nya ada berapa orang? bisa pilih yang lain?"}).json()
    assert j["sumber"] == "gemini" and j["konteks"]["mode"] == "rag" and j["konteks"]["chunk"][0] == "artist"
    assert "[artist]" in fake.calls[0]["system"] and "pemilik (owner)" in fake.calls[0]["system"]
    assert set(j) >= {"jawaban", "aksi", "sumber"}  # field yang divalidasi backend tetap ada

def test_embedding_gagal_turun_ke_prompt_penuh(monkeypatch):
    fake = use_gen(monkeypatch, [(200, OK_BODY)])
    j = client.post("/api/v1/chat", json={"pertanyaan": "pertanyaan tanpa vektor uji"}).json()
    assert j["sumber"] == "gemini" and j["konteks"]["mode"] == "penuh" and j["konteks"]["alasan"].startswith("embedding_")
    assert fake.calls[0]["system"] == genai.build_system_prompt(j["label"], j["yakin"], genai.load_kb())

def test_embedding_timeout_jaringan(monkeypatch, env):
    class T:
        def post(self, *a, **k): raise httpx.ReadTimeout("t")
        def close(self): pass
    env.embed_fn = lambda t: rag.embed_query_remote(t, client=T())
    ret = env.retrieve("harga manicure")
    assert ret["mode"] == "penuh" and ret["alasan"] == "embedding_timeout"

@pytest.mark.parametrize("status", [429, 500, 403])
def test_embedding_http_error(monkeypatch, env, status):
    class H:
        def post(self, url, **k): return httpx.Response(status, json={}, request=httpx.Request("POST", url))
        def close(self): pass
    env.embed_fn = lambda t: rag.embed_query_remote(t, client=H())
    assert env.retrieve("harga manicure") == {"mode": "penuh", "hits": [], "alasan": f"embedding_http_{status}"}

def test_indeks_hilang_turun_ke_penuh(monkeypatch, tmp_path):
    r = rag.Retriever(rag_dir=tmp_path, embed_fn=fake_embed); monkeypatch.setattr(rag, "RETRIEVER", r)
    fake = use_gen(monkeypatch, [(200, OK_BODY)])
    j = client.post("/api/v1/chat", json={"pertanyaan": "pedicure aja berapa kak"}).json()
    assert j["konteks"]["mode"] == "penuh" and j["konteks"]["alasan"].startswith("indeks_")
    assert "Paket Wisuda / Bridal" in fake.calls[0]["system"]
    assert client.get("/health").json()["rag"]["ready"] is False

def test_indeks_basi_turun_ke_penuh(monkeypatch, tmp_path):
    for f in ("index.faiss", "meta.json"): shutil.copy(config.RAG_DIR / f, tmp_path / f)
    meta = json.loads((tmp_path / "meta.json").read_text()); meta["kb_sha256"] = "beda"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    r = rag.Retriever(rag_dir=tmp_path, embed_fn=fake_embed)
    assert r.retrieve("pedicure aja berapa kak")["alasan"] == "indeks_indeks_basi"

def test_rag_dimatikan_lewat_env(monkeypatch, env):
    monkeypatch.setenv("AE_RAG_ENABLED", "0")
    assert env.retrieve("pedicure aja berapa kak")["mode"] == "penuh"

def test_skor_minimum(monkeypatch, env):
    monkeypatch.setenv("AE_RAG_MIN_SCORE", "0.99")
    assert env.retrieve("pedicure aja berapa kak")["alasan"] == "skor_rendah"

def test_cache_query_hanya_sekali_embed(env):
    n = {"c": 0}
    def counting(t): n["c"] += 1; return fake_embed(t)
    env.embed_fn = counting
    env.search("pedicure aja berapa kak"); env.search("Pedicure  aja berapa KAK")
    assert n["c"] == 1

def test_health_rag_siap(env):
    h = client.get("/health").json()["rag"]
    assert h["ready"] is True and h["chunks"] == 25 and h["embed_model"] == "gemini-embedding-001"
    assert "test-key-dummy" not in json.dumps(client.get("/health").json())

def test_log_rag_tidak_memuat_pertanyaan(monkeypatch, caplog):
    use_gen(monkeypatch, [(200, OK_BODY)])
    with caplog.at_level("INFO"):
        client.post("/api/v1/chat", json={"pertanyaan": "nama saya Siti 081234567890 mau batal"})
    assert "081234567890" not in caplog.text and "Siti" not in caplog.text
