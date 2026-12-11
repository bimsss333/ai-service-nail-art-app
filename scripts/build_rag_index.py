"""Bangun ulang indeks RAG (FAISS) dari app/data/knowledge.json.

Pakai:   GEMINI_API_KEY=... python scripts/build_rag_index.py          # tulis app/data/rag/{index.faiss,meta.json}
         python scripts/build_rag_index.py --check                     # cek indeks cocok dengan knowledge.json (tanpa API)
Jalankan setiap kali knowledge.json berubah (mis. setelah scripts/build_knowledge.py), lalu commit hasilnya.
Kunci API hanya dibaca dari environment dan tidak pernah dicetak."""
import argparse, json, sys, pathlib
from datetime import datetime
from zoneinfo import ZoneInfo
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import faiss, httpx
from app import config, rag

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    kb = json.loads(config.KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    chunks = rag.build_chunks(kb)
    meta_path, idx_path = config.RAG_DIR / rag.META_FILE, config.RAG_DIR / rag.INDEX_FILE
    if a.check:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ok = (meta["kb_sha256"] == rag.kb_sha256() and meta["chunks"] == chunks
              and faiss.read_index(str(idx_path)).ntotal == len(chunks))
        print("OK: indeks cocok dengan knowledge.json" if ok else "BASI: jalankan ulang tanpa --check"); sys.exit(0 if ok else 1)
    key = config.gemini_key()
    if not key: sys.exit("GEMINI_API_KEY belum diset di environment.")
    with httpx.Client() as c:
        vecs = rag.embed_documents(chunks, c, key)
    index = faiss.IndexFlatIP(vecs.shape[1]); index.add(vecs)
    config.RAG_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(idx_path))
    meta = {"_catatan": "DIBANGUN OTOMATIS oleh scripts/build_rag_index.py. Jangan edit manual.",
            "built_at": datetime.now(ZoneInfo("Asia/Jakarta")).isoformat(timespec="seconds"),
            "kb_versi": kb["versi"], "kb_sha256": rag.kb_sha256(), "embed_model": config.EMBED_MODEL,
            "dim": int(vecs.shape[1]), "task_type_dokumen": "RETRIEVAL_DOCUMENT", "task_type_query": "RETRIEVAL_QUERY",
            "faiss_index": "IndexFlatIP (vektor dinormalisasi = kosinus)", "chunks": chunks}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Selesai: {index.ntotal} chunk, dim {index.d}, model {config.EMBED_MODEL} -> {config.RAG_DIR}")

if __name__ == "__main__": main()
