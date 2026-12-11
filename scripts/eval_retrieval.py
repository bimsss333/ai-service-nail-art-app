"""Uji retrieval RAG dengan embedding query ASLI (memanggil Gemini embedding, perlu GEMINI_API_KEY di env).
Mengukur hit@1 dan hit@k untuk pertanyaan representatif di tests/data/rag_queries.json (bukan set uji 49),
lalu menyimpan vektor query ke berkas yang sama supaya tests/test_rag.py bisa jalan offline tanpa API.

Pakai: GEMINI_API_KEY=... python scripts/eval_retrieval.py [--no-save]"""
import argparse, json, sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import httpx
from app import config, rag

P = pathlib.Path(__file__).resolve().parent.parent / "tests" / "data" / "rag_queries.json"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-save", action="store_true"); a = ap.parse_args()
    data = json.loads(P.read_text(encoding="utf-8"))
    r = rag.Retriever(); assert r.load(), r.error
    k = config.rag_top_k(); h1 = hk = 0
    with httpx.Client() as c:
        for q in data["queries"]:
            t0 = time.monotonic(); v = rag.embed_query_remote(q["pertanyaan"], client=c); ms = int((time.monotonic() - t0) * 1000)
            r.embed_fn = lambda _t, v=v: v
            hits = r.search(q["pertanyaan"], k); ids = [ch["id"] for ch, _ in hits]
            ok1, okk = ids[0] in q["harus_ada"], any(i in ids for i in q["harus_ada"])
            h1 += ok1; hk += okk
            print(f"{'OK ' if okk else 'GAGAL'} top1={'Y' if ok1 else 'n'} {ms:4d}ms skor1={hits[0][1]:.3f} {q['pertanyaan'][:55]:55s} -> {ids} (harap {q['harus_ada']})")
            q["vektor"] = [round(float(x), 6) for x in v]
            r._cache.clear()
    n = len(data["queries"])
    print(f"\nhit@1 = {h1}/{n}, hit@{k} = {hk}/{n} (model {config.EMBED_MODEL}, dim {config.EMBED_DIM})")
    if not a.no_save:
        data["embed_model"], data["dim"] = config.EMBED_MODEL, config.EMBED_DIM
        P.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")

if __name__ == "__main__": main()
