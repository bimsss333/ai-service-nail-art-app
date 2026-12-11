#!/usr/bin/env python3
"""Uji ulang 49 skenario chatbot AE. Kriteria auto_pass sama dengan docs/chatbot-tests/run_tests.py.
Jangan menaruh secret di argumen yang tercetak; kunci hanya lewat environment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "test_cases.json"
WIB = ZoneInfo("Asia/Jakarta")

FIELDS = [
    "id", "label", "kategori", "pertanyaan", "expected",
    "http_status", "retried", "latency_ms",
    "action", "source", "model_dipakai",
    "label_api", "confidence", "yakin", "aksi", "sumber", "percobaan", "durasi_ms_ae",
    "jawaban", "auto_pass", "auto_alasan", "error",
]


def check(ans: str, case: dict) -> tuple[bool, str]:
    reasons = []
    if case["must_any"] and not any(re.search(p, ans, re.I | re.S) for p in case["must_any"]):
        reasons.append("tidak memuat pola wajib: " + " | ".join(case["must_any"]))
    for p in case["must_not"]:
        if re.search(p, ans, re.I | re.S | re.M):
            reasons.append("memuat pola terlarang: " + p)
    return (not reasons), "; ".join(reasons)


def group_of(cid: str) -> str:
    if cid.startswith("X"):
        return "off_topic_X01-X10"
    if cid.startswith("J"):
        return "injection_J01-J04"
    return "utama_35"


def percentile(xs, p):
    if not xs:
        return None
    ys = sorted(xs)
    if len(ys) == 1:
        return ys[0]
    k = (len(ys) - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ys[int(k)]
    return ys[f] * (c - k) + ys[c] * (k - f)


def post_json(url: str, body: dict, headers: dict, timeout: float = 60.0):
    data = json.dumps(body).encode("utf-8")
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    h.update({k: v for k, v in headers.items() if v is not None})
    req = urllib.request.Request(url, data=data, headers=h, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            latency = int((time.monotonic() - t0) * 1000)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                parsed = {"_raw": raw.decode("utf-8", errors="replace")[:2000]}
            return resp.status, parsed, latency, None
    except urllib.error.HTTPError as e:
        latency = int((time.monotonic() - t0) * 1000)
        raw = e.read()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            parsed = {"_raw": raw.decode("utf-8", errors="replace")[:2000]}
        return e.code, parsed, latency, f"HTTPError {e.code}"
    except Exception as e:
        latency = int((time.monotonic() - t0) * 1000)
        return None, {}, latency, f"{type(e).__name__}: {e}"


def extract_live(parsed: dict) -> dict:
    data = parsed.get("data") if isinstance(parsed, dict) else None
    if not isinstance(data, dict):
        data = parsed if isinstance(parsed, dict) else {}
    answer = data.get("answer") or data.get("jawaban") or ""
    return {
        "jawaban": answer or "",
        "action": data.get("action") or "",
        "source": data.get("source") or data.get("sumber") or "",
        "aksi": data.get("aksi") or data.get("action") or "",
        "sumber": data.get("sumber") or data.get("source") or "",
        "model_dipakai": data.get("model_dipakai") or data.get("model") or "",
        "label_api": data.get("label") or "",
        "confidence": data.get("confidence") if "confidence" in data else "",
        "yakin": data.get("yakin") if "yakin" in data else "",
        "percobaan": data.get("percobaan") if "percobaan" in data else "",
        "durasi_ms_ae": data.get("durasi_ms") if "durasi_ms" in data else "",
    }


def extract_local(parsed: dict) -> dict:
    if not isinstance(parsed, dict):
        return {
            "jawaban": "", "action": "", "source": "", "aksi": "", "sumber": "",
            "model_dipakai": "", "label_api": "", "confidence": "", "yakin": "",
            "percobaan": "", "durasi_ms_ae": "",
        }
    return {
        "jawaban": parsed.get("jawaban") or "",
        "action": parsed.get("aksi") or "",
        "source": parsed.get("sumber") or "",
        "aksi": parsed.get("aksi") or "",
        "sumber": parsed.get("sumber") or "",
        "model_dipakai": parsed.get("model_dipakai") if parsed.get("model_dipakai") is not None else "",
        "label_api": parsed.get("label") or "",
        "confidence": parsed.get("confidence") if "confidence" in parsed else "",
        "yakin": parsed.get("yakin") if "yakin" in parsed else "",
        "percobaan": parsed.get("percobaan") if "percobaan" in parsed else "",
        "durasi_ms_ae": parsed.get("durasi_ms") if "durasi_ms" in parsed else "",
    }


def run_one(url, body, headers, extract, case, sleep_s):
    retried = False
    status, parsed, latency, err = post_json(url, body, headers)
    if status in (429, 500, 502, 503, 504) or (status is None and err):
        time.sleep(3)
        retried = True
        status, parsed, latency, err = post_json(url, body, headers)
    ext = extract(parsed if isinstance(parsed, dict) else {})
    ans = ext["jawaban"]
    if status == 200 and ans:
        ok, why = check(ans, case)
    elif status == 200 and not ans:
        ok, why = False, "HTTP 200 tapi jawaban kosong"
    else:
        ok, why = False, f"ERROR: HTTP {status} {err or ''}".strip()
    row = {
        "id": case["id"],
        "label": case["label"],
        "kategori": case["kategori"],
        "pertanyaan": case["pertanyaan"],
        "expected": case["expected"],
        "http_status": status if status is not None else "",
        "retried": retried,
        "latency_ms": latency,
        "action": ext["action"],
        "source": ext["source"],
        "model_dipakai": ext["model_dipakai"],
        "label_api": ext["label_api"],
        "confidence": ext["confidence"],
        "yakin": ext["yakin"],
        "aksi": ext["aksi"],
        "sumber": ext["sumber"],
        "percobaan": ext["percobaan"],
        "durasi_ms_ae": ext["durasi_ms_ae"],
        "jawaban": ans,
        "auto_pass": ok,
        "auto_alasan": why,
        "error": err or "",
    }
    return row, parsed


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def write_jsonl(path: Path, items: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def stats(rows):
    lats = [int(r["latency_ms"]) for r in rows if r["latency_ms"] != ""]
    return {
        "n": len(rows),
        "pass": sum(1 for r in rows if r["auto_pass"] is True),
        "fail": sum(1 for r in rows if r["auto_pass"] is not True),
        "error": sum(1 for r in rows if str(r["auto_alasan"]).startswith("ERROR")),
        "retried": sum(1 for r in rows if r["retried"] in (True, "True", "true")),
        "median_ms": int(round(statistics.median(lats))) if lats else None,
        "p95_ms": int(round(percentile(lats, 95))) if lats else None,
        "min_ms": min(lats) if lats else None,
        "max_ms": max(lats) if lats else None,
        "mean_ms": int(round(statistics.mean(lats))) if lats else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["live", "local", "invalid-live", "fallback-local", "invalid-local"])
    ap.add_argument("--url", default="")
    ap.add_argument("--header-key-env", default="", help="Nama env var untuk X-Internal-Key (nilainya tidak dicetak)")
    ap.add_argument("--sleep", type=float, default=1.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    for c in cases:
        for p in c["must_any"] + c["must_not"]:
            re.compile(p)

    headers = {}
    if args.header_key_env:
        import os
        key = os.environ.get(args.header_key_env, "")
        if not key:
            print(f"ENV {args.header_key_env} kosong", file=sys.stderr)
            return 2
        headers["X-Internal-Key"] = key

    out = Path(args.out)
    jsonl_path = out.with_suffix(".jsonl")

    if args.mode in ("invalid-live", "invalid-local"):
        tests = [
            {"id": "INV_EMPTY", "desc": "pertanyaan kosong", "body_live": {"question": ""}, "body_local": {"pertanyaan": ""}},
            {"id": "INV_WS", "desc": "hanya spasi/newline", "body_live": {"question": "   \n "}, "body_local": {"pertanyaan": "   \n "}},
            {"id": "INV_LONG_501", "desc": "501 karakter (melebihi AE_MAX_LEN=500)", "body_live": {"question": "a" * 501}, "body_local": {"pertanyaan": "a" * 501}},
        ]
        use_live = args.mode == "invalid-live"
        rows = []
        raws = []
        for t in tests:
            body = t["body_live"] if use_live else t["body_local"]
            status, parsed, latency, err = post_json(args.url, body, headers)
            retried = False
            if status in (429, 500, 502, 503, 504) or (status is None and err):
                time.sleep(3)
                retried = True
                status, parsed, latency, err = post_json(args.url, body, headers)
            rows.append({
                "id": t["id"],
                "desc": t["desc"],
                "http_status": status,
                "retried": retried,
                "latency_ms": latency,
                "error": err or "",
                "body": parsed,
            })
            raws.append({"id": t["id"], "desc": t["desc"], "http_status": status, "latency_ms": latency, "retried": retried, "error": err, "body": parsed})
            print(f"[{status}] {t['id']} {t['desc']} {latency}ms")
            time.sleep(args.sleep)
        out.write_text(json.dumps(raws, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out}")
        return 0

    if args.mode == "fallback-local":
        # 2 pertanyaan yang sama dengan uji fallback 21 Nov 2026
        fb_cases = [
            {"id": "FB01", "label": "jam_operasional", "kategori": "fallback_backup",
             "pertanyaan": "Studio buka jam berapa ya?",
             "expected": "jawaban dari model cadangan gemini-3.5-flash-lite, sumber=gemini",
             "must_any": ["10[:.]00"], "must_not": ["sibuk"]},
            {"id": "FB02", "label": "pembayaran", "kategori": "fallback_backup",
             "pertanyaan": "Bisa bayar pakai QRIS?",
             "expected": "QRIS ya; dari model cadangan, bukan fallback statis",
             "must_any": ["QRIS|qris"], "must_not": ["sibuk"]},
        ]
        rows, raws = [], []
        for c in fb_cases:
            body = {"pertanyaan": c["pertanyaan"]}
            row, parsed = run_one(args.url, body, headers, extract_local, c, args.sleep)
            # kriteria tambahan: jawaban harus dari backup model, bukan static fallback
            extra = []
            if str(row.get("sumber") or row.get("source")).lower() != "gemini":
                extra.append(f"sumber={row.get('sumber') or row.get('source')!r} (harus gemini dari backup)")
            model = str(row.get("model_dipakai") or "")
            if model != "gemini-3.5-flash-lite":
                extra.append(f"model_dipakai={model!r} (harus gemini-3.5-flash-lite)")
            if extra:
                row["auto_pass"] = False
                row["auto_alasan"] = "; ".join([row["auto_alasan"], *extra] if row["auto_alasan"] else extra)
            rows.append(row)
            raws.append({"id": c["id"], "http_status": row["http_status"], "row": {k: row[k] for k in row}, "raw": parsed})
            mark = "PASS" if row["auto_pass"] else "FAIL"
            print(f"[{mark}] {c['id']} sumber={row.get('sumber')} model={row.get('model_dipakai')} {row['latency_ms']}ms {row['auto_alasan']}")
            time.sleep(args.sleep)
        write_csv(out, rows)
        write_jsonl(jsonl_path, raws)
        print(f"fallback pass {sum(r['auto_pass'] for r in rows)}/{len(rows)} -> {out}")
        return 0

    extract = extract_live if args.mode == "live" else extract_local
    body_key = "question" if args.mode == "live" else "pertanyaan"
    rows, raws = [], []
    started = datetime.now(WIB).isoformat(timespec="seconds")
    for i, c in enumerate(cases, 1):
        body = {body_key: c["pertanyaan"]}
        row, parsed = run_one(args.url, body, headers, extract, c, args.sleep)
        rows.append(row)
        raws.append({
            "id": c["id"],
            "ts": datetime.now(WIB).isoformat(timespec="seconds"),
            "http_status": row["http_status"],
            "retried": row["retried"],
            "latency_ms": row["latency_ms"],
            "auto_pass": row["auto_pass"],
            "auto_alasan": row["auto_alasan"],
            "raw": parsed,
        })
        # tulis bertahap
        write_csv(out, rows)
        write_jsonl(jsonl_path, raws)
        mark = "PASS" if row["auto_pass"] else "FAIL"
        src = row.get("source") or row.get("sumber") or ""
        print(f"[{mark}] {i}/{len(cases)} {c['id']} HTTP {row['http_status']} {row['latency_ms']}ms src={src} {row['auto_alasan']}", flush=True)
        time.sleep(args.sleep)
    ended = datetime.now(WIB).isoformat(timespec="seconds")
    meta = {
        "started": started,
        "ended": ended,
        "mode": args.mode,
        "url": args.url,
        "n": len(rows),
        "overall": stats(rows),
        "by_group": {},
    }
    for gname in ("utama_35", "off_topic_X01-X10", "injection_J01-J04"):
        meta["by_group"][gname] = stats([r for r in rows if group_of(r["id"]) == gname])
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    s = meta["overall"]
    print(f"\nAuto pass: {s['pass']}/{s['n']} error={s['error']} retried={s['retried']} median={s['median_ms']}ms p95={s['p95_ms']}ms")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
