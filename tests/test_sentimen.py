"""Tes endpoint /api/v1/sentimen (model asli di repo, tanpa jaringan)."""
import pytest
from fastapi.testclient import TestClient
from app import main, sentimen, config

client = TestClient(main.app)
URL = "/api/v1/sentimen"

@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.delenv("AE_INTERNAL_KEY", raising=False)

def test_status_model_termuat():
    r = client.get(URL + "/status"); j = r.json()
    assert r.status_code == 200 and j["model_loaded"] is True
    assert j["labels"] == ["negatif", "netral", "positif"] and j["model_version"] == config.SENTIMEN_MODEL_VERSION

def test_satu_teks_bentuk_respons():
    r = client.post(URL, json={"teks": "Hasilnya bagus banget, pelayanannya ramah!"}); j = r.json()
    assert r.status_code == 200 and j["jumlah"] == 1 and len(j["hasil"]) == 1
    h = j["hasil"][0]
    assert h["label"] in {"positif", "netral", "negatif"} and set(h["skor"]) == {"positif", "netral", "negatif"}
    assert 0 < h["confidence"] <= 1 and j["model_version"] == config.SENTIMEN_MODEL_VERSION

def test_arah_label_masuk_akal():
    r = client.post(URL, json={"teks": ["Hasilnya bagus banget, pelayanannya ramah, recommended!",
                                         "Pelayanannya lambat dan hasilnya jelek, kecewa banget."]})
    assert [h["label"] for h in r.json()["hasil"]] == ["positif", "negatif"]

def test_daftar_teks_urutan_dan_jumlah():
    teks = ["bagus sekali", "jelek dan mengecewakan", "tempatnya di jalan raden wijaya"]
    j = client.post(URL, json={"teks": teks}).json()
    assert j["jumlah"] == 3 and len(j["hasil"]) == 3
    satu = [client.post(URL, json={"teks": t}).json()["hasil"][0]["label"] for t in teks]
    assert [h["label"] for h in j["hasil"]] == satu  # batch konsisten dengan satuan

@pytest.mark.parametrize("body,pesan", [
    ({"teks": ""}, "tidak boleh kosong"),
    ({"teks": "   \n "}, "tidak boleh kosong"),
    ({"teks": ["bagus", ""]}, "Teks ke-2 tidak boleh kosong"),
    ({"teks": []}, "Daftar teks tidak boleh kosong"),
    ({"teks": "a" * 1001}, "terlalu panjang"),
    ({"teks": ["ok", "a" * 1001]}, "Teks ke-2 terlalu panjang"),
    ({"teks": ["x"] * 51}, "Terlalu banyak teks"),
    ({"teks": 123}, "harus berupa teks atau daftar teks"),
    ({"teks": ["ok", 5]}, "harus berupa teks atau daftar teks"),
    ({}, "field 'teks'"),
    ([], "field 'teks'"),
])
def test_validasi_422(body, pesan):
    r = client.post(URL, json=body)
    assert r.status_code == 422
    e = r.json()["error"]
    assert e["code"] == "VALIDATION_ERROR" and pesan in e["message"]

def test_validasi_bukan_json():
    r = client.post(URL, content="bukan json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "VALIDATION_ERROR"

def test_batas_tepat_lolos():
    assert client.post(URL, json={"teks": "a" * 1000}).status_code == 200
    assert client.post(URL, json={"teks": ["bagus"] * 50}).status_code == 200

def test_auth_internal_key(monkeypatch):
    monkeypatch.setenv("AE_INTERNAL_KEY", "rahasia-123")
    r = client.post(URL, json={"teks": "bagus"})
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"
    assert client.post(URL, json={"teks": "bagus"}, headers={"X-Internal-Key": "salah"}).status_code == 401
    assert client.post(URL, json={"teks": "bagus"}, headers={"X-Internal-Key": "rahasia-123"}).status_code == 200

def test_model_gagal_dimuat_503_dan_service_tetap_hidup(monkeypatch):
    monkeypatch.setitem(sentimen.STATE, "bundle", None)
    monkeypatch.setitem(sentimen.STATE, "error", "FileNotFoundError")
    r = client.post(URL, json={"teks": "bagus"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    s = client.get(URL + "/status")
    assert s.status_code == 503 and s.json()["model_error"] == "FileNotFoundError"
    assert client.get("/health").status_code == 200  # endpoint lain tidak terganggu
    assert client.post("/api/v1/classify", json={"pertanyaan": "harga gel polish?"}).status_code == 200

def test_load_path_salah_tidak_melempar(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SENTIMEN_MODEL_PATH", tmp_path / "tidak_ada.joblib")
    asli = dict(sentimen.STATE)
    try:
        sentimen.load()  # tidak boleh raise
        assert sentimen.STATE["bundle"] is None and sentimen.STATE["error"]
    finally:
        sentimen.STATE.update(asli)

def test_log_tidak_memuat_isi_teks(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="ae.sentimen"):
        client.post(URL, json={"teks": "RAHASIA-PELANGGAN-0812345 bagus"})
    assert "RAHASIA" not in caplog.text and "sentimen n=1" in caplog.text
