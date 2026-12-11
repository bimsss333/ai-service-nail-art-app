# Hasil Model Sentimen (SmSA, TF-IDF + LinearSVC/LogReg)

Semua angka di bawah dari `train.py` / `eval_maps.py` yang sudah dijalankan (lihat `results/metrics.json`, `results/maps_summary.json`).

## Dataset
- SmSA (IndoNLU), ulasan/komentar bahasa Indonesia dari beberapa platform online, 3 kelas: positive / neutral / negative. Dipakai 3 kelas apa adanya (tidak digabung).
- Split resmi: train 11000, valid 1260, test 500.
- Sumber: https://github.com/IndoNLP/indonlu (folder `dataset/smsa_doc-sentiment-prosa`) dan https://huggingface.co/datasets/indonlp/indonlu (config `smsa`). Lisensi: MIT (sesuai dataset card IndoNLU di Hugging Face).
- Sitasi: Purwarianti & Crisdayanti (2019) untuk SmSA; Wilie et al. (2020) untuk IndoNLU (https://arxiv.org/abs/2009.05387).

## Cara pilih model
Grid yang sama untuk dua model (ngram 1-1/1-2, min_df 1/2, C 0.1/1/10, class_weight none/balanced = 24 kombinasi), dipilih dari macro F1 di split **valid**. Test dipakai sekali untuk lapor. Model dilatih di train saja.

| Model | Macro F1 valid | Macro F1 test | Akurasi test | Param terbaik |
|---|---|---|---|---|
| TF-IDF + LogisticRegression | 0.857 | 0.750 | 0.790 | {'ngram_range': [1, 2], 'min_df': 2, 'C': 10, 'class_weight': 'balanced'} |
| TF-IDF + LinearSVC | 0.864 | 0.779 | 0.818 | {'ngram_range': [1, 2], 'min_df': 2, 'C': 1, 'class_weight': 'balanced'} |

**Terpilih (macro F1 valid tertinggi): TF-IDF + LinearSVC.** Selisih valid kecil (0.008), jadi kedua model belum tentu beda nyata; tidak ada uji statistik.

Catatan: macro F1 test lebih rendah dari valid; test cuma 500 contoh dan kelas neutral (88 contoh) paling susah, jadi angka test wajar goyang.

### TF-IDF + LogisticRegression - per kelas (test)
| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.743 | 0.951 | 0.834 | 204 |
| neutral | 0.691 | 0.534 | 0.603 | 88 |
| positive | 0.901 | 0.740 | 0.813 | 208 |

Confusion matrix (baris = sebenarnya, kolom = prediksi; urutan negative, neutral, positive):
```
[194, 5, 5]
[29, 47, 12]
[38, 16, 154]
```
Macro F1 jika hanya baris positive/negative di test (neutral dibuang dari acuan): 0.865

Gambar: `results/cm_logreg.png`

### TF-IDF + LinearSVC - per kelas (test)
| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.775 | 0.946 | 0.852 | 204 |
| neutral | 0.762 | 0.545 | 0.636 | 88 |
| positive | 0.894 | 0.808 | 0.848 | 208 |

Confusion matrix (baris = sebenarnya, kolom = prediksi; urutan negative, neutral, positive):
```
[193, 4, 7]
[27, 48, 13]
[29, 11, 168]
```
Macro F1 jika hanya baris positive/negative di test (neutral dibuang dari acuan): 0.892

Gambar: `results/cm_linearsvc.png`

## Uji ke ulasan asli Google Maps The Nail Palace

- Diambil dari halaman Google Maps (tampilan tanpa login) pada 11 Des 2026. Total **16 ulasan**, rating 4,8. Sebaran bintang dari ringkasan Maps: 5★ = 12, 4★ = 4, 3★/2★/1★ = 0.
- Tanpa login, Maps cuma menampilkan **5 dari 16 ulasan** (11 sisanya di balik tombol login, tidak dipaksa). Dari 5 itu, **2 punya teks**, 3 hanya bintang.
- Nama pengulasnya tidak disimpan; hanya teks + bintang + waktu relatif (`maps_reviews_nonames.csv`).
- Bintang dipakai sebagai label lemah: 4-5 = positive, 1-2 = negative, 3 = netral (skip). Teks ulasan 1 yang tampil terpotong ("…") oleh Maps.

| # | Teks | Bintang | Label lemah | Prediksi | Confidence* |
|---|---|---|---|---|---|
| 1 | Aku rekomendasiin warnaiin kuku disini bagus banget hasilnya 💅🏻♥️ bisa home service, aku p… | 5 | positive | positive | 0.6547 |
| 2 | Bagus sekali | 4 | positive | positive | 0.7292 |
| 3 | (tanpa teks) | 5 | positive | - | - |
| 4 | (tanpa teks) | 4 | positive | - | - |
| 5 | (tanpa teks) | 5 | positive | - | - |

Hasil: 2 ulasan bersteks dievaluasi, 2 cocok dengan label bintang (2/2). **n terlalu kecil dan semuanya positif**: ini cuma sanity check, bukan bukti akurasi; tidak ada contoh negatif/netral di data asli. *Confidence = softmax dari margin LinearSVC, bukan probabilitas terkalibrasi.

Untuk dapat 16 ulasan lengkap: login Google lalu salin teks + bintang (tanpa nama) ke `maps_reviews_nonames.csv`, jalankan `python eval_maps.py`.

## Keterbatasan
- SmSA umum (restoran, hotel, dll), bukan khusus salon kuku; domain berbeda.
- Data asli Nail Palace hampir semua 5★/4★, jadi kemampuan mendeteksi ulasan negatif tidak teruji di domain ini.
- IndoBERT tidak dicoba (opsional); baseline scikit-learn saja.
