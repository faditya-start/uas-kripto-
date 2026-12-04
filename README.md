# AES-GCM vs ChaCha20-Poly1305 + Steganografi LSB + Steganalisis ML

Eksperimen riset untuk UAS Kriptografi. Dua algoritma enkripsi terautentikasi, **AES-GCM** dan **ChaCha20-Poly1305**, dibandingkan dari sisi kecepatan dan dampaknya ketika hasil enkripsi disisipkan ke gambar dengan steganografi **LSB**. Lalu pengklasifikasi machine learning mencoba mendeteksi gambar yang sudah disisipi (steganalisis).

## Alur eksperimen

1. Membuat 50 gambar cover sintetis (PNG 512×512).
2. Untuk tiap ukuran payload (1 KB, 5 KB, 10 KB):
   - Benchmark AES-GCM dan ChaCha20-Poly1305 (50 iterasi) serta validasi integritas.
   - Enkripsi payload, lalu sisipkan ke semua gambar cover dengan LSB.
   - Hitung kualitas gambar: MSE, PSNR, SSIM.
   - Ekstrak dan dekripsi untuk memastikan hasilnya kembali utuh.
3. Steganalisis untuk tiap kombinasi (algoritma × ukuran payload):
   - Dataset seimbang: 50 cover + 50 stego.
   - Ekstraksi sekitar 54 fitur statistik per gambar (statistik kanal warna, histogram, entropi, dan lainnya).
   - Latih Random Forest dan SVM dengan 5-fold cross-validation, lalu evaluasi pada 20% data uji.
4. Simpan laporan CSV, grafik PNG, dan ringkasan di konsol.

## Struktur

| Berkas | Fungsi |
|---|---|
| `main.py` | Orkestrator seluruh eksperimen |
| `config.py` | Konstanta: seed, ukuran kunci/nonce/tag, ukuran payload, parameter benchmark |
| `crypto_layer.py` | Enkripsi dan dekripsi AES-GCM dan ChaCha20-Poly1305 |
| `stego_layer.py` | Penyisipan dan ekstraksi LSB |
| `dataset.py` | Pembuatan gambar cover dan dataset |
| `metrics.py` | MSE, PSNR, SSIM |
| `steganalysis.py` | Ekstraksi fitur dan klasifikator RF/SVM |
| `visualizer.py` | Grafik hasil |

## Menjalankan

Butuh Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
python main.py
```

Seed acak diatur di `config.py` (`RANDOM_SEED = 42`) agar hasil dapat direproduksi. Berkas `requirements.txt` memuat versi acuan untuk Linux/Python 3.10–3.12 (dikomentari) dan versi yang kompatibel untuk Python 3.13+/Windows.

## Dependensi utama

`cryptography`, `opencv-python`, `numpy`, `scikit-learn`, `scikit-image`, `matplotlib`, `scipy`
