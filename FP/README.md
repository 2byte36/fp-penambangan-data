# Pengelompokan caption Instagram K-RISMA FILKOM UB

Data berasal dari 200 unggahan [@krismafilkomub](https://www.instagram.com/krismafilkomub/). Setelah dibersihkan, ada 148 caption berbeda. Setiap teks dipakai sekali untuk melatih K-Means supaya caption yang berulang tidak terlalu memengaruhi pembentukan kelompok. Untuk menghitung seberapa sering tiap tema muncul, semua unggahan tetap dihitung.

## Cara menjalankan

Gunakan Python 3.13. Dari folder `FP`, jalankan:

```bash
python -m pip install -r requirements.txt
python analisis.py
```

Program membaca `datasets/dataset-krismafilkomub.csv` dan menulis ulang empat berkas di `hasil/`.

## Membaca hasil

Buka [cluster.csv](hasil/cluster.csv) untuk melihat tema dan contoh unggahan. Misalnya, kelompok informasi lomba dan kegiatan berisi 25 unggahan dengan 23 teks berbeda. Rinciannya ada di [post.csv](hasil/post.csv) untuk setiap unggahan dan [unik.csv](hasil/unik.csv) untuk setiap teks berbeda.

[Evaluasi K = 2 sampai 15](hasil/evaluasi.csv) menunjukkan skor Silhouette tertinggi pada K = 14 (0,1537). Skornya masih rendah. K-Means mengelompokkan caption berdasarkan kemiripan kata yang diukur dengan TF-IDF, jadi satu seri seperti *New Journey* bisa masuk ke beberapa kelompok.

Nama tema ditentukan secara manual dari kata yang menonjol dan contoh caption. Kalau data atau parameter berubah, periksa lagi nama tema di `TEMA` dalam [analisis.py](analisis.py).
