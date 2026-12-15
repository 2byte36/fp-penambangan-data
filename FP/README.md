# Pengelompokan caption Instagram K-RISMA FILKOM UB

Analisis menggunakan 200 unggahan [@krismafilkomub](https://www.instagram.com/krismafilkomub/) di `datasets/dataset-krismafilkomub.csv`. Sepuluh unggahan yang URL-nya tercantum dalam `datasets/uji.json` disisihkan untuk inferensi. Berkas JSON tersebut merupakan salinan data uji yang diberikan dari proyek skripsi; seluruh 10 URL dan caption aslinya juga ada dalam dataset 200 unggahan ini. Sisanya menjadi 190 unggahan latih.

## Cara menjalankan

Gunakan Python 3.13. Dari folder `FP`, jalankan:

```bash
python -m pip install -r requirements.txt
python analisis.py
```

Program membaca kedua berkas di `datasets/` dan menulis ulang lima CSV di `hasil/`.

## Pembagian data dan metode

1. Pisahkan 10 URL uji sebelum melatih model. Caption dibersihkan dengan aturan yang sama pada data latih dan uji. Jika caption latih setelah pembersihan identik dengan caption uji, caption latih itu dikeluarkan dari pelatihan. Pada data ini tidak ada yang sama, sehingga 190 unggahan tetap digunakan. Pemeriksaan ini tidak menjamin tidak ada caption yang mirip tetapi tidak identik.
2. Dari 190 unggahan latih terdapat 140 caption bersih yang berbeda. Setiap caption unik dipakai sekali untuk melatih TF-IDF dan K-Means; duplikat tetap dihitung saat menyajikan jumlah unggahan. Kosa kata dan bobot TF-IDF dipelajari hanya dari caption latih.
3. K-Means dicoba untuk K = 2 sampai 15. Model dengan rata-rata Silhouette tertinggi pada 140 caption latih dipilih. Model terpilih adalah K = 14 dengan Silhouette 0,1629 dan Davies-Bouldin Index 2,3640. Silhouette yang rendah menunjukkan pemisahan kelompok masih lemah. Kedua skor ini dihitung pada data latih, bukan data uji.
4. Empat belas cluster hasil model digabung secara manual menjadi lima tema umum berdasarkan kata dominan dan contoh caption latih terdekat dengan pusat cluster. Ini bukan model K-Means dengan lima cluster. Nomor dan interpretasi cluster dapat berubah jika data atau parameter berubah; periksa kembali pemetaan `TEMA` di `analisis.py`.
5. Sepuluh caption uji ditransformasi dengan TF-IDF yang sudah dilatih, lalu masing-masing ditempatkan pada cluster terdekat. Uji ini bukan pengukuran akurasi karena tidak ada label benar sebagai pembanding.

Sepuluh URL uji tersebut menghasilkan delapan caption bersih yang berbeda: tiga unggahan memiliki caption bersih yang sama. Ketiganya tetap dihitung sebagai tiga unggahan, sehingga hasil uji tidak mewakili sepuluh contoh teks yang sepenuhnya berbeda.

## Hasil

| Tema umum | Unggahan latih | Unggahan uji |
| --- | ---: | ---: |
| Informasi kegiatan dan ucapan | 82 | 4 |
| Organisasi dan kepengurusan | 39 | 0 |
| Rekrutmen dan pengumuman | 31 | 5 |
| Apresiasi dan prestasi | 23 | 0 |
| Edukasi riset dan teknologi | 15 | 1 |
| Total | 190 | 10 |

[cluster.csv](hasil/cluster.csv) memuat jumlah unggahan, fitur dominan, dan contoh untuk setiap cluster. [post.csv](hasil/post.csv) memuat hasil setiap unggahan latih, sedangkan [unik.csv](hasil/unik.csv) memuat setiap caption latih unik. [evaluasi.csv](hasil/evaluasi.csv) berisi perbandingan K dan [inferensi.csv](hasil/inferensi.csv) berisi hasil untuk setiap unggahan uji. Jarak pada hasil inferensi adalah jarak ke pusat cluster, bukan probabilitas atau tingkat keyakinan.
