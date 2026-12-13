# Eksplorasi caption K-RISMA FILKOM UB

Gunakan Python 3.13. Dari folder FP jalankan:

    python -m pip install -r requirements.txt
    python analisis.py

CSV sumber memuat unggahan yang sama dengan JSON di proyek awal. Waktu posted_at menggunakan UTC. Rentang tanggal dalam ringkasan memakai WIB.

## Membaca hasil

- hasil/post.csv memuat seluruh unggahan beserta tema. Gunakan ini untuk frekuensi publikasi.
- hasil/unik.csv memuat satu wakil per teks bersih. Urutkan jarak dari kecil ke besar untuk mencari contoh yang dekat dengan pusat kelompok. Silhouette negatif menunjukkan teks yang rata-rata lebih dekat ke kelompok lain.
- hasil/cluster.csv memuat sepuluh fitur dengan bobot centroid tertinggi dan URL contoh terdekat.
- hasil/evaluasi.csv membandingkan K pada matriks yang sama. Silhouette lebih tinggi dan Davies–Bouldin (DBI) lebih rendah lebih baik. Inertia mengukur jumlah kuadrat jarak ke pusat masing-masing dan cenderung turun saat K bertambah.

Nama tema diberikan secara manual setelah membaca fitur dan contoh. Tinjau kembali pemetaan jika mengganti data atau parameter. PDF merupakan ringkasan interpretasi dari eksperimen ini dan tidak diperbarui otomatis.
