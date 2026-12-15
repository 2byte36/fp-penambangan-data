"""Pengelompokan caption Instagram K-RISMA FILKOM UB."""
from pathlib import Path
import json
import re
import unicodedata

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_samples
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
STOP = set("""di ke dari dan yang untuk pada oleh ini itu dengan adalah atau dalam
kami kita kamu akan juga ada bisa para telah agar sebagai serta yuk ya halo hai
the of to and a in for is on you risma krisma krismatik people filkom ub
krismafilkomub satulogikakreasikandunia""".split())
PENUTUP = (
    'ikuti dan pantau terus sosial media kami',
    'pantau terus sosial media kami',
    'stay tuned untuk berbagai update menarik lainnya melalui media sosial',
)


def bersihkan(teks):
    teks = unicodedata.normalize('NFKC', teks).lower()
    isi = []
    for baris in teks.splitlines():
        awal = re.sub(r'^\W+', '', baris)
        if awal.startswith(PENUTUP):
            break
        if re.match(r'(ig|instagram|youtube|web|website|e-?mail|line) *: *(@?krisma|k-risma|@447snohl)', awal):
            break
        if awal.startswith('contact person') or re.match(r'(cp|ig|instagram|line|website|email) *:', awal):
            continue
        if re.search(r'(08|62)([ -]?\d){8,13}', baris):
            continue
        isi.append(baris)

    teks = re.sub(r'https?://\S+|www\.\S+|\S*@\w+\S*', ' ', ' '.join(isi))
    kata = re.findall(r'[a-z]{2,}', teks)
    return ' '.join(k for k in kata if k not in STOP)


def praproses(data):
    data['bersih'] = data.caption.fillna('').map(bersihkan)
    if data.bersih.eq('').any():
        raise ValueError('Ada caption kosong setelah pembersihan.')
    unik = data.drop_duplicates('bersih').copy().reset_index(drop=True)
    unik['jumlah_post'] = unik.bersih.map(data.bersih.value_counts())
    return unik


def ekstraksi_fitur(teks):
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)
    X = tf.fit_transform(teks)
    if (X.getnnz(axis=1) == 0).any():
        raise ValueError('Ada caption tanpa fitur TF-IDF. Periksa min_df.')
    return X, tf


def pilih_model(X):
    skor = []
    padat = X.toarray()  # Davies-Bouldin memerlukan matriks padat.
    skor_terbaik = -float('inf')
    with threadpool_limits(limits=1):
        for k in range(2, 16):
            model = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X)
            sil = silhouette_samples(X, model.labels_)
            rata = sil.mean()
            dbi = davies_bouldin_score(padat, model.labels_)
            skor.append([k, rata, dbi, model.inertia_])
            if rata > skor_terbaik:
                skor_terbaik = rata
                pilihan = model
                sampel = sil
    evaluasi = pd.DataFrame(skor, columns=['K', 'silhouette', 'DBI', 'inertia'])
    return pilihan, sampel, evaluasi


def ringkas_cluster(unik, model, fitur):
    baris = []
    for c, grup in unik.groupby('cluster'):
        pusat = model.cluster_centers_[c - 1]
        urutan = pusat.argsort()[::-1]
        baris.append({
            'cluster': c,
            'unik': len(grup),
            'post': grup.jumlah_post.sum(),
            'silhouette': grup.silhouette.mean(),
            'fitur': ', '.join(fitur[urutan[:10]]),
            'contoh_url': grup.loc[grup.jarak.idxmin(), 'post_url'],
        })
    return pd.DataFrame(baris)


# Nama umum ditafsirkan dari fitur dan contoh caption pada setiap cluster latih.
TEMA = {
    1: 'Organisasi dan kepengurusan',
    2: 'Apresiasi dan prestasi',
    3: 'Rekrutmen dan pengumuman',
    4: 'Informasi kegiatan dan ucapan',
    5: 'Apresiasi dan prestasi',
    6: 'Organisasi dan kepengurusan',
    7: 'Edukasi riset dan teknologi',
    8: 'Informasi kegiatan dan ucapan',
    9: 'Organisasi dan kepengurusan',
    10: 'Informasi kegiatan dan ucapan',
    11: 'Informasi kegiatan dan ucapan',
    12: 'Rekrutmen dan pengumuman',
    13: 'Apresiasi dan prestasi',
    14: 'Organisasi dan kepengurusan',
}


def main():
    data = pd.read_csv(ROOT / 'datasets/dataset-krismafilkomub.csv')
    with (ROOT / 'datasets/uji.json').open(encoding='utf-8') as file:
        uji = pd.DataFrame(json.load(file)['posts'])
    if uji.post_url.duplicated().any() or not uji.post_url.isin(data.post_url).all():
        raise ValueError('URL data uji harus unik dan ada dalam dataset.')

    latih = data.loc[~data.post_url.isin(uji.post_url)].copy()
    uji['bersih'] = uji.caption.fillna('').map(bersihkan)
    if uji.bersih.eq('').any():
        raise ValueError('Ada caption uji kosong setelah pembersihan.')
    latih['bersih'] = latih.caption.fillna('').map(bersihkan)
    duplikat_uji = latih.bersih.isin(uji.bersih)
    print(f'{len(latih)} unggahan latih, {len(uji)} unggahan uji; '
          f'{duplikat_uji.sum()} caption latih sama dengan uji dikeluarkan dari pelatihan')
    latih = latih.loc[~duplikat_uji].copy()
    unik = praproses(latih)
    X, tf = ekstraksi_fitur(unik.bersih)
    fitur = tf.get_feature_names_out()
    model, sil, evaluasi = pilih_model(X)
    unik['cluster'] = model.labels_ + 1
    unik['silhouette'] = sil
    unik['jarak'] = model.transform(X).min(axis=1)
    ringkas = ringkas_cluster(unik, model, fitur)
    print(f'{len(unik)} caption latih unik, {len(fitur)} fitur')
    print(evaluasi.to_string(index=False))
    print(f'K terpilih: {model.n_clusters}')
    if model.n_clusters != len(TEMA):
        print(ringkas.to_string(index=False))
        raise ValueError('Jumlah cluster berubah. Tinjau kembali TEMA sebelum menyimpan hasil.')
    for tabel in (unik, ringkas):
        tabel['tema'] = tabel.cluster.map(TEMA)
    kolom = ['bersih', 'cluster', 'tema', 'jarak', 'silhouette']
    post = latih.merge(unik[kolom], on='bersih', how='left', validate='many_to_one')

    X_uji = tf.transform(uji.bersih)
    if (X_uji.getnnz(axis=1) == 0).any():
        raise ValueError('Ada caption uji tanpa fitur yang dikenal model.')
    uji['cluster'] = model.predict(X_uji) + 1
    uji['tema'] = uji.cluster.map(TEMA)
    uji['jarak'] = model.transform(X_uji).min(axis=1)
    out = ROOT / 'hasil'
    out.mkdir(exist_ok=True)
    for nama, tabel in [('post', post), ('unik', unik), ('cluster', ringkas),
                        ('evaluasi', evaluasi), ('inferensi', uji)]:
        tabel.to_csv(out / f'{nama}.csv', index=False, encoding='utf-8-sig')
    print('\nHasil inferensi:')
    print(uji[['post_url', 'cluster', 'tema', 'jarak']].to_string(index=False))


if __name__ == '__main__':
    main()
