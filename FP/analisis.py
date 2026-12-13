"""Jalankan python analisis.py dari direktori mana pun."""
from pathlib import Path
import re
import unicodedata
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, davies_bouldin_score
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
out = root / 'hasil'
out.mkdir(exist_ok=True)
data = pd.read_csv(root / 'datasets/dataset-krismafilkomub.csv')
stop = set("""di ke dari dan yang untuk pada oleh ini itu dengan adalah atau dalam
kami kita kamu akan juga ada bisa para telah agar sebagai serta yuk ya halo hai
the of to and a in for is on you risma krisma krismatik people filkom ub
krismafilkomub satulogikakreasikandunia""".split())

def bersihkan(teks):
    teks = unicodedata.normalize('NFKC', teks).lower()
    teks = re.split(r'\big\s*:\s*@?krismafilkomub', teks)[0]
    teks = re.sub(r'https?://\S+|www\.\S+|\S*@\w+\S*', ' ', teks)
    return ' '.join(t for t in re.findall(r'[a-z]{2,}', teks) if t not in stop)

data['bersih'] = data.caption.fillna('').map(bersihkan)
unik = data.loc[data.bersih.ne('')].drop_duplicates('bersih').copy().reset_index(drop=True)
tf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=.95)
X = tf.fit_transform(unik.bersih)
print(X.shape, 'vektor nol', (X.getnnz(axis=1)==0).sum())
assert X.getnnz(axis=1).min() > 0
skor = []
model = {}
with threadpool_limits(limits=1):
    for k in range(2,11):
        m = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X)
        s = silhouette_samples(X, m.labels_)
        skor.append([k,s.mean(),davies_bouldin_score(X.toarray(),m.labels_),m.inertia_])
        model[k] = m,s
evaluasi = pd.DataFrame(skor, columns=['K','silhouette','DBI','inertia'])
print(evaluasi)
k = int(evaluasi.loc[evaluasi.silhouette.idxmax(),'K'])
m,s = model[k]
unik['cluster'] = m.labels_ + 1
unik['silhouette'] = s
unik['jarak'] = m.transform(X).min(axis=1)
unik['jumlah_post'] = unik.bersih.map(data.bersih.value_counts())
baris = []
for c,g in unik.groupby('cluster'):
    fitur = tf.get_feature_names_out()[m.cluster_centers_[c-1].argsort()[::-1][:10]]
    contoh = g.nsmallest(3,'jarak')
    print(c,len(g),g.jumlah_post.sum(),fitur, [x[:55] for x in contoh.caption])
    baris.append([c,len(g),g.jumlah_post.sum(),g.silhouette.mean(),', '.join(fitur),contoh.post_url.iloc[0]])
ringkas = pd.DataFrame(baris,columns=['cluster','unik','post','silhouette','fitur','contoh_url'])

# Interpretasi manual berdasarkan fitur dan caption terdekat pada data ini.
tema = dict(enumerate([
    'Pengumuman umum dan info lomba', 'Rekrutmen staf dan intern',
    'Kampanye Intern XIV', 'Pengenalan divisi dan kepengurusan',
    'Promosi kegiatan mitra', 'Apresiasi bulanan per divisi',
    'Ucapan hari besar', 'Apresiasi bulanan anggota',
    'Apresiasi prestasi lomba', 'Edukasi riset dan teknologi'
], start=1))
for tabel in (unik, ringkas):
    tabel['tema'] = tabel.cluster.map(tema)
post = data.merge(unik[['bersih','cluster','tema','jarak','silhouette']],how='left',validate='many_to_one')
assert post.tema.notna().all()
for nama, tabel in [('post',post),('unik',unik),('cluster',ringkas),('evaluasi',evaluasi)]:
    tabel.to_csv(out / f'{nama}.csv',index=False,encoding='utf-8-sig')
