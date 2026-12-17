Proyek Akhir Pembelajaran Mesin Statistika
# PatternLab
PatternLab merupakan aplikasi berbasis web yang dirancang untuk memudahkan pengguna dalam melakukan analisis data menggunakan metode Machine Learning tanpa perlu menulis kode pemrograman.
Melalui PatternLab, pengguna dapat mengunggah dataset, memilih metode analisis, mengatur parameter model, serta melihat hasil analisis secara interaktif.

## Fitur Utama
- **Upload Data** — Mengunggah dataset dalam format CSV.
- **Supervised Learning** — Melakukan analisis menggunakan algoritma pembelajaran terawasi.
- **Unsupervised Learning** — Menemukan pola dan mengelompokkan data menggunakan algoritma pembelajaran tidak terawasi.
- **Pengaturan Parameter** — Menyesuaikan parameter algoritma sesuai kebutuhan.
- **Visualisasi Hasil** — Menampilkan hasil analisis dalam bentuk tabel, grafik, dan visualisasi lainnya.

## Alur Penggunaan
1. Buka aplikasi PatternLab.
2. Unggah dataset dalam format CSV.
3. Pilih jenis analisis: Supervised Learning atau Unsupervised Learning.
4. Tentukan fitur dan algoritma yang akan digunakan.
5. Atur parameter model.
6. Jalankan analisis dan lihat hasilnya pada halaman Results.

## Teknologi yang Digunakan
- Python

Packages:
- streamlit
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- plotly
- scikit-fuzzy

## Struktur Proyek
```text
App.py
home.py
requirements.txt
pages:
    1_Upload_Data.py
    2_Supervised.py
    3_Unsupervised.py
    4_Results.py
```

## Instalasi dan Menjalankan Aplikasi
**1. Clone repository**
Clone repository PatternLab melalui GitHub Desktop dengan memilih menu File lalu Clone Repository, kemudian pilih repository yang akan digunakan dan tentukan lokasi penyimpanannya.

**2. Masuk ke direktori proyek**
```bash
cd ml-deployment-app
```

**3. Install library**
```bash
pip install -r requirements.txt
```

**4. Jalankan aplikasi**
```bash
streamlit run App.py
```

## Tim Pengembang
Proyek ini dikembangkan oleh Kelompok G sebagai bagian dari mata kuliah Machine Learning.

| No. | Nama | NIM | Pembagian Tugas |
|---|---|---|---|
| 1 | Rizki Desta Maharani | 24031030027 | 
Supervised Learning page, model training & prediction|
| 2 | Firnie Nazwa Salsabila | 24031030036 | 
Home page, sidebar navigation, requirements.txt (package management), About Us page |
| 3 | Riyadh Firdaus | 24031030043 | 
Supervised model evaluation, evaluation visualization, Results page |
| 4 | Hasna Dwi Khairunnisa | 24031030048 | Unsupervised Learning page, clustering algorithms & evaluation |
| 5 | Azarine Dzakia Isra | 24031030050 | Upload Data page, dataset preview & information, data preprocessing |