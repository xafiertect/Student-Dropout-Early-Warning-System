# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

**Jaya Jaya Institut** merupakan salah satu institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi yang sangat baik. Meskipun demikian, institusi ini menghadapi tantangan serius berupa tingginya jumlah mahasiswa yang tidak menyelesaikan pendidikannya (*dropout*). Berdasarkan data historis sebanyak **4.424 mahasiswa**, tercatat **1.421 mahasiswa (32,12%)** mengalami *dropout*, **2.209 mahasiswa (49,93%)** berhasil lulus (*Graduate*), dan **794 mahasiswa (17,95%)** masih berstatus aktif (*Enrolled*).

Tingginya rasio *dropout* hampir 1 dari 3 mahasiswa berdampak langsung terhadap reputasi akademik, efektivitas program pendidikan, serta keberlanjutan finansial institusi. Oleh karena itu, Jaya Jaya Institut membutuhkan sistem analitik dan deteksi dini (*early warning system*) berbasis data agar mahasiswa yang berisiko tinggi *dropout* dapat diidentifikasi secepat mungkin dan diberikan program bimbingan khusus.

### Permasalahan Bisnis
1. **Tingginya tingkat *dropout* mahasiswa (32,12%)** di berbagai program studi tanpa adanya mekanisme deteksi risiko secara proaktif.
2. **Belum terpetakannya faktor-faktor pendorong utama *dropout*** secara kuantitatif—baik dari sisi performa akademik awal (Semester 1 & 2), status finansial (pembayaran SPP, tunggakan, beasiswa), maupun karakteristik demografi dan jadwal perkuliahan.
3. **Belum tersedianya dashboard pemantauan terpusat** bagi pimpinan dan tim akademik untuk memonitor tren performa serta risiko *dropout* lintas program studi.
4. **Belum tersedianya prototipe sistem prediksi berbasis *machine learning*** yang mudah digunakan oleh dosen wali/staf akademik untuk mengidentifikasi mahasiswa aktif (`Enrolled`) yang memerlukan intervensi bimbingan khusus segera.

### Cakupan Proyek
Proyek ini mencakup seluruh siklus *end-to-end* proyek *data science*:
1. **Business & Data Understanding**: Eksplorasi mendalam terhadap 4.424 data mahasiswa (37 atribut) meliputi faktor akademik Semester 1–2, kondisi finansial, demografi, dan program studi pada [`notebook.ipynb`](notebook.ipynb).
2. **Data Preparation & Feature Engineering**: Pemisahan kohort historis (`Dropout` vs `Graduate`, n = 3.630) untuk pelatihan model *supervised* dan kohort mahasiswa aktif (`Enrolled`, n = 794) untuk simulasi deteksi dini, pembentukan 7 fitur turunan domain akademik & finansial (`Sem1_approval_rate`, `Sem2_approval_rate`, `Total_approved_units`, `Avg_sem_grade`, `Grade_diff`, `Approved_diff`, `Financial_risk_score`), serta *preprocessing pipeline* bebas *data leakage*.
3. **Modeling & Evaluation**: Komparasi 4 algoritma klasifikasi (*Logistic Regression*, *Random Forest*, *Gradient Boosting*, *Extra Trees*) menggunakan 5-Fold Stratified Cross-Validation serta *hyperparameter tuning* (`GridSearchCV`). Model terbaik (**Tuned Gradient Boosting Classifier**) mencapai **Accuracy 93,25%**, **Precision 90,94%**, **Recall 91,90%**, **F1-Score 91,42%**, dan **ROC-AUC 0,9728** pada *test set*.
4. **Business Dashboard**: Pembangunan dashboard interaktif menggunakan **Metabase** (`metabase.db.mv.db`) dengan 4 KPI utama, 8 visualisasi faktor kunci, dan 4 filter interaktif.
5. **Deployment Prototipe ML**: Pembangunan aplikasi web **Streamlit** (`app.py`) untuk prediksi risiko individual, prediksi *batch* (termasuk skrining 794 mahasiswa aktif), serta rekomendasi intervensi otomatis, yang siap dijalankan lokal maupun di-deploy ke **Streamlit Community Cloud**.

### Persiapan

**Sumber data:** [Dicoding Academy — Students' Performance Dataset](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance) (diadaptasi dari UCI Machine Learning Repository: *Predict Students' Dropout and Academic Success*, Realinho et al., 2021). File dataset juga disertakan secara lokal pada [`data.csv`](data.csv).

**Setup environment (Python 3.11 direkomendasikan):**
```bash
# 1. Buat dan aktifkan virtual environment
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 2. Instal seluruh dependensi proyek
pip install -r requirements.txt
```

## Business Dashboard

Dashboard bisnis dibuat menggunakan **Metabase** dengan nama **"Jaya Jaya Institut — Student Dropout & Performance Dashboard"** dan telah diekspor beserta seluruh dataset internalnya (4.424 baris mahasiswa yang sudah di-decode label kategorikalnya) ke dalam file *standalone* [`metabase.db.mv.db`](metabase.db.mv.db).

![Jaya Jaya Institut Business Dashboard](dashboard.jpg)

### Kredensial Akses Metabase
- **Email:** `root@mail.com`
- **Password:** `root123`

### Cara Menjalankan Dashboard Metabase dari `metabase.db.mv.db`
```bash
docker run -d -p 3000:3000 \
  -v "$(pwd)/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" \
  --name metabase \
  metabase/metabase
```
Setelah container aktif, buka `http://localhost:3000`, login menggunakan kredensial di atas, lalu buka koleksi **Jaya Jaya Institut Analytics** → **Jaya Jaya Institut — Student Dropout & Performance Dashboard**.

### Komponen & Temuan Utama pada Dashboard
Dashboard dilengkapi **4 filter interaktif** (*Study Program*, *Gender*, *Attendance Time*, dan *Scholarship Holder*) serta **12 kartu visualisasi**:
1. **Ringkasan KPI Utama**: Total Mahasiswa (**4.424**), Total Dropout (**1.421**), Dropout Rate (**32,1%**), dan Graduation Rate (**49,9%**).
2. **Student Status Distribution (Donut Chart)**: Memperlihatkan proporsi *Graduate* (49,9%), *Dropout* (32,1%), dan *Enrolled* (18,0%).
3. **Dropout Rate by Tuition Fee Status & Financial Profile (Bar & Row Charts)**: Menunjukkan lonjakan ekstrem *dropout* pada mahasiswa dengan SPP menunggak (**86,6%** vs **24,7%** untuk SPP lancar) dan profil *Debtor tanpa Beasiswa* (**67,1%**) dibandingkan *Non-Debtor Penerima Beasiswa* (**10,1%**).
4. **Academic Performance Gap — Sem 1 vs Sem 2 (Grouped Bar Charts)**: Mahasiswa *dropout* hanya meluluskan rata-rata **2,55 unit (Sem 1)** dan merosot menjadi **1,94 unit (Sem 2)** dengan rata-rata nilai **7,26 → 5,90**, jauh tertinggal dari mahasiswa *Graduate* (**6,23 → 6,18 unit**; nilai **12,64 → 12,70**).
5. **Dropout Rate by Age Group & Gender–Attendance Schedule (Bar Charts)**: Mahasiswa usia masuk **26–35 tahun (57,6%)** dan **36+ tahun (53,1%)** serta segmen **Male - Evening (55,6%)** memiliki kerentanan tertinggi.
6. **Dropout Rate by Study Program (Bar Chart — Seluruh 17 Prodi)**: Mengidentifikasi program studi berisiko tinggi seperti *Biofuel Production Technologies* (66,7%), *Equinculture* (55,3%), *Informatics Engineering* (54,1%), dan *Management (Evening)* (50,7%) dibandingkan prodi retensi terbaik seperti *Nursing* (15,4%) dan *Social Service* (18,3%).

## Menjalankan Sistem Machine Learning

Prototipe sistem deteksi dini *dropout* dibangun menggunakan **Streamlit** ([`app.py`](app.py)) dengan model terlatih **Tuned Gradient Boosting Classifier** yang tersimpan pada [`model/dropout_model.joblib`](model/dropout_model.joblib).

**Fitur utama prototipe:**
- **🎯 Prediksi Individual**: Input data profil, status finansial, dan performa akademik Semester 1–2 (dilengkapi *preset* simulasi cepat Risiko Tinggi/Sedang/Rendah), menghasilkan *Risk Gauge* probabilitas *dropout*, identifikasi faktor risiko spesifik, serta rekomendasi tindakan bimbingan khusus secara otomatis.
- **📂 Prediksi Batch & Mahasiswa Aktif**: Mendukung *upload* file CSV maupun skrining langsung pada seluruh **794 mahasiswa aktif (`Enrolled`)**, lengkap dengan distribusi risiko dan tombol unduh hasil prediksi (CSV).
- **📊 Performa Model & Insights**: Menampilkan metrik evaluasi model dan 10 fitur paling berpengaruh (*feature importance*).

**Link Streamlit Community Cloud:**
> 🔗 **[https://ISI-LINK-STREAMLIT-COMMUNITY-CLOUD-ANDA.streamlit.app](https://ISI-LINK-STREAMLIT-COMMUNITY-CLOUD-ANDA.streamlit.app)** *(Ganti tautan ini dengan URL publik setelah Anda menghubungkan repositori GitHub ke Streamlit Community Cloud)*

**Menjalankan prototipe secara lokal:**
```bash
# Pastikan environment telah aktif dan dependensi terinstal
pip install -r requirements.txt

# Jalankan aplikasi Streamlit
streamlit run app.py
```
Aplikasi dapat diakses melalui browser di `http://localhost:8501`.

## Conclusion

1. **Tingkat Dropout Sangat Tinggi dan Memerlukan Intervensi Proaktif**: Dari 4.424 mahasiswa di Jaya Jaya Institut, **32,12% (1.421 mahasiswa)** mengalami *dropout*. Artinya, hampir sepertiga mahasiswa gagal menyelesaikan studinya.
2. **Performa Akademik Tahun Pertama adalah Prediktor Terkuat**: Berdasarkan *feature importance* model terbaik, **`Sem2_approval_rate` (69,8%)**, **`Sem1_approval_rate` (7,1%)**, **`Tuition_fees_up_to_date` (3,9%)**, dan **`Total_approved_units` (2,9%)** menjadi faktor paling dominan dalam memprediksi risiko *dropout*. Penurunan kelulusan mata kuliah dan nilai dari Semester 1 ke Semester 2 menjadi sinyal peringatan paling akurat sebelum mahasiswa benar-benar keluar.
3. **Kendala Finansial Menjadi Pemicu Dropout Paling Ekstrem**: Mahasiswa yang tidak lancar membayar SPP memiliki tingkat *dropout* **86,6%** (3,5× lipat mahasiswa SPP lancar), dan mahasiswa berstatus *debtor* tanpa beasiswa memiliki *dropout* **67,1%**. Sebaliknya, keberadaan beasiswa mampu menekan *dropout* hingga **12,2%** (hanya **10,1%** pada penerima beasiswa non-debtor).
4. **Kesenjangan Risiko pada Kelompok Usia Dewasa, Kelas Malam, dan Prodi Tertentu**: Mahasiswa usia masuk ≥ 26 tahun (>53% *dropout*), mahasiswa kelas malam (42,9%, khususnya *Male - Evening* 55,6%), serta program studi *Equinculture* (55,3%), *Informatics Engineering* (54,1%), dan *Management (Evening)* (50,7%) memiliki tingkat retensi terendah.
5. **Model Machine Learning Siap Operasional untuk Deteksi Dini**: Model **Tuned Gradient Boosting Classifier** mencapai **ROC-AUC 0,9728**, **F1-Score 91,42%**, **Recall 91,90%**, dan **Precision 90,94%** pada *holdout test set*. Ketika diterapkan pada **794 mahasiswa aktif (`Enrolled`)**, model mengidentifikasi **333 mahasiswa (41,9%) berada pada kategori Risiko Tinggi (≥65%)** dan **131 mahasiswa (16,5%) pada kategori Risiko Sedang (35%–65%)** yang dapat segera menjadi target utama program bimbingan khusus.

### Rekomendasi Action Items

- **Operasionalkan Early Warning System di Akhir Semester 1 & Tengah Semester 2**: Wajibkan dosen wali dan staf akademik menjalankan skrining berkala menggunakan prototipe Streamlit (`app.py`) setiap akhir Semester 1 dan Semester 2. Prioritaskan pendampingan intensif bagi **333 mahasiswa aktif (`Enrolled`) berisiko tinggi** serta mahasiswa dengan rasio kelulusan mata kuliah di bawah 60% atau mengalami penurunan nilai antarsemester.
- **Luncurkan Program Restrukturisasi Pembayaran SPP & Bantuan Finansial Cepat**: Karena 86,6% mahasiswa dengan SPP menunggak berakhir *dropout*, bagian keuangan perlu membentuk skema deteksi keterlambatan pembayaran dini (H+14 setelah jatuh tempo) yang langsung menawarkan opsi cicilan fleksibel, penundaan bersyarat, atau bantuan dana darurat—bukan sekadar sanksi administratif/blokir KRS.
- **Perluas dan Arahkan Skema Beasiswa Retensi Berbasis Risiko**: Data membuktikan beasiswa menurunkan tingkat *dropout* dari 38,7% menjadi 12,2%. Alokasikan sebagian kuota beasiswa internal bagi mahasiswa *non-scholarship* yang menunjukkan potensi akademik namun mulai mengalami kendala finansial (*debtor* / tunggakan SPP).
- **Sediakan Program Remedial, Tutoring Sebaya, dan Bimbingan Akademik Terstruktur**: Khusus pada program studi dengan *dropout* tertinggi (*Informatics Engineering* 54,1%, *Equinculture* 55,3%, *Management Evening* 50,7%, *Basic Education* 44,3%), lakukan audit kurikulum mata kuliah Semester 1–2 yang tingkat ketidaklulusannya tinggi serta adopsi praktik retensi terbaik dari prodi *Nursing* (15,4%) dan *Social Service* (18,3%).
- **Hadirkan Layanan Pembelajaran Fleksibel bagi Mahasiswa Dewasa (≥26 Tahun) & Kelas Malam**: Mengingat tingkat *dropout* mencapai >53% pada kelompok usia ≥26 tahun dan 55,6% pada *Male - Evening*, sediakan rekaman kuliah asinkron, jadwal konsultasi dosen wali di luar jam kerja/akhir pekan, serta modul manajemen waktu kerja–kuliah.
- **Integrasikan Pemantauan Dashboard Metabase dalam Rapat Evaluasi Akademik Bulanan**: Gunakan dashboard Metabase (`metabase.db.mv.db`) sebagai laporan standar pimpinan fakultas dan kaprodi untuk memonitor pergerakan KPI *dropout rate*, status tunggakan SPP, dan efektivitas program bimbingan dari semester ke semester.
