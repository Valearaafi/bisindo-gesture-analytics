# BISINDO Gesture Analytics — InkuSense

Repositori analitik data dan eksperimen *Machine Learning* untuk klasifikasi gestur alfabet statis **BISINDO** (*Bahasa Isyarat Indonesia*) (`A`–`Z`), yang dikembangkan sebagai fondasi riset dan pemodelan pada proyek **InkuSense**.

> **Catatan Ruang Lingkup:** Repositori ini berfokus secara khusus pada **analisis kualitas dataset, rekayasa fitur *landmark*, pelatihan model *Multilayer Perceptron* (MLP), serta evaluasi empiris performa model**. Berkas model siap *deployment* (`*.h5`, `*.tflite`, `*.pkl`) dan konfigurasi integrasi aplikasi mobile Flutter/Android sengaja tidak disertakan.

---

## 1. Gambaran Umum Proyek (*Project Overview*)

**BISINDO Gesture Analytics** mendokumentasikan alur kerja *Machine Learning* secara menyeluruh untuk mengklasifikasikan seluruh **26 huruf alfabet (`A`–`Z`)** pada Bahasa Isyarat Indonesia (**BISINDO**) dari citra gestur statis. Alih-alih melakukan klasifikasi langsung pada piksel citra RGB mentah, *pipeline* ini mengekstraksi **21 titik *landmark* tangan 3D** per tangan menggunakan **MediaPipe Hands** yang menghasilkan **63 fitur koordinat per tangan** (`21 × (x, y, z)`). Karena BISINDO mencakup gestur satu tangan maupun dua tangan, setiap sampel citra dikodekan ke dalam vektor *landmark* berdimensi **126 fitur** (`63` fitur tangan kiri + `63` fitur tangan kanan) dan diklasifikasikan menggunakan arsitektur **Multilayer Perceptron (MLP)** yang terregularisasi.

Dalam ekosistem pengembangan **InkuSense**, repositori ini berperan sebagai catatan analitik yang transparan—menghubungkan kualitas data *landmark*, ketimpangan kelas, dan geometri pose antarhuruf dengan pola kesalahan prediksi, kalibrasi *confidence*, serta ketahanan model terhadap *noise*.

---

## 2. Tujuan Proyek (*Project Objectives*)

- **Mengaudit kualitas ekstraksi *landmark*** pada `9.169` citra statis gestur BISINDO dengan mengukur tingkat keberhasilan deteksi (*detection yield*), kegagalan deteksi, serta komposisi deteksi satu tangan vs. dua tangan.
- **Menganalisis struktur geometris dan keterpisahan kelas** pada ruang fitur *landmark* berdimensi `126` sebelum tahap pemodelan (*missing values*, duplikasi vektor, varians antar-sendi, korelasi fitur, kemiripan pose rata-rata, dan proyeksi PCA 2D).
- **Merancang dan melatih model *Multilayer Perceptron* (MLP)** yang ringkas dan terregularisasi untuk klasifikasi vektor koordinat tangan 3D.
- **Mengevaluasi generalisasi dan diagnostik kesiapan model** melalui metrik klasifikasi standar, *confusion matrix*, pemeriksaan *overfitting/underfitting*, analisis *trade-off* *confidence threshold*, serta pengujian sensitivitas terhadap *noise* Gaussian.
- **Menyajikan dokumentasi eksperimen yang objektif**, termasuk keterbatasan metodologis seperti potensi *data leakage* akibat augmentasi sebelum pemisahan data, sebagai landasan perbaikan iterasi berikutnya.

---

## 3. Deskripsi Dataset (*Dataset Description*)

Dataset yang diarsipkan pada folder `data/` merupakan hasil ekstraksi numerik dari `9.169` citra RGB statis untuk `26` kelas huruf (`A`–`Z`), dengan komposisi awal `328`–`360` citra per kelas:

| Berkas | Dimensi / Jumlah | Deskripsi |
|---|---|---|
| `data/landmark_dataset_Bisindo.csv` | `7.549` baris × `127` kolom | Vektor *landmark* valid (`L_x1..L_z21`, `R_x1..R_z21`, ditambah kolom `label`) |
| `data/failed_images_Bisindo.csv` | `1.620` baris × `2` kolom | Log citra yang gagal dideteksi MediaPipe (`100%` `no_hand`, `0` `load_failed`) |

- **Tingkat Keberhasilan Deteksi MediaPipe (*Detection Yield*):** `82,3%` (`7.549` sampel valid dari `9.169` citra yang diproses).
- **Distribusi dan Ketimpangan Kelas:** Jumlah sampel valid per kelas berkisar antara `195` (`Y`, *yield* `59,5%`) dan `209` (`A`, *yield* `59,7%`) hingga `350` (`N`, *yield* `100,0%`) dan `355` (`M`, *yield* `100,0%`), menghasilkan rasio ketimpangan kelas sebesar **`1,82 : 1`**.
- **Komposisi Jumlah Tangan Terdeteksi:** Dari `7.549` sampel valid, sebanyak **`3.197` (`42,3%`)** terdeteksi dua tangan, **`2.003` (`26,5%`)** hanya terdeteksi pada slot tangan kiri (`Left`), dan **`2.349` (`31,1%`)** hanya terdeteksi pada slot tangan kanan (`Right`).

---

## 4. Pemrosesan Data & Ekstraksi Fitur (*Data Processing and Feature Extraction*)

1. **Ekstraksi *Landmark* Tangan Menggunakan MediaPipe Hands:**
   - Menggunakan `MediaPipe HandLandmarker` (`num_hands = 2`, `min_hand_detection_confidence = 0,3`, `min_hand_presence_confidence = 0,3`), setiap tangan yang terdeteksi menghasilkan **21 *landmark* anatomis** dengan koordinat `(x, y, z)`, yaitu **63 fitur koordinat per tangan** (`21 × 3`).
   - Penggabungan slot tangan kiri (`L_x1..L_z21`) dan tangan kanan (`R_x1..R_z21`) menghasilkan vektor **`126` fitur per sampel**. Jika hanya satu tangan yang terdeteksi, slot tangan yang tidak terdeteksi diisi dengan *zero-padding* (`0,0`).
2. **Augmentasi *Mirror-Flip* pada Level *Landmark*:**
   - Untuk menggandakan variasi orientasi tangan (*kidal* maupun *non-kidal*), pencerminan horizontal diterapkan langsung pada vektor *landmark* untuk seluruh `7.549` sampel valid:
     - Koordinat `x` pada slot aktif dicerminkan melalui `x' = 1 - x`, sementara nilai `y` dan `z` dipertahankan.
     - Isi slot `Left` dan `Right` ditukar (`L ↔ R`) agar tetap konsisten secara anatomis setelah pencerminan horizontal.
     - Slot kosong yang berisi *zero-padding* tetap bernilai `0,0` (mencegah kesalahan transformasi `1 - 0 = 1,0`).
   - Penggabungan sampel asli dan hasil cermin menggandakan jumlah dataset dari **`7.549` menjadi `15.098` sampel** (direproduksi pada `notebooks/02_training_mlp.ipynb`; berkas turunan `*_augmented.csv` dikecualikan melalui `.gitignore`).
3. **Normalisasi Fitur & *Label Encoding*:**
   - Seluruh `126` fitur koordinat (rentang awal `[-0,7172, 1,1259]` akibat kedalaman relatif `z` dan beberapa titik `x`/`y` yang sedikit melewati batas frame) diskalakan ulang ke rentang **`[0,0, 1,0]`** menggunakan `MinMaxScaler`.
   - Label kategori (`A`–`Z`) dikonversi menjadi bilangan bulat `0`–`25` melalui `LabelEncoder` lalu diubah ke format *one-hot encoding* berdimensi `26`.
4. **Pembagian Dataset Terstratifikasi (*Stratified Split* `70 / 15 / 15`):**
   - `10.568` sampel *training* (`70,0%`), `2.265` sampel *validation* (`15,0%`), dan `2.265` sampel *test* (`15,0%`) dengan proporsi kelas terjaga (`random_state = 42`).

---

## 5. Analisis Data Eksploratif (*Exploratory Data Analysis*)

Seluruh tahapan eksplorasi diimplementasikan secara *reproducible* pada [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) langsung dari berkas di `data/` dan `outputs/`:

- **Kelengkapan & Kualitas Data:** Ditemukan **`0` *missing value*** di seluruh `127` kolom serta **`0` konflik label lintas kelas**. Duplikasi persis di dalam kelas tercatat sebanyak `1.139` baris berulang (`6.410` vektor unik dari `7.549` baris). Pada slot tangan aktif (di luar *zero-padding*), rentang koordinat berada pada `x ∈ [-0,1125, 1,0944]`, `y ∈ [-0,0871, 1,1259]`, dan `z ∈ [-0,7172, 0,5380]`.
- ***Landmark* Paling Informatif:** Pengukuran simpangan baku pada tangan aktif menunjukkan variabilitas tertinggi terkonsentrasi pada **ujung-ujung jari** (*index*, *middle*, *ring*, dan *pinky tip*), sedangkan sendi pangkal telapak dan pergelangan tangan relatif stabil.
- **Struktur Korelasi Fitur (`126 × 126`):** Korelasi internal blok tangan cukup kuat (rata-rata `|r| = 0,708` pada blok `Left` dan `0,618` pada blok `Right`), sedangkan korelasi lintas tangan bernilai negatif ringan (`rata-rata r = -0,101`) akibat keberadaan gestur satu tangan dan dua tangan dalam satu representasi vektor.
- **Proyeksi PCA 2D:** Dua komponen utama pertama menangkap **`70,6%`** variansi fitur terstandarisasi (`PC1 = 42,9%`, `PC2 = 27,8%`).
- **Kemiripan Pose Antarhuruf:** Pasangan huruf dengan korelasi pose rata-rata `126`-D tertinggi adalah **`M–N` (`r = 0,9970`)**, diikuti `D–S` (`0,9964`), `K–T` (`0,9942`), `P–Q` (`0,9934`), dan `D–T` (`0,9928`). Selain itu, oklusi parsial pada huruf dua tangan—khususnya **`M` (`148` deteksi 1 tangan vs. `207` deteksi 2 tangan)** dan **`N` (`233` deteksi 1 tangan vs. `117` deteksi 2 tangan)**—menjelaskan secara langsung sumber kesalahan klasifikasi utama pada model.

---

## 6. Metodologi *Machine Learning* (*Machine Learning Methodology*)

Karena MediaPipe Hands sudah mengekstraksi fitur geometris tangan 3D yang terstruktur (`126` fitur tabular kontinu per gambar), algoritma **Multilayer Perceptron (MLP)** dipilih sebagai model klasifikasi utama dibanding arsitektur konvolusional (*CNN*) yang jauh lebih berat. Pendekatan berbasis koordinat *landmark* ini memangkas kompleksitas komputasi dan ukuran model secara drastis, sekaligus menjaga klasifikasi tetap invarian terhadap variasi warna kulit, pakaian, dan latar belakang.

Alur metodologi yang dijalankan meliputi:
1. Ekstraksi fitur *landmark* (`MediaPipe Hands`) dan pencatatan log kegagalan deteksi.
2. Augmentasi *mirror-flip* pada level *landmark* (`7.549 → 15.098` sampel).
3. Normalisasi `MinMaxScaler` `[0, 1]` dan *one-hot encoding* label.
4. Pembagian dataset *stratified* `70 / 15 / 15`.
5. Pelatihan jaringan **MLP** terregularisasi dengan *learning rate scheduling* dan *early stopping*.
6. Evaluasi multi-aspek: *accuracy*, *precision*, *recall*, *F1-score*, *confusion matrix*, analisis *error rate* per kelas, perilaku *confidence threshold*, dan uji sensitivitas *noise* Gaussian.

---

## 7. Arsitektur *Multilayer Perceptron* (MLP)

Model `InkuSense_MLP` merupakan jaringan *feedforward* yang memetakan `126` fitur *landmark* ternormalisasi ke probabilitas `26` kelas gestur:

| Layer | Tipe | Output Shape | Aktivasi / Regularisasi | Jumlah Parameter |
|---|---|---|---|---|
| `input_layer` | `Input` | `(None, 126)` | — | `0` |
| `hidden_layer_1` | `Dense` | `(None, 128)` | `ReLU` | `16.256` |
| `batchnorm_1` | `BatchNormalization` | `(None, 128)` | Stabilisasi aktivasi | `512` |
| `dropout_1` | `Dropout` | `(None, 128)` | `rate = 0,3` | `0` |
| `hidden_layer_2` | `Dense` | `(None, 64)` | `ReLU` | `8.256` |
| `batchnorm_2` | `BatchNormalization` | `(None, 64)` | Stabilisasi aktivasi | `256` |
| `dropout_2` | `Dropout` | `(None, 64)` | `rate = 0,3` | `0` |
| `output_layer` | `Dense` | `(None, 26)` | `Softmax` | `1.690` |

- **Total Parameter:** `26.970` (`26.586` *trainable*, `384` *non-trainable*).
- **Kompleksitas Komputasi:** `51.968` FLOPs per satu kali *forward pass*.

![Arsitektur MLP BISINDO](outputs/mlp_architecture_Bisindo.png)

---

## 8. Pelatihan Model (*Model Training*)

Model MLP dikompilasi dan dilatih menggunakan TensorFlow/Keras (`2.20.0`) dengan konfigurasi berikut:

- **Loss Function:** `categorical_crossentropy`
- **Optimizer:** `Adam` (`learning_rate` awal `0,001`)
- **Batch Size & Epoch:** `32`, dijalankan hingga `50` epoch
- **Callbacks:**
  - `EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)` — memulihkan bobot terbaik dari **epoch 44** (`val_loss = 0,2238`, `val_accuracy = 93,25%`).
  - `ReduceLROnPlateau(monitor='val_loss', factor=0,5, patience=5, min_lr=1e-6)` — menurunkan *learning rate* secara bertahap dari `0,001` → `0,0005` (epoch 11) → `0,00025` (epoch 23) → `0,000125` (epoch 49).
  - `ModelCheckpoint(monitor='val_accuracy')` — mencatat puncak `val_accuracy` sebesar **`93,64%`** pada **epoch 33**.
- **Pemeriksaan Fit (Epoch 50):** `train_accuracy = 0,8800`, `val_accuracy = 0,9285` (`gap = -0,0485`), `train_loss = 0,3832`, `val_loss = 0,2392` (`gap = -0,1440`) → **Good Fit** tanpa tanda *overfitting* (akurasi validasi lebih tinggi daripada *training* karena `Dropout(0,3)` hanya aktif selama fase pelatihan).

![Riwayat Pelatihan Model](outputs/training_history_Bisindo.png)

---

## 9. Evaluasi Model (*Model Evaluation*)

Model dengan bobot terbaik diuji pada `2.265` sampel *testing set* menggunakan lima dimensi evaluasi:

1. **Metrik Klasifikasi:** *Accuracy*, *Precision (weighted & macro)*, *Recall*, *F1-Score*, serta laporan *error rate* per kelas (`outputs/error_rate_per_class_Bisindo.csv`).
2. **Confusion Matrix:** Visualisasi jumlah absolut dan proporsi ternormalisasi per baris untuk seluruh `26` kelas (`outputs/confusion_matrix_Bisindo.png`).
3. **Perilaku *Confidence Threshold*:** Analisis *trade-off* antara *coverage* dan akurasi pada sampel yang diterima di rentang *threshold* `0,50` hingga `0,95` (`outputs/confidence_threshold_Bisindo.csv`).
4. **Sensitivitas *Noise* Gaussian:** Evaluasi ketahanan model terhadap perturbasi *noise* Gaussian sintetis (`σ ∈ {0,00; 0,01; 0,02; 0,03; 0,05; 0,10}`) pada fitur ternormalisasi `[0, 1]` (`outputs/noise_sensitivity_Bisindo.png`).
5. **Ringkasan 12 Aspek Pengujian:** Rekapitulasi kuantitatif dan kesiapan operasional (`outputs/ringkasan_12_aspek_Bisindo.csv`).

---

## 10. Hasil Eksperimen (*Experimental Results*)

### Ringkasan Performa pada *Test Set* (`N = 2.265`)

| Metrik Evaluasi | Hasil |
|---|---|
| **Accuracy** | **94,26%** (`0,9426`) |
| **Precision (Weighted)** | **94,52%** (`0,9452`) |
| **Recall (Weighted)** | **94,26%** (`0,9426`) |
| **F1-Score (Weighted)** | **94,25%** (`0,9425`) |
| **Rata-rata *Error Rate* per Kelas** | **5,64%** |

### Sorotan Performa per Kelas

- **Recall Sempurna (`100,0%` / *error rate* `0,00%`):** Huruf `C` (`81/81`), `J` (`97/97`), dan `O` (`90/90`).
- **Kelas dengan *Error Rate* Tertinggi:**
  - **`M` (*error rate* `25,23%`, *recall* `74,77%`):** Sebanyak `23` dari `107` sampel uji `M` terprediksi sebagai **`N`**, konsisten dengan pasangan pose rata-rata paling mirip **`M–N` (`r = 0,9970`)** serta tingginya kasus deteksi 1 tangan pada gestur 2 tangan. Sejalan dengan itu, **`N`** mencatat *precision* terendah (`0,81`).
  - **`D` (*error rate* `11,11%`, *recall* `88,89%`):** `80/90` tepat (`4` diprediksi `C`, `4` sebagai `P`, `2` sebagai `S`).
  - **`Y` (*error rate* `10,34%`, *recall* `89,66%`):** `52/58` tepat, beririsan dengan kelas berjumlah sampel paling sedikit (`195`) dan *detection yield* terendah (`59,5%`).
  - **`R` (*error rate* `9,38%`, *recall* `90,62%`)** dan **`X` (*error rate* `9,20%`, *recall* `90,80%`)**.

![Confusion Matrix BISINDO](outputs/confusion_matrix_Bisindo.png)

![Error Rate per Kelas](outputs/error_rate_per_class_Bisindo.png)

### Kalibrasi *Confidence* & Ketahanan terhadap *Noise*

| Confidence Threshold | Coverage (%) | Rejection Rate (%) | Akurasi Sampel Diterima (%) |
|---|---|---|---|
| `0,50` | `97,35%` | `2,65%` | `95,46%` |
| `0,70` | `90,60%` | `9,40%` | `97,81%` |
| **`0,75`** | **`88,30%`** | **`11,70%`** | **`98,65%`** |
| `0,85` | `83,22%` | `16,78%` | `99,42%` |
| `0,95` | `71,39%` | `28,61%` | `99,81%` |

- **Perturbasi *Noise* Gaussian:** Akurasi tetap terjaga pada *jitter* ringan (`93,51%` pada `σ = 0,01`, turun `0,75%`; `92,80%` pada `σ = 0,02`, turun `1,46%`), mulai menurun signifikan pada `σ = 0,03` (`88,39%`, turun `5,87%`) dan `σ = 0,05` (`79,47%`, turun `14,79%`), serta turun **`44,11%`** pada `σ = 0,10` (`50,15%`).
- **Catatan *Benchmark* Efisiensi Model (Arsip):** Pada eksperimen asli di Google Colab, pengujian komparatif format TFLite mencatat ukuran `104,7 KB` (Float32, akurasi `94,26%`, latensi rata-rata `0,009 ms` di CPU Colab) dan `31,2 KB` (*dynamic quantized*, akurasi `93,86%`, selisih `0,397%`, latensi `0,005 ms` / `0,01 ms` di CPU Colab). Seluruh berkas biner model tersebut dikecualikan dari repositori ini.

![Sensitivitas Noise Landmark](outputs/noise_sensitivity_Bisindo.png)

### Catatan Keterbatasan Metodologi

Pada skrip pelatihan asli (`notebooks/02_training_mlp.ipynb`), augmentasi *mirror-flip* (`7.549 → 15.098`) serta keberadaan `1.139` baris duplikat persis di dalam kelas terjadi **sebelum** pembagian *stratified split* `70/15/15`. Karena varian hasil cermin atau baris identik dari citra asal yang sama berpeluang terpecah ke data latih dan data uji, angka akurasi `94,26%` perlu dibaca sebagai batas atas yang optimistis. Untuk iterasi riset berikutnya, disarankan menerapkan **deduplikasi dan *group-aware split* sebelum proses augmentasi**.

---

## 11. Struktur Repositori (*Repository Structure*)

```text
bisindo-gesture-analytics/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── landmark_dataset_Bisindo.csv        # 7.549 baris × 127 kolom (126 landmark L/R + label)
│   └── failed_images_Bisindo.csv           # 1.620 baris log kegagalan deteksi MediaPipe (no_hand)
├── notebooks/
│   ├── 01_eda.ipynb                        # Notebook EDA yang dapat dijalankan penuh pada data/ & outputs/
│   └── 02_training_mlp.ipynb               # Notebook pelatihan, evaluasi & diagnostik MLP yang telah dirapikan
└── outputs/
    ├── confidence_threshold_Bisindo.csv    # Tabel coverage vs. akurasi pada threshold 0,50–0,95
    ├── confusion_matrix_Bisindo.png        # Heatmap confusion matrix absolut & ternormalisasi
    ├── error_rate_per_class_Bisindo.csv    # Tabel jumlah sampel, recall & error rate per kelas
    ├── error_rate_per_class_Bisindo.png    # Grafik batang error rate per huruf (A–Z)
    ├── mlp_architecture_Bisindo.png        # Diagram arsitektur MLP (126 → 128 → 64 → 26)
    ├── noise_sensitivity_Bisindo.png       # Kurva penurunan akurasi terhadap noise Gaussian
    ├── ringkasan_12_aspek_Bisindo.csv      # Ringkasan evaluasi 12 aspek pengujian model
    └── training_history_Bisindo.png        # Kurva accuracy & loss (training vs. validation)
```

### Berkas yang Dikecualikan (`.gitignore`)

Agar repositori tetap ringkas dan berfokus pada dokumentasi analitik serta eksperimen *Machine Learning*, berkas bobot model terlatih, objek *preprocessing* terserialisasi, citra mentah, dan dataset turunan hasil augmentasi (`*.h5`, `*.keras`, `*.tflite`, `*.pkl`, `labels_*.txt`, `scaler_params_*.json`, `*_augmented.csv`, `hand_landmarker.task`, `data/raw_images/`) sengaja dikecualikan.

---

## 12. Alat dan Teknologi (*Tools and Technologies*)

| Kategori | Pustaka & Versi |
|---|---|
| **Bahasa Pemrograman** | Python `3.x` |
| **Ekstraksi *Landmark* Tangan** | MediaPipe Hands (`0.10.35`), OpenCV (`4.13.0`) |
| ***Deep Learning* & Pemodelan** | TensorFlow / Keras (`2.20.0`) — *Multilayer Perceptron* (MLP) |
| **Pemrosesan Data & Metrik** | NumPy (`2.0.1`), Pandas (`2.2.2`), scikit-learn (`1.6.0`) |
| **Visualisasi & Notebook** | Matplotlib (`3.10.0`), Seaborn (`0.13.2`), Jupyter (`1.0.0`) |

### Menjalankan Notebook EDA Secara Lokal

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```

Seluruh *path* di dalam `notebooks/01_eda.ipynb` diselesaikan secara relatif terhadap akar repositori, sehingga notebook dapat dijalankan langsung tanpa konfigurasi path manual.
