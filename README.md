## Sumber Data & Reproduksibilitas
- **Dataset:** Hotel Booking Demand (Kaggle) — `[tempel URL dataset Kaggle yang dipakai]`
- **Catatan file data:** `data/hotel_bookings.csv` dikecualikan dari Git via `.gitignore` (`data/*.csv`), sehingga penguji perlu mengunduh dataset dari tautan di atas ke folder `data/`.
- **Seed & Konfigurasi:** `random_state = [cek di src/train_evaluate.py]`, validasi silang 5-fold pada data latih, pipeline tersimpan di `model/hotel_cancellation_best_pipeline.joblib`.

## Kelanjutan UTS & Perbaikan Preprocessing
- **Keterkaitan dengan UTS:** Melanjutkan masalah klasifikasi pembatalan reservasi (`is_canceled`) dari UTS; perbandingan **HistGradientBoostingClassifier** (F1 `0.5143`, Accuracy `0.7869`) dan **RandomForestClassifier** (F1 `0.4940`, Accuracy `0.7841`) digunakan untuk menguji apakah *gradient boosting* mengungguli *bagging* pada fitur campuran numerik-kategorikal.
- **Perbaikan preprocessing & alasan:**
  - Menggabungkan imputasi, *scaling*, dan *one-hot encoding* di dalam `ColumnTransformer` + `Pipeline` agar transformasi di-*fit* hanya pada data latih dan mencegah kebocoran data.
  - Menstandarkan evaluasi dengan metrik kelas batal (`Precision`, `Recall`, `F1-Score`) dan *confusion matrix* di samping `Accuracy` karena ketidakseimbangan kelas.

## Contoh Prediksi & Analisis Kesalahan
1. **Data #2 (Kasus *False Negative* / batas *threshold*):** Probabilitas batal `41.20%` → di bawah *threshold* bawaan `0.50`, sehingga terprediksi tidak batal (`0`) meski aktualnya batal (`1`).
2. **Contoh #2 (`[TP / TN]`):** Aktual `[0/1]`, probabilitas `[isi%]`, prediksi `[0/1]` — `[alasan singkat sesuai hasil uji]`.
3. **Contoh #3 (`[FP / FN]`):** Aktual `[0/1]`, probabilitas `[isi%]`, prediksi `[0/1]` — `[alasan singkat sesuai hasil uji]`.

- **Keterbatasan & tindak lanjut:** Pada **HistGradientBoosting**, *recall* kelas batal `0.4098` (`2.834` FN vs `1.968` TP pada `17.446` data uji). Tahap berikutnya dapat menguji *threshold tuning* (misalnya `0.35–0.45`), `class_weight`, atau evaluasi *feature importance*.