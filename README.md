# Prediksi Pembatalan Pemesanan Hotel (UAS Pembelajaran Mesin)

Proyek klasifikasi pembatalan reservasi (`is_canceled`) menggunakan dataset **Hotel Booking Demand** (Kaggle) dengan `scikit-learn` (`Pipeline` dan `ColumnTransformer`), membandingkan **HistGradientBoostingClassifier** dan **RandomForestClassifier**.

## Struktur Proyek
- `data/hotel_bookings.csv` — dataset mentah (diabaikan oleh `.gitignore`, tidak di-push ke GitHub)
- `src/train_evaluate.py` — preprocessing, 5-fold cross-validation, training, evaluasi, dan penyimpanan artefak
- `model/hotel_cancellation_best_pipeline.joblib` — pipeline model terbaik (`HistGradientBoosting`)
- `output/model_comparison.csv` — rekap perbandingan metrik model
- `output/cm_histgradientboosting.png` — confusion matrix `HistGradientBoosting`
- `output/cm_random_forest.png` — confusion matrix `Random Forest`
- `requirements.txt` — daftar dependensi Python

## Sumber Data & Reproduksibilitas
- **Dataset:** Hotel Booking Demand (Kaggle) — https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **Catatan data:** `data/hotel_bookings.csv` dikecualikan dari Git lewat `.gitignore` (`data/*.csv`).
- **Seed & konfigurasi:** `random_state = [cek di src/train_evaluate.py]`, 5-fold cross-validation pada data latih, pipeline tersimpan di `model/hotel_cancellation_best_pipeline.joblib`.

## Kelanjutan UTS & Perbaikan Preprocessing
- **Keterkaitan dengan UTS:** Melanjutkan klasifikasi `is_canceled` dari UTS dengan membandingkan **HistGradientBoostingClassifier** dan **RandomForestClassifier**.
- **Perbaikan preprocessing:**
  - Menggabungkan imputasi, scaling, dan one-hot encoding di dalam `ColumnTransformer` + `Pipeline` agar fit hanya terjadi pada data latih.
  - Menstandarkan evaluasi dengan `Precision`, `Recall`, `F1-Score`, dan `Confusion Matrix` di samping `Accuracy`.

## Cara Menjalankan (Windows / PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train_evaluate.py
```

## Ringkasan Evaluasi
| Model | CV F1 (Train) | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HistGradientBoosting | 0.5132 | 0.7869 | 0.6903 | 0.4098 | 0.5143 |
| Random Forest | 0.4936 | 0.7841 | 0.6962 | 0.3828 | 0.4940 |

Model terbaik berdasarkan F1-Score: **HistGradientBoosting** (`0.5143`).

## Contoh Prediksi & Analisis Kesalahan
1. **Data #2 (False Negative / batas threshold):** Probabilitas batal `41.20%` di bawah threshold bawaan `0.50`, sehingga terprediksi `0` padahal aktualnya `1`.
2. **Contoh #2 (TP / TN):** Aktual `[0/1]`, probabilitas `[isi%]`, prediksi `[0/1]` — `[alasan singkat]`.
3. **Contoh #3 (FP / FN):** Aktual `[0/1]`, probabilitas `[isi%]`, prediksi `[0/1]` — `[alasan singkat]`.

- **Keterbatasan & tindak lanjut:** Recall kelas batal masih `0.4098` (`2.834` FN vs `1.968` TP pada `17.446` data uji). Perlu pengujian threshold tuning (`0.35–0.45`), `class_weight`, atau feature importance.

## Sumber & Pernyataan Penggunaan AI
- **Sumber Dataset:** Hotel Booking Demand (Kaggle) — https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **Referensi Teknis:** Dokumentasi resmi `scikit-learn` (`Pipeline`, `ColumnTransformer`, `HistGradientBoostingClassifier`, `RandomForestClassifier`), `pandas`, dan `joblib`.
- **Penggunaan AI:** Menggunakan bantuan AI (Gemini) untuk menyusun kerangka dokumentasi, merapikan format laporan/README, serta berdiskusi mengenai perbaikan preprocessing, analisis confusion matrix, dan ide tindak lanjut. Seluruh eksekusi kode, pengujian, dan pemahaman hasil dilakukan secara mandiri.