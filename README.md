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
- **Dataset:** Hotel Booking Demand (Kaggle) — `[tempel URL dataset Kaggle yang dipakai]`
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