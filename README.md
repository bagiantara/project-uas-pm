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

## Cara Menjalankan (Windows / PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train_evaluate.py