import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

RANDOM_STATE = 42
os.makedirs("model", exist_ok=True)
os.makedirs("output", exist_ok=True)

df = pd.read_csv("data/hotel_bookings.csv")

num_features = [
    "lead_time", "adults", "children", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled",
    "booking_changes", "adr", "total_of_special_requests",
    "required_car_parking_spaces"
]
cat_features = ["deposit_type", "customer_type"]
target = "is_canceled"

df = df.drop_duplicates()
df = df[(df["adults"] + df["children"].fillna(0)) > 0]

X = df[num_features + cat_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features)
])

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=10,
        random_state=RANDOM_STATE
    )
}

results = []
best_name = None
best_f1 = -1.0
best_pipe = None

for name, clf in models.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])

    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({
        "Model": name,
        "CV F1 (Train)": round(cv_f1, 4),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["Tidak Batal (0)", "Batal (1)"]))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Pred: 0", "Pred: 1"],
        yticklabels=["Aktual: 0", "Aktual: 1"]
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Aktual")
    plt.xlabel("Prediksi")
    plt.tight_layout()
    plt.savefig(f"output/cm_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close()

    if f1 > best_f1:
        best_f1 = f1
        best_name = name
        best_pipe = pipe

results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
results_df.to_csv("output/model_comparison.csv", index=False)

print("\n=== Ringkasan Perbandingan Model ===")
print(results_df.to_string(index=False))
print(f"\nModel terbaik berdasarkan F1-Score: {best_name} ({best_f1:.4f})")

joblib.dump(best_pipe, "model/hotel_cancellation_best_pipeline.joblib")

sample_X = X_test.iloc[:3].copy()
sample_y = y_test.iloc[:3].values
sample_pred = best_pipe.predict(sample_X)
sample_proba = best_pipe.predict_proba(sample_X)[:, 1]

print(f"\n=== 3 Contoh Prediksi ({best_name}) ===")
for i in range(3):
    print(
        f"Data #{i+1} | Lead Time: {sample_X.iloc[i]['lead_time']} | "
        f"Deposit: {sample_X.iloc[i]['deposit_type']} | "
        f"Aktual: {sample_y[i]} | Prediksi: {sample_pred[i]} | "
        f"Probabilitas Batal: {sample_proba[i]:.2%}"
    )