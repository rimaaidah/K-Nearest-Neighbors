from __future__ import annotations

import os
import numpy as np
import pandas as pd
import streamlit as st

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Plotly (opsional, kalau ada bakal lebih cakep)
try:
    import plotly.express as px
    import plotly.figure_factory as ff
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

# =========================
# CONFIG UI
# =========================
st.set_page_config(
    page_title="KNN Diabetes",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
<style>
/* Layout */
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }
h1, h2, h3 { letter-spacing: -0.2px; }
.small { color: #6b7280; font-size: 0.92rem; }
.card {
  background: #ffffff; border: 1px solid #e5e7eb; border-radius: 14px; padding: 16px;
}
.badge {
  display: inline-block; padding: 6px 10px; border-radius: 999px;
  background: #f3f4f6; border: 1px solid #e5e7eb; margin-right: 8px;
  font-size: 0.85rem;
}
hr { border-color: #e5e7eb; }
</style>
""",
    unsafe_allow_html=True,
)

# =========================
# HELPERS
# =========================
DEFAULT_DATASET = "diabetes_dataset.csv"
DEFAULT_TARGET = "Diagnosis"
RANDOM_STATE_DEFAULT = 42

def make_ohe():
    # Kompatibel sklearn baru/lama
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)  # sklearn baru
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)         # sklearn lama

@st.cache_data(show_spinner=False)
def read_csv_any(file_or_path) -> pd.DataFrame:
    return pd.read_csv(file_or_path)

def split_columns(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return num_cols, cat_cols

def build_preprocessor(num_cols, cat_cols):
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_ohe()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor

@st.cache_resource(show_spinner=False)
def train_knn_ta10(
    df: pd.DataFrame,
    target_col: str,
    test_size: float,
    random_state: int
):
    # 1) Basic cleaning
    df = df.copy()
    if "Patient_ID" in df.columns:
        df = df.drop(columns=["Patient_ID"])

    if target_col not in df.columns:
        raise KeyError(f"Kolom target '{target_col}' tidak ditemukan. Kolom tersedia: {list(df.columns)}")

    # Drop rows with missing target (tetap)
    df = df.dropna(subset=[target_col]).copy()

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(str)

    # Kolom numeric/cat
    num_cols, cat_cols = split_columns(X)

    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y.values.ravel())

    # 2) Split dulu (ketentuan TA)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc,
        test_size=test_size,
        random_state=random_state,
        stratify=y_enc
    )

    # 3) Preprocess (scaling setelah split) + onehot
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    # 4) Cari K optimal (1..40) + error rate
    k_values = list(range(1, 41))
    error_rates = []
    accs = []
    best_k = 1
    best_err = float("inf")

    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_p, y_train)
        pred = knn.predict(X_test_p)
        acc = accuracy_score(y_test, pred)
        err = 1 - acc
        accs.append(acc)
        error_rates.append(err)
        if err < best_err:
            best_err = err
            best_k = k

    # 5) Train model final (fit ulang pakai full data agar prediksi lebih stabil)
    X_full_p = preprocessor.fit_transform(X)
    final_knn = KNeighborsClassifier(n_neighbors=best_k)
    final_knn.fit(X_full_p, y_enc)

    # Evaluasi fair (tetap pakai split model) untuk confusion matrix & report
    knn_eval = KNeighborsClassifier(n_neighbors=best_k)
    knn_eval.fit(X_train_p, y_train)
    y_pred_test = knn_eval.predict(X_test_p)

    acc_test = accuracy_score(y_test, y_pred_test)
    cm = confusion_matrix(y_test, y_pred_test)
    report_dict = classification_report(
        y_test, y_pred_test, target_names=le.classes_, output_dict=True
    )

    return {
        "df": df,
        "X": X,
        "y": y,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "le": le,
        "preprocessor": preprocessor,   # sudah fit di full data (terakhir)
        "model": final_knn,
        "k_values": k_values,
        "error_rates": error_rates,
        "accs": accs,
        "best_k": best_k,
        "acc_test": acc_test,
        "cm": cm,
        "report": report_dict,
        "split_shapes": {"train": X_train.shape, "test": X_test.shape},
    }

def pct(x: float) -> str:
    return f"{x*100:.2f}%"

# =========================
# SIDEBAR
# =========================
st.sidebar.markdown("## ⚙️ Pengaturan")
uploaded = st.sidebar.file_uploader("Upload CSV (opsional)", type=["csv"])
use_local = st.sidebar.toggle("Gunakan file lokal diabetes_dataset.csv", value=(uploaded is None))

target_col = st.sidebar.text_input("Nama kolom target", value=DEFAULT_TARGET)
test_size = st.sidebar.slider("Test size (split)", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", value=RANDOM_STATE_DEFAULT, step=1)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigasi",
    ["🏠 Ringkasan", "📊 EDA (Grafik Data)", "📈 Training (Elbow K)", "✅ Evaluasi", "🧪 Prediksi"],
    index=0
)

# =========================
# LOAD DATA
# =========================
df = None
source_label = ""

if uploaded is not None:
    df = read_csv_any(uploaded)
    source_label = "Upload CSV"
else:
    if use_local and os.path.exists(DEFAULT_DATASET):
        df = read_csv_any(DEFAULT_DATASET)
        source_label = f"File lokal: {DEFAULT_DATASET}"
    else:
        source_label = "Belum ada dataset"

st.markdown("# 🧠 KNN Klasifikasi Diabetes")
st.markdown(f"<div class='small'>Sumber data: <b>{source_label}</b></div>", unsafe_allow_html=True)

if df is None:
    st.warning("Dataset belum tersedia. Upload CSV di sidebar atau taruh `diabetes_dataset.csv` di folder yang sama dengan app.py.")
    st.stop()

# =========================
# TRAIN ARTIFACTS
# =========================
try:
    artifacts = train_knn_ta10(df, target_col, float(test_size), int(random_state))
except Exception as e:
    st.error(f"Training gagal: {e}")
    st.stop()

# =========================
# TOP METRICS
# =========================
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Best K (1–40)", artifacts["best_k"])
with m2:
    st.metric("Test Accuracy", pct(artifacts["acc_test"]))
with m3:
    st.metric("Train Shape", str(artifacts["split_shapes"]["train"]))
with m4:
    st.metric("Test Shape", str(artifacts["split_shapes"]["test"]))

st.markdown("---")

# =========================
# PAGES
# =========================
df_used = artifacts["df"]
X_used = artifacts["X"]
le = artifacts["le"]

if page == "🏠 Ringkasan":
    left, right = st.columns([1.2, 0.8])

    with left:
        st.markdown("<div class='card'>"
                    "<div style='font-weight:700; font-size:1.05rem;'>Yang dikerjakan (sesuai TA-10)</div>"
                    "<div class='small'>1) Load data → 2) Split 80:20 → 3) Scaling setelah split + OneHot untuk kategori → "
                    "4) Cari K optimal (1–40) pakai Error Rate + Plot → 5) Evaluasi (Confusion Matrix + Report) → 6) Prediksi data baru</div>"
                    "</div>", unsafe_allow_html=True)

        st.markdown("### Preview Data")
        st.dataframe(df_used.head(12), use_container_width=True)

    with right:
        st.markdown("<div class='card'>"
                    "<div style='font-weight:700; font-size:1.05rem;'>Info Dataset</div>"
                    f"<div class='small'>Jumlah baris: <b>{df_used.shape[0]}</b><br>"
                    f"Jumlah kolom: <b>{df_used.shape[1]}</b><br>"
                    f"Target: <b>{target_col}</b></div>"
                    "</div>", unsafe_allow_html=True)

        st.markdown("### Distribusi Target")
        vc = df_used[target_col].astype(str).value_counts()
        st.dataframe(vc.rename("Count").to_frame(), use_container_width=True)

        st.markdown("### Missing Values (Top 10)")
        st.dataframe(df_used.isna().sum().sort_values(ascending=False).head(10), use_container_width=True)

elif page == "📊 EDA (Grafik Data)":
    st.markdown("## 📊 Exploratory Data Analysis (Grafik dari ipynb)")
    st.markdown("<div class='small'>Pilih fitur untuk melihat distribusi, korelasi numerik, dan countplot untuk fitur kategorikal.</div>",
                unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown("### 1) Distribusi Fitur Numerik")
        num_cols = artifacts["num_cols"]
        if len(num_cols) == 0:
            st.info("Tidak ada kolom numerik terdeteksi.")
        else:
            col = st.selectbox("Pilih kolom numerik", num_cols)
            series = pd.to_numeric(X_used[col], errors="coerce").dropna()

            if PLOTLY_OK:
                fig = px.histogram(series, nbins=40, title=f"Distribusi: {col}")
                fig.update_layout(height=360, margin=dict(l=10,r=10,t=40,b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(6, 3.6))
                sns.histplot(series, bins=40, ax=ax)
                ax.set_title(f"Distribusi: {col}")
                st.pyplot(fig)

    with c2:
        st.markdown("### 2) Countplot Fitur Kategorikal")
        cat_cols = artifacts["cat_cols"]
        if len(cat_cols) == 0:
            st.info("Tidak ada kolom kategorikal terdeteksi.")
        else:
            col = st.selectbox("Pilih kolom kategorikal", cat_cols)
            series = X_used[col].astype(str).fillna("(missing)")

            if PLOTLY_OK:
                vc = series.value_counts().reset_index()
                vc.columns = [col, "Count"]
                fig = px.bar(vc, x=col, y="Count", title=f"Countplot: {col}")
                fig.update_layout(height=360, margin=dict(l=10,r=10,t=40,b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(6, 3.6))
                sns.countplot(x=series, ax=ax)
                ax.set_title(f"Countplot: {col}")
                ax.tick_params(axis='x', rotation=30)
                st.pyplot(fig)

    st.markdown("### 3) Correlation Heatmap (Numerik)")
    corr_df = X_used.corr(numeric_only=True)
    if corr_df.shape[0] < 2:
        st.info("Korelasi butuh minimal 2 kolom numerik.")
    else:
        if PLOTLY_OK:
            fig = px.imshow(corr_df, text_auto=True, title="Correlation Heatmap")
            fig.update_layout(height=520, margin=dict(l=10,r=10,t=50,b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(corr_df, annot=True, cmap="YlGnBu", ax=ax)
            ax.set_title("Correlation Heatmap")
            st.pyplot(fig)

elif page == "📈 Training (Elbow K)":
    st.markdown("## 📈 Training — Elbow Method (Error Rate vs K)")
    st.markdown("<div class='small'>Grafik ini sama seperti di ipynb: loop K=1..40 lalu hitung Error Rate (1-Accuracy).</div>",
                unsafe_allow_html=True)

    chart_df = pd.DataFrame({
        "K": artifacts["k_values"],
        "Error Rate": artifacts["error_rates"],
        "Accuracy": artifacts["accs"],
    })

    left, right = st.columns([1.2, 0.8])
    with left:
        if PLOTLY_OK:
            fig = px.line(chart_df, x="K", y="Error Rate", markers=True, title="Elbow Method: Error Rate vs K")
            fig.add_scatter(x=[artifacts["best_k"]], y=[min(artifacts["error_rates"])],
                            mode="markers", name="Best K")
            fig.update_layout(height=420, margin=dict(l=10,r=10,t=50,b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(chart_df["K"], chart_df["Error Rate"], marker="o")
            ax.set_title("Elbow Method: Error Rate vs K")
            ax.set_xlabel("K")
            ax.set_ylabel("Error Rate (1 - Accuracy)")
            st.pyplot(fig)

    with right:
        st.markdown("<div class='card'>"
                    "<div style='font-weight:700; font-size:1.05rem;'>Hasil Pemilihan K</div>"
                    f"<div class='small'>Best K dipilih pada error rate minimum.</div>"
                    f"<div style='margin-top:10px;'>"
                    f"<span class='badge'>Best K: <b>{artifacts['best_k']}</b></span>"
                    f"<span class='badge'>Min Error: <b>{min(artifacts['error_rates']):.4f}</b></span>"
                    f"<span class='badge'>Test Acc: <b>{artifacts['acc_test']:.4f}</b></span>"
                    f"</div></div>", unsafe_allow_html=True)

elif page == "✅ Evaluasi":
    st.markdown("## ✅ Evaluasi Model (Confusion Matrix + Classification Report)")
    st.markdown("<div class='small'>Evaluasi dihitung dari data test split (lebih fair).</div>", unsafe_allow_html=True)

    classes = le.classes_
    cm = artifacts["cm"]
    cm_df = pd.DataFrame(cm, index=[f"Actual_{c}" for c in classes], columns=[f"Pred_{c}" for c in classes])

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Confusion Matrix")
        if PLOTLY_OK:
            z = cm_df.values
            x = cm_df.columns.tolist()
            y = cm_df.index.tolist()
            fig = ff.create_annotated_heatmap(z, x=x, y=y, colorscale="Blues")
            fig.update_layout(height=420, margin=dict(l=10,r=10,t=30,b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)

        st.dataframe(cm_df, use_container_width=True)

    with right:
        st.markdown("### Classification Report (Ringkas)")
        rep = artifacts["report"]

        rows = []
        for c in classes:
            rows.append({
                "Class": c,
                "Precision": rep[c]["precision"],
                "Recall": rep[c]["recall"],
                "F1-Score": rep[c]["f1-score"],
                "Support": rep[c]["support"],
            })
        summary = pd.DataFrame(rows)
        st.dataframe(
            summary.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}),
            use_container_width=True
        )

        st.markdown("### Catatan Interpretasi (singkat)")
        st.write(
            "- **Precision**: seberapa tepat prediksi kelas tertentu.\n"
            "- **Recall**: seberapa banyak data kelas tertentu berhasil terdeteksi.\n"
            "- **F1-Score**: rata-rata harmonik precision & recall (bagus untuk data tidak seimbang)."
        )

elif page == "🧪 Prediksi":
    st.markdown("## 🧪 Prediksi Diagnosis (Input Pasien)")
    st.markdown("<div class='small'>Isi fitur sesuai dataset. Nilai kosong akan di-impute otomatis (median/mode).</div>",
                unsafe_allow_html=True)

    num_cols = artifacts["num_cols"]
    cat_cols = artifacts["cat_cols"]

    # Buat opsi kategori dari data
    cat_options = {}
    for c in cat_cols:
        cat_options[c] = sorted(X_used[c].dropna().astype(str).unique().tolist())

    form_left, form_right = st.columns([1, 1])

    inputs = {}
    with form_left:
        st.markdown("### Fitur Numerik")
        for c in num_cols:
            series = pd.to_numeric(X_used[c], errors="coerce")
            default_val = float(series.median()) if series.notna().any() else 0.0
            inputs[c] = st.number_input(
                c,
                value=default_val,
                step=1.0,
                format="%.4f",
                key=f"num_{c}"
            )

    with form_right:
        st.markdown("### Fitur Kategorikal")
        for c in cat_cols:
            opts = ["(kosong)"] + cat_options.get(c, [])
            pick = st.selectbox(c, opts, index=0, key=f"cat_{c}")
            inputs[c] = np.nan if pick == "(kosong)" else pick

    st.markdown("---")
    if st.button("🔮 Prediksi"):
        input_df = pd.DataFrame([inputs])

        # Transform + predict
        X_in = artifacts["preprocessor"].transform(input_df)
        pred_enc = artifacts["model"].predict(X_in)[0]
        pred_label = le.inverse_transform([pred_enc])[0]

        st.success(f"Hasil Prediksi Diagnosis: **{pred_label}**")

        # Probabilitas (kalau tersedia)
        if hasattr(artifacts["model"], "predict_proba"):
            proba = artifacts["model"].predict_proba(X_in)[0]
            proba_dict = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)}
            st.markdown("**Probabilitas (perkiraan):**")
            st.json({k: round(v, 4) for k, v in proba_dict.items()})

        st.markdown("### Input yang dipakai")
        st.dataframe(input_df, use_container_width=True)
