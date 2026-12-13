import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Jaya Jaya Institut — Student Dropout Early Warning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

COURSE_MAP = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing Mgmt",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}
COURSE_NAME_TO_CODE = {v: k for k, v in COURSE_MAP.items()}

MARITAL_MAP = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}
MARITAL_NAME_TO_CODE = {v: k for k, v in MARITAL_MAP.items()}

RAW_SELECTED_FEATURES = [
    "Course",
    "Marital_status",
    "Daytime_evening_attendance",
    "Gender",
    "Age_at_enrollment",
    "Admission_grade",
    "Previous_qualification_grade",
    "Displaced",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Scholarship_holder",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
]

PRESETS = {
    "Custom Input": None,
    "Risiko Tinggi (SPP Menunggak & Akademik Rendah)": {
        "Course": 9119,
        "Marital_status": 1,
        "Daytime_evening_attendance": 0,
        "Gender": 1,
        "Age_at_enrollment": 29,
        "Admission_grade": 115.0,
        "Previous_qualification_grade": 120.0,
        "Displaced": 0,
        "Debtor": 1,
        "Tuition_fees_up_to_date": 0,
        "Scholarship_holder": 0,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 4,
        "Curricular_units_1st_sem_approved": 1,
        "Curricular_units_1st_sem_grade": 10.0,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 2,
        "Curricular_units_2nd_sem_approved": 0,
        "Curricular_units_2nd_sem_grade": 0.0,
    },
    "Risiko Sedang (Tren Akademik Menurun)": {
        "Course": 9147,
        "Marital_status": 1,
        "Daytime_evening_attendance": 1,
        "Gender": 1,
        "Age_at_enrollment": 22,
        "Admission_grade": 124.0,
        "Previous_qualification_grade": 128.0,
        "Displaced": 1,
        "Debtor": 0,
        "Tuition_fees_up_to_date": 1,
        "Scholarship_holder": 0,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 7,
        "Curricular_units_1st_sem_approved": 5,
        "Curricular_units_1st_sem_grade": 12.5,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 7,
        "Curricular_units_2nd_sem_approved": 4,
        "Curricular_units_2nd_sem_grade": 11.5,
    },
    "Risiko Rendah (Akademik Kuat & Penerima Beasiswa)": {
        "Course": 9500,
        "Marital_status": 1,
        "Daytime_evening_attendance": 1,
        "Gender": 0,
        "Age_at_enrollment": 19,
        "Admission_grade": 142.0,
        "Previous_qualification_grade": 145.0,
        "Displaced": 1,
        "Debtor": 0,
        "Tuition_fees_up_to_date": 1,
        "Scholarship_holder": 1,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 6,
        "Curricular_units_1st_sem_approved": 6,
        "Curricular_units_1st_sem_grade": 14.2,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 6,
        "Curricular_units_2nd_sem_approved": 6,
        "Curricular_units_2nd_sem_grade": 14.5,
    },
}


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data[RAW_SELECTED_FEATURES].copy()
    d["Sem1_approval_rate"] = np.where(
        d["Curricular_units_1st_sem_enrolled"] > 0,
        d["Curricular_units_1st_sem_approved"] / d["Curricular_units_1st_sem_enrolled"],
        0.0,
    )
    d["Sem2_approval_rate"] = np.where(
        d["Curricular_units_2nd_sem_enrolled"] > 0,
        d["Curricular_units_2nd_sem_approved"] / d["Curricular_units_2nd_sem_enrolled"],
        0.0,
    )
    d["Total_approved_units"] = (
        d["Curricular_units_1st_sem_approved"] + d["Curricular_units_2nd_sem_approved"]
    )
    d["Avg_sem_grade"] = (
        d["Curricular_units_1st_sem_grade"] + d["Curricular_units_2nd_sem_grade"]
    ) / 2.0
    d["Grade_diff"] = (
        d["Curricular_units_2nd_sem_grade"] - d["Curricular_units_1st_sem_grade"]
    )
    d["Approved_diff"] = (
        d["Curricular_units_2nd_sem_approved"] - d["Curricular_units_1st_sem_approved"]
    )
    d["Financial_risk_score"] = (1 - d["Tuition_fees_up_to_date"]) + d["Debtor"]
    return d


@st.cache_resource
def load_model():
    model_path = os.path.join("model", "dropout_model.joblib")
    return joblib.load(model_path)


@st.cache_data
def load_metadata():
    meta_path = os.path.join("model", "model_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_local_dataset():
    if os.path.exists("data.csv"):
        return pd.read_csv("data.csv", sep=";", encoding="utf-8-sig")
    return None


def classify_risk(prob: float, low_max: float = 0.35, med_max: float = 0.65):
    if prob >= med_max:
        return "Tinggi", "#D32F2F"
    if prob >= low_max:
        return "Sedang", "#FB8C00"
    return "Rendah", "#2E7D32"


def build_recommendations(row: dict, prob: float):
    risk_factors = []
    actions = []

    s1_rate = (
        row["Curricular_units_1st_sem_approved"] / row["Curricular_units_1st_sem_enrolled"]
        if row["Curricular_units_1st_sem_enrolled"] > 0
        else 0.0
    )
    s2_rate = (
        row["Curricular_units_2nd_sem_approved"] / row["Curricular_units_2nd_sem_enrolled"]
        if row["Curricular_units_2nd_sem_enrolled"] > 0
        else 0.0
    )

    if row["Tuition_fees_up_to_date"] == 0:
        risk_factors.append("Pembayaran SPP belum lancar (secara historis tingkat dropout 86,6%).")
        actions.append("Hubungi segera melalui bagian keuangan untuk opsi cicilan fleksibel atau keringanan SPP.")
    if row["Debtor"] == 1:
        risk_factors.append("Memiliki status tunggakan/debtor (secara historis tingkat dropout 62,0%).")
        actions.append("Evaluasi kelayakan bantuan finansial darurat atau beasiswa retensi kampus.")
    if row["Scholarship_holder"] == 0 and (row["Debtor"] == 1 or row["Tuition_fees_up_to_date"] == 0):
        actions.append("Prioritaskan mahasiswa ini dalam program seleksi beasiswa internal Jaya Jaya Institut.")
    if s2_rate < 0.6 or row["Curricular_units_2nd_sem_approved"] <= 3:
        risk_factors.append(
            f"Kelulusan mata kuliah Semester 2 rendah ({row['Curricular_units_2nd_sem_approved']}/{row['Curricular_units_2nd_sem_enrolled']} unit, {s2_rate*100:.0f}%)."
        )
        actions.append("Jadwalkan sesi bimbingan akademik wajib bersama dosen wali & program remedial/tutoring sebaya.")
    if s1_rate < 0.6 or row["Curricular_units_1st_sem_approved"] <= 3:
        risk_factors.append(
            f"Kelulusan mata kuliah Semester 1 rendah ({row['Curricular_units_1st_sem_approved']}/{row['Curricular_units_1st_sem_enrolled']} unit, {s1_rate*100:.0f}%)."
        )
    if row["Curricular_units_2nd_sem_grade"] < row["Curricular_units_1st_sem_grade"] - 1.0:
        risk_factors.append(
            f"Terjadi penurunan nilai dari Semester 1 ({row['Curricular_units_1st_sem_grade']:.1f}) ke Semester 2 ({row['Curricular_units_2nd_sem_grade']:.1f})."
        )
        actions.append("Lakukan konseling akademik & psikologis untuk mengidentifikasi hambatan belajar sejak dini.")
    if row["Age_at_enrollment"] >= 26 or row["Daytime_evening_attendance"] == 0:
        risk_factors.append("Profil mahasiswa dewasa (usia >= 26) atau kelas malam yang rentan kendala manajemen waktu.")
        actions.append("Sediakan materi perkuliahan rekaman/asinkron dan jadwal bimbingan fleksibel di luar jam kerja.")

    if not risk_factors:
        risk_factors.append("Tidak terdeteksi faktor risiko kritis; capaian akademik dan status finansial tergolong stabil.")
    if not actions:
        if prob >= 0.35:
            actions.append("Lakukan pemantauan rutin pada evaluasi tengah semester berikutnya.")
        else:
            actions.append("Pertahankan performa akademik dan libatkan mahasiswa dalam program mentoring sebaya.")

    return risk_factors, actions


def render_gauge(prob_pct: float, tier_color: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 42}},
            title={"text": "Probabilitas Risiko Dropout", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": tier_color},
                "steps": [
                    {"range": [0, 35], "color": "#E8F5E9"},
                    {"range": [35, 65], "color": "#FFF3E0"},
                    {"range": [65, 100], "color": "#FFEBEE"},
                ],
                "threshold": {
                    "line": {"color": "#212121", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def main():
    model = load_model()
    meta = load_metadata()
    metrics = meta.get("metrics", {})
    stats = meta.get("dataset_stats", {})

    st.title("🎓 Jaya Jaya Institut — Student Dropout Early Warning System")
    st.markdown(
        "Prototipe sistem *machine learning* untuk mendeteksi mahasiswa yang berisiko mengalami **dropout** "
        "sedini mungkin agar tim akademik dan dosen wali dapat memberikan bimbingan khusus secara tepat sasaran."
    )

    with st.sidebar:
        st.header("⚙️ Pengaturan & Preset Uji")
        selected_preset = st.selectbox(
            "Pilih Profil Simulasi Cepat:",
            list(PRESETS.keys()),
            index=1,
            help="Gunakan preset untuk langsung melihat contoh profil risiko tinggi, sedang, atau rendah.",
        )
        st.divider()
        st.subheader("📈 Ringkasan Model")
        if metrics:
            st.caption(f"**Model:** {metrics.get('model_name', 'Classifier')}")
            c1, c2 = st.columns(2)
            c1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
            c2.metric("F1-Score", f"{metrics.get('f1_score', 0):.3f}")
            c3, c4 = st.columns(2)
            c3.metric("Accuracy", f"{metrics.get('accuracy', 0)*100:.1f}%")
            c4.metric("Recall", f"{metrics.get('recall', 0)*100:.1f}%")
        st.divider()
        st.info(
            "**Ambang Batas Risiko:**\n"
            "- 🟢 Rendah: `< 35%`\n"
            "- 🟠 Sedang: `35% – 65%`\n"
            "- 🔴 Tinggi: `>= 65%`"
        )

    tab1, tab2, tab3 = st.tabs([
        "🎯 Prediksi Individual",
        "📂 Prediksi Batch & Mahasiswa Aktif",
        "📊 Performa Model & Insights",
    ])

    # ================= TAB 1: INDIVIDUAL PREDICTION =================
    with tab1:
        preset_vals = PRESETS[selected_preset] or PRESETS["Risiko Sedang (Tren Akademik Menurun)"]

        col_form, col_result = st.columns([1.35, 1.0], gap="large")

        with col_form:
            st.subheader("1. Data Profil & Finansial Mahasiswa")
            r1c1, r1c2, r1c3 = st.columns(3)
            course_names = sorted(COURSE_MAP.values())
            default_course_name = COURSE_MAP.get(preset_vals["Course"], course_names[0])
            course_name = r1c1.selectbox(
                "Program Studi",
                course_names,
                index=course_names.index(default_course_name),
            )
            marital_names = list(MARITAL_MAP.values())
            default_marital = MARITAL_MAP.get(preset_vals["Marital_status"], "Single")
            marital_name = r1c2.selectbox(
                "Status Pernikahan",
                marital_names,
                index=marital_names.index(default_marital),
            )
            gender_lbl = r1c3.selectbox(
                "Gender",
                ["Female", "Male"],
                index=int(preset_vals["Gender"]),
            )

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            age = r2c1.number_input("Usia Masuk", min_value=17, max_value=70, value=int(preset_vals["Age_at_enrollment"]))
            attendance_lbl = r2c2.selectbox(
                "Waktu Kuliah",
                ["Evening", "Daytime"],
                index=int(preset_vals["Daytime_evening_attendance"]),
            )
            adm_grade = r2c3.number_input(
                "Nilai Masuk (0-200)", min_value=0.0, max_value=200.0, value=float(preset_vals["Admission_grade"]), step=0.5
            )
            prev_grade = r2c4.number_input(
                "Nilai Kualifikasi (0-200)",
                min_value=0.0,
                max_value=200.0,
                value=float(preset_vals["Previous_qualification_grade"]),
                step=0.5,
            )

            r3c1, r3c2, r3c3, r3c4 = st.columns(4)
            tuition_ok = r3c1.selectbox(
                "SPP Lancar?",
                ["Tidak (Menunggak)", "Ya (Up to Date)"],
                index=int(preset_vals["Tuition_fees_up_to_date"]),
            )
            debtor_lbl = r3c2.selectbox(
                "Status Debtor?",
                ["Tidak", "Ya"],
                index=int(preset_vals["Debtor"]),
            )
            scholarship_lbl = r3c3.selectbox(
                "Penerima Beasiswa?",
                ["Tidak", "Ya"],
                index=int(preset_vals["Scholarship_holder"]),
            )
            displaced_lbl = r3c4.selectbox(
                "Mahasiswa Rantau?",
                ["Tidak", "Ya"],
                index=int(preset_vals["Displaced"]),
            )

            st.subheader("2. Performa Akademik Semester 1 & 2")
            s1c1, s1c2, s1c3, s1c4 = st.columns(4)
            s1_enr = s1c1.number_input("Sem 1: Diambil", 0, 26, int(preset_vals["Curricular_units_1st_sem_enrolled"]))
            s1_eval = s1c2.number_input("Sem 1: Evaluasi", 0, 45, int(preset_vals["Curricular_units_1st_sem_evaluations"]))
            s1_app = s1c3.number_input("Sem 1: Lulus", 0, 26, min(int(preset_vals["Curricular_units_1st_sem_approved"]), s1_enr))
            s1_grade = s1c4.number_input(
                "Sem 1: Nilai (0-20)", 0.0, 20.0, float(preset_vals["Curricular_units_1st_sem_grade"]), step=0.1
            )

            s2c1, s2c2, s2c3, s2c4 = st.columns(4)
            s2_enr = s2c1.number_input("Sem 2: Diambil", 0, 26, int(preset_vals["Curricular_units_2nd_sem_enrolled"]))
            s2_eval = s2c2.number_input("Sem 2: Evaluasi", 0, 45, int(preset_vals["Curricular_units_2nd_sem_evaluations"]))
            s2_app = s2c3.number_input("Sem 2: Lulus", 0, 26, min(int(preset_vals["Curricular_units_2nd_sem_approved"]), s2_enr))
            s2_grade = s2c4.number_input(
                "Sem 2: Nilai (0-20)", 0.0, 20.0, float(preset_vals["Curricular_units_2nd_sem_grade"]), step=0.1
            )

        input_row = {
            "Course": COURSE_NAME_TO_CODE[course_name],
            "Marital_status": MARITAL_NAME_TO_CODE[marital_name],
            "Daytime_evening_attendance": 1 if attendance_lbl == "Daytime" else 0,
            "Gender": 1 if gender_lbl == "Male" else 0,
            "Age_at_enrollment": int(age),
            "Admission_grade": float(adm_grade),
            "Previous_qualification_grade": float(prev_grade),
            "Displaced": 1 if displaced_lbl == "Ya" else 0,
            "Debtor": 1 if debtor_lbl == "Ya" else 0,
            "Tuition_fees_up_to_date": 1 if tuition_ok.startswith("Ya") else 0,
            "Scholarship_holder": 1 if scholarship_lbl == "Ya" else 0,
            "Curricular_units_1st_sem_enrolled": int(s1_enr),
            "Curricular_units_1st_sem_evaluations": int(s1_eval),
            "Curricular_units_1st_sem_approved": int(s1_app),
            "Curricular_units_1st_sem_grade": float(s1_grade),
            "Curricular_units_2nd_sem_enrolled": int(s2_enr),
            "Curricular_units_2nd_sem_evaluations": int(s2_eval),
            "Curricular_units_2nd_sem_approved": int(s2_app),
            "Curricular_units_2nd_sem_grade": float(s2_grade),
        }

        X_single = add_engineered_features(pd.DataFrame([input_row]))
        prob_dropout = float(model.predict_proba(X_single)[0, 1])
        prob_grad = 1.0 - prob_dropout
        tier_label, tier_color = classify_risk(prob_dropout)

        with col_result:
            st.subheader("Hasil Analisis Risiko")
            st.plotly_chart(render_gauge(prob_dropout * 100, tier_color), use_container_width=True)

            mc1, mc2 = st.columns(2)
            mc1.metric("Kategori Risiko", f"{tier_label.upper()}")
            mc2.metric("Peluang Lulus", f"{prob_grad*100:.1f}%")

            if tier_label == "Tinggi":
                st.error("⚠️ **PRIORITAS INTERVENSI SEGERA:** Mahasiswa ini berisiko tinggi mengalami dropout.")
            elif tier_label == "Sedang":
                st.warning("🟡 **PERLU PEMANTAUAN:** Mahasiswa menunjukkan sinyal risiko dropout tingkat menengah.")
            else:
                st.success("✅ **KONDISI STABIL:** Mahasiswa memiliki probabilitas kelulusan yang baik.")

            risk_factors, actions = build_recommendations(input_row, prob_dropout)
            st.markdown("#### 🔍 Faktor Risiko Terdeteksi")
            for rf in risk_factors:
                st.markdown(f"- {rf}")

            st.markdown("#### 💡 Rekomendasi Tindakan Bimbingan")
            for act in actions:
                st.markdown(f"- {act}")

    # ================= TAB 2: BATCH & ENROLLED PREDICTION =================
    with tab2:
        st.subheader("Deteksi Risiko Dropout Secara Massal (Batch Prediction)")
        st.markdown(
            "Unggah file CSV data mahasiswa (format sama dengan `data.csv`) atau jalankan prediksi langsung "
            "pada seluruh **794 mahasiswa aktif (`Enrolled`)** Jaya Jaya Institut untuk mendapatkan daftar prioritas bimbingan."
        )

        uploaded = st.file_uploader("Upload file CSV mahasiswa (delimiter `;` atau `,`)", type=["csv"])
        use_enrolled = st.checkbox("Gunakan kohort mahasiswa aktif (`Status == 'Enrolled'`) dari data.csv", value=True)

        batch_df = None
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}")
        elif use_enrolled:
            local_df = load_local_dataset()
            if local_df is not None:
                batch_df = local_df[local_df["Status"] == "Enrolled"].copy().reset_index(drop=True)

        if batch_df is not None:
            missing_cols = [c for c in RAW_SELECTED_FEATURES if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom wajib tidak ditemukan pada CSV: {', '.join(missing_cols)}")
            else:
                X_batch = add_engineered_features(batch_df)
                probs = model.predict_proba(X_batch)[:, 1]
                out = batch_df.copy()
                out["Program_Studi"] = out["Course"].map(COURSE_MAP).fillna(out["Course"].astype(str))
                out["Probabilitas_Dropout (%)"] = np.round(probs * 100, 2)
                out["Kategori_Risiko"] = [classify_risk(p)[0] for p in probs]
                out = out.sort_values("Probabilitas_Dropout (%)", ascending=False).reset_index(drop=True)

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Mahasiswa Dinilai", f"{len(out):,}")
                k2.metric("🔴 Risiko Tinggi (>=65%)", f"{(out['Kategori_Risiko'] == 'Tinggi').sum():,}")
                k3.metric("🟠 Risiko Sedang (35-65%)", f"{(out['Kategori_Risiko'] == 'Sedang').sum():,}")
                k4.metric("🟢 Risiko Rendah (<35%)", f"{(out['Kategori_Risiko'] == 'Rendah').sum():,}")

                fig_hist = px.histogram(
                    out,
                    x="Probabilitas_Dropout (%)",
                    color="Kategori_Risiko",
                    nbins=25,
                    color_discrete_map={"Tinggi": "#D32F2F", "Sedang": "#FB8C00", "Rendah": "#2E7D32"},
                    title="Distribusi Probabilitas Risiko Dropout pada Kohort Terpilih",
                )
                fig_hist.update_layout(height=340)
                st.plotly_chart(fig_hist, use_container_width=True)

                display_cols = [
                    "Program_Studi",
                    "Age_at_enrollment",
                    "Tuition_fees_up_to_date",
                    "Debtor",
                    "Scholarship_holder",
                    "Curricular_units_1st_sem_approved",
                    "Curricular_units_2nd_sem_approved",
                    "Curricular_units_2nd_sem_grade",
                    "Probabilitas_Dropout (%)",
                    "Kategori_Risiko",
                ]
                st.dataframe(out[display_cols].head(50), use_container_width=True)

                csv_bytes = out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Hasil Prediksi Lengkap (CSV)",
                    data=csv_bytes,
                    file_name="hasil_prediksi_risiko_dropout_jaya_jaya.csv",
                    mime="text/csv",
                )
        else:
            st.info("Unggah file CSV atau aktifkan opsi kohort mahasiswa aktif untuk melihat prediksi massal.")

    # ================= TAB 3: MODEL METRICS & INSIGHTS =================
    with tab3:
        st.subheader("Evaluasi Model & Faktor Prediktif Utama")
        if stats:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Dataset Mahasiswa", f"{stats.get('total_students', 0):,}")
            s2.metric("Historis Dropout", f"{stats.get('dropout_count', 0):,} ({stats.get('dropout_rate_pct', 0)}%)")
            s3.metric("Mahasiswa Aktif (Enrolled)", f"{stats.get('enrolled_count', 0):,}")
            s4.metric("Aktif Berisiko Tinggi", f"{stats.get('enrolled_high_risk_count', 0):,}")

        top_feats = meta.get("top_features", [])
        if top_feats:
            imp_df = pd.DataFrame(top_feats).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Top 10 Fitur Paling Berpengaruh ({metrics.get('model_name', 'Model Final')})",
                color_discrete_sequence=["#1565C0"],
            )
            fig_imp.update_layout(height=420)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown(
            """
            ### Ringkasan Insight Utama Jaya Jaya Institut
            1. **Performa Akademik Semester 1 & 2 adalah Sinyal Terkuat**: Jumlah unit mata kuliah yang lulus serta rasio kelulusan di Semester 2 merupakan indikator terpenting untuk membedakan mahasiswa yang akan lulus vs *dropout*.
            2. **Tunggakan SPP & Status Debtor adalah Faktor Risiko Kritis**: Mahasiswa dengan SPP tidak lancar memiliki tingkat *dropout* historis **86,6%**, sementara penerima beasiswa hanya **12,2%**.
            3. **Intervensi Berbasis Risiko**: Dengan memprioritaskan bimbingan akademik dan dukungan finansial kepada mahasiswa berisiko tinggi sejak akhir Semester 1, Jaya Jaya Institut dapat menurunkan angka *dropout* secara signifikan.
            """
        )


if __name__ == "__main__":
    main()
