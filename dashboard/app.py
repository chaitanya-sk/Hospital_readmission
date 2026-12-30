
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hospital Intelligence Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "cleaned_data")

ML_DIR = os.path.join(BASE_DIR, "machine_learning")

NLP_DIR = os.path.join(BASE_DIR, "nlp", "results")

# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    patients = pd.read_csv(
        os.path.join(DATA_DIR, "cleaned_patients.csv")
    )

    feedback = pd.read_csv(
        os.path.join(DATA_DIR, "cleaned_feedback.csv")
    )

    labs_path = os.path.join(
        DATA_DIR, "cleaned_labs.json"
    )

    labs = pd.read_json(labs_path)

    return patients, feedback, labs


try:
    patients, feedback, labs = load_data()
except Exception as e:
    st.error(f"Unable to load datasets: {e}")
    st.stop()

# ==========================================
# 4. LOAD ML MODEL
# ==========================================

model_path = os.path.join(
    ML_DIR, "best_readmission_model.pkl"
)

model = None

if os.path.exists(model_path):
    try:
        model = joblib.load(model_path)
    except Exception as e:
        st.warning(f"Model could not be loaded: {e}")

# ==========================================
# 5. LOAD NLP RESULTS
# ==========================================

feedback_path = os.path.join(
    NLP_DIR, "analysed_patient_feedback.csv"
)

if os.path.exists(feedback_path):
    feedback = pd.read_csv(feedback_path)

# ==========================================
# 6. SIDEBAR
# ==========================================

st.sidebar.title("🏥 Hospital Intelligence")

st.sidebar.caption("Analytics & Decision Support")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Patient Analytics",
        "Readmission Analysis",
        "Feedback Analysis",
        "Patient Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Academic demonstration dashboard. "
    "Dataset contains synthetic demonstration records."
)

# ==========================================
# 7. COMMON CALCULATIONS
# ==========================================

total_patients = len(patients)

readmission_col = "readmitted_30d"

readmitted = 0

if readmission_col in patients.columns:
    readmitted = int(
        pd.to_numeric(
            patients[readmission_col],
            errors="coerce"
        ).fillna(0).sum()
    )

readmission_rate = (
    readmitted / total_patients * 100
    if total_patients else 0
)

avg_age = (
    patients["age"].mean()
    if "age" in patients.columns else 0
)

avg_stay = (
    patients["length_of_stay_days"].mean()
    if "length_of_stay_days" in patients.columns
    else 0
)

# ==========================================
# 8. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("Hospital Analytics Dashboard")

    st.caption(
        "Patient monitoring, readmission analytics "
        "and feedback intelligence"
    )

    st.divider()

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Patients",
        f"{total_patients:,}"
    )

    c2.metric(
        "Readmitted Patients",
        f"{readmitted:,}"
    )

    c3.metric(
        "Readmission Rate",
        f"{readmission_rate:.1f}%"
    )

    c4.metric(
        "Average Patient Age",
        f"{avg_age:.1f} years"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Patient Medical Conditions")

        if "primary_condition" in patients.columns:

            condition_data = (
                patients["primary_condition"]
                .fillna("Unknown")
                .value_counts()
                .reset_index()
            )

            condition_data.columns = [
                "Condition", "Patients"
            ]

            fig = px.bar(
                condition_data,
                x="Patients",
                y="Condition",
                orientation="h",
                color="Patients",
                title="Patient Distribution by Condition"
            )

            st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Readmission Distribution")

        if readmission_col in patients.columns:

            readmit_data = patients[
                readmission_col
            ].value_counts().reset_index()

            readmit_data.columns = [
                "Readmission", "Patients"
            ]

            readmit_data["Status"] = (
                readmit_data["Readmission"]
                .map({0: "Not Readmitted", 1: "Readmitted"})
                .fillna("Other")
            )

            fig = px.pie(
                readmit_data,
                names="Status",
                values="Patients",
                hole=0.5,
                title="30-Day Readmission Status"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Hospital Summary")

    st.write(
        f"Average length of stay: **{avg_stay:.1f} days**"
    )

    st.write(
        f"Total feedback records: **{len(feedback):,}**"
    )

    st.write(
        f"Total laboratory records: **{len(labs):,}**"
    )

# ==========================================
# 9. PATIENT ANALYTICS
# ==========================================

elif page == "Patient Analytics":

    st.title("Patient Analytics")

    col1, col2 = st.columns(2)

    with col1:

        if "age" in patients.columns:

            fig = px.histogram(
                patients,
                x="age",
                nbins=15,
                title="Patient Age Distribution",
                color_discrete_sequence=["#2471A3"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        if "gender" in patients.columns:

            fig = px.pie(
                patients,
                names="gender",
                title="Patient Gender Distribution",
                hole=0.4
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    if "admission_type" in patients.columns:

        fig = px.histogram(
            patients,
            x="admission_type",
            color="admission_type",
            title="Admission Type Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if "length_of_stay_days" in patients.columns:

        fig = px.box(
            patients,
            y="length_of_stay_days",
            title="Hospital Length of Stay"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==========================================
# 10. READMISSION ANALYSIS
# ==========================================

elif page == "Readmission Analysis":

    st.title("30-Day Readmission Analysis")

    if readmission_col not in patients.columns:

        st.warning("Readmission target column not available.")

    else:

        st.metric(
            "Observed 30-Day Readmission Rate",
            f"{readmission_rate:.2f}%"
        )

        if model is not None:

            st.subheader("Model-Based Patient Risk Estimates")

            # Recreate the model's input features
            X = patients.drop(
                columns=[
                    "readmitted_30d",
                    "patient_id",
                    "admission_date",
                    "data_type_note"
                ],
                errors="ignore"
            )

            try:

                probabilities = model.predict_proba(X)[:, 1]

                risk_data = patients.copy()

                risk_data["Predicted Risk (%)"] = (
                    probabilities * 100
                )

                risk_data["Risk Category"] = pd.cut(
                    probabilities,
                    bins=[-0.001, 0.30, 0.60, 1.001],
                    labels=["Low", "Moderate", "High"]
                )

                risk_counts = (
                    risk_data["Risk Category"]
                    .value_counts()
                    .reindex(
                        ["Low", "Moderate", "High"],
                        fill_value=0
                    )
                    .reset_index()
                )

                risk_counts.columns = [
                    "Risk Category", "Patients"
                ]

                fig = px.bar(
                    risk_counts,
                    x="Risk Category",
                    y="Patients",
                    color="Risk Category",
                    title="Model-Based Risk Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Patient Risk Table")

                display_cols = [
                    c for c in [
                        "patient_id",
                        "age",
                        "primary_condition",
                        "Predicted Risk (%)",
                        "Risk Category"
                    ]
                    if c in risk_data.columns
                ]

                st.dataframe(
                    risk_data[display_cols].sort_values(
                        "Predicted Risk (%)",
                        ascending=False
                    ),
                    use_container_width=True
                )

            except Exception as e:

                st.error(
                    f"Prediction error. Check training features: {e}"
                )

        else:

            st.warning(
                "ML model file not found. Complete Step 4 first."
            )

# ==========================================
# 11. FEEDBACK ANALYSIS
# ==========================================

elif page == "Feedback Analysis":

    st.title("Patient Feedback Intelligence")

    sentiment_column = (
        "predicted_sentiment"
        if "predicted_sentiment" in feedback.columns
        else "sentiment_demo_label"
    )

    if sentiment_column in feedback.columns:

        sentiment_data = (
            feedback[sentiment_column]
            .value_counts()
            .reset_index()
        )

        sentiment_data.columns = [
            "Sentiment", "Feedback Count"
        ]

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                sentiment_data,
                names="Sentiment",
                values="Feedback Count",
                hole=0.5,
                title="Patient Sentiment Distribution"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.bar(
                sentiment_data,
                x="Sentiment",
                y="Feedback Count",
                color="Sentiment",
                title="Feedback Sentiment Overview"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    if "complaint_category" in feedback.columns:

        st.subheader("Most Common Patient Complaints")

        complaint_data = (
            feedback["complaint_category"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        complaint_data.columns = [
            "Complaint Category", "Count"
        ]

        fig = px.bar(
            complaint_data,
            x="Count",
            y="Complaint Category",
            orientation="h",
            title="Complaint Category Analysis"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Patient Feedback Records")

    st.dataframe(
        feedback.head(100),
        use_container_width=True
    )

# ==========================================
# 12. PATIENT EXPLORER
# ==========================================

elif page == "Patient Explorer":

    st.title("Patient Explorer")

    if "patient_id" in patients.columns:

        selected_patient = st.selectbox(
            "Search Patient ID",
            patients["patient_id"].astype(str).tolist()
        )

        patient = patients[
            patients["patient_id"].astype(str)
            == selected_patient
        ].iloc[0]

        st.subheader("Patient Information")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Age",
            str(patient.get("age", "N/A"))
        )

        c2.metric(
            "Condition",
            str(patient.get("primary_condition", "N/A"))
        )

        c3.metric(
            "Admission Type",
            str(patient.get("admission_type", "N/A"))
        )

        st.write("### Complete Patient Record")

        st.dataframe(
            patient.to_frame("Patient Details"),
            use_container_width=True
        )

    else:

        st.warning("Patient ID column not found.")

# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "Hospital Readmission & Patient Feedback "
    "Triage System | Academic Prototype | "
    "Synthetic demonstration data | "
    "Not for clinical decision-making"
)
