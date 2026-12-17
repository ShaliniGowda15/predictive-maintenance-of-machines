
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

# ---------------- LOAD MODEL AND DATA ----------------

@st.cache_resource
def load_model():
    return joblib.load("models/maintenance_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("dataset/ai4i2020.csv")

model = load_model()
data = load_data()

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
}

[data-testid="stMetric"] {
    background-color: #17243A;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263852;
}

h1, h2, h3 {
    color: #E2E8F0;
}

p, label {
    color: #CBD5E1;
}

.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ MACHINE CARE")
st.sidebar.caption("Predictive Maintenance System")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Machine Prediction",
        "Analytics",
        "Maintenance Recommendations",
        "Dataset Explorer"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("Machine Learning Model Loaded")
st.sidebar.caption("Algorithm: Random Forest Classifier")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("⚙️ Predictive Maintenance Dashboard")
    st.write("Monitor machine health and identify possible failures.")

    total = len(data)
    failures = int(data["Machine failure"].sum())
    healthy = total - failures
    failure_rate = failures / total * 100

    st.markdown("### Machine Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total:,}")
    c2.metric("Healthy Records", f"{healthy:,}")
    c3.metric("Failure Records", f"{failures:,}")
    c4.metric("Failure Rate", f"{failure_rate:.2f}%")

    st.markdown("---")
    st.subheader("Machine Failure Analysis")

    col1, col2 = st.columns(2)

    with col1:
        failure_counts = pd.DataFrame({
            "Status": ["Healthy", "Failure"],
            "Count": [healthy, failures]
        })

        fig = px.pie(
            failure_counts,
            names="Status",
            values="Count",
            hole=0.55,
            title="Healthy vs Failed Records",
            color="Status",
            color_discrete_map={
                "Healthy": "#22C55E",
                "Failure": "#EF4444"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            data,
            x="Rotational speed [rpm]",
            color="Machine failure",
            title="Rotational Speed Distribution",
            color_discrete_sequence=["#3B82F6", "#EF4444"]
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "This dashboard displays statistics from the "
        "historical machine dataset."
    )

# ---------------- MACHINE PREDICTION ----------------

elif page == "Machine Prediction":

    st.title("🔍 Machine Health Prediction")
    st.write("Enter machine sensor readings to predict its failure risk.")

    st.markdown("### Enter Sensor Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=250.0,
                max_value=350.0,
                value=300.0,
                step=0.1
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=250.0,
                max_value=400.0,
                value=310.0,
                step=0.1
            )

            rpm = st.number_input(
                "Rotational Speed (RPM)",
                min_value=500,
                max_value=5000,
                value=1500
            )

        with col2:
            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=150.0,
                value=40.0,
                step=0.1
            )

            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=300,
                value=100
            )

        submitted = st.form_submit_button(
            "🔍 Predict Machine Health",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.markdown("---")
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Failure Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        # MACHINE HEALTH INDICATOR

        st.markdown("### 🩺 Machine Health Indicator")

        if probability < 0.20:
            health = "HEALTHY"
            color = "#22C55E"
            message = "Low estimated failure risk"

        elif probability < 0.50:
            health = "WARNING"
            color = "#FACC15"
            message = "Moderate estimated failure risk"

        else:
            health = "CRITICAL"
            color = "#EF4444"
            message = "High estimated failure risk"

        st.markdown(
            f"""
            <div style="
                background-color: #17243A;
                border-left: 8px solid {color};
                padding: 22px;
                border-radius: 12px;
                margin-top: 15px;
            ">
                <h2 style="color: {color}; margin: 0;">
                    {health}
                </h2>
                <p style="color: white; margin-top: 8px;">
                    {message}
                </p>
                <h3 style="color: white;">
                    {probability * 100:.2f}% estimated failure probability
                </h3>
            </div>
            """,
            unsafe_allow_html=True
        )


        if prediction == 1:

            st.error("⚠️ MACHINE FAILURE RISK DETECTED")

            st.warning(
                "The model predicts a possible machine failure. "
                "Inspect the machine and arrange maintenance."
            )

        else:

            st.success("✅ MACHINE PREDICTED AS NORMAL")

            st.info(
                "The model predicts no failure for the entered "
                "sensor readings. Continue regular monitoring."
            )

        st.caption(
            "This is a model prediction, not a guarantee of actual "
            "machine condition. Failure probability is an estimate."
        )

# ---------------- ANALYTICS ----------------

elif page == "Analytics":

    st.title("📊 Machine Analytics")
    st.write("Explore machine operating conditions and sensor patterns.")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            data.sample(min(1000, len(data)), random_state=42),
            x="Air temperature [K]",
            y="Process temperature [K]",
            color="Machine failure",
            title="Temperature Analysis",
            color_discrete_sequence=["#3B82F6", "#EF4444"]
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            data,
            x="Machine failure",
            y="Torque [Nm]",
            color="Machine failure",
            title="Torque Analysis"
        )

        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        data,
        x="Tool wear [min]",
        color="Machine failure",
        title="Tool Wear Analysis",
        color_discrete_sequence=["#3B82F6", "#EF4444"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sensor Summary")

    summary = data[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].describe().round(2)

    st.dataframe(summary, use_container_width=True)

# ---------------- MAINTENANCE RECOMMENDATIONS ----------------

elif page == "Maintenance Recommendations":

    st.title("🛠️ Maintenance Recommendations")

    st.write(
        "General maintenance suggestions for industrial machines."
    )

    st.markdown("### Recommended Maintenance Actions")

    recommendations = [
        (
            "🌡️ Temperature Monitoring",
            "Regularly monitor air and process temperatures. "
            "Investigate unusual temperature changes."
        ),
        (
            "⚙️ Rotational Speed",
            "Check machine speed and inspect rotating components "
            "if unusual readings are observed."
        ),
        (
            "🔧 Torque Inspection",
            "Monitor torque variations and inspect the machine "
            "for possible mechanical issues."
        ),
        (
            "🛠️ Tool Wear",
            "Inspect tools regularly and replace worn-out tools "
            "when required."
        ),
        (
            "📋 Routine Maintenance",
            "Perform scheduled inspection, cleaning and servicing."
        )
    ]

    for title, description in recommendations:
        with st.expander(title):
            st.write(description)

    st.info(
        "Recommendations are general guidelines. Actual maintenance "
        "decisions should be made after physical machine inspection."
    )

# ---------------- DATASET EXPLORER ----------------

elif page == "Dataset Explorer":

    st.title("📁 Machine Dataset Explorer")

    st.write("Explore the historical machine operating records.")

    st.metric("Total Dataset Records", f"{len(data):,}")

    search = st.text_input(
        "Search by Product ID"
    )

    filtered_data = data.copy()

    if search:
        filtered_data = filtered_data[
            filtered_data["Product ID"].astype(str).str.contains(
                search,
                case=False,
                na=False
            )
        ]

    st.dataframe(
        filtered_data,
        use_container_width=True,
        height=400
    )

    csv = filtered_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Dataset",
        data=csv,
        file_name="machine_data.csv",
        mime="text/csv"
    )

# ---------------- FOOTER ----------------

st.sidebar.markdown("---")
st.sidebar.caption("Predictive Maintenance | ML Mini Project")
st.sidebar.caption("Built using Python and Streamlit")
