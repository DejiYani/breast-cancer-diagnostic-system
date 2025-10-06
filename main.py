import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- Cache the model and columns ---
@st.cache_resource
def load_model():
    model = joblib.load("naive_bayes_model.joblib")
    feature_columns = joblib.load("naive_bayes_columns.joblib")
    return model, feature_columns

model, feature_columns = load_model()

# --- Prediction Function ---
def predict_breast_cancer(input_data):
    """
    input_data: dict with keys = feature names, values = patient values
    """
    data = [input_data[col] for col in feature_columns]
    data = np.array(data).reshape(1, -1)
    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0]
    return prediction, prob

# --- Streamlit UI ---
st.set_page_config(page_title="Breast Cancer Diagnostic Prediction", page_icon="🩺", layout="wide")

st.title("🩺 Breast Cancer Diagnostic Prediction System")
st.write("Enter diagnostic measurements of cell nuclei to predict if the tumor is **Benign (non-cancerous)** or **Malignant (cancerous)**.")

# --- Feature Guide ---
with st.expander("📘 Guide: What Each Feature Means"):
    st.markdown("""
    These are measurements derived from digitized images of breast cell nuclei:

    **Mean Features (average values):**
    - `radius_mean` — average size of the nuclei  
    - `texture_mean` — variation in gray-scale intensity  
    - `perimeter_mean` — average perimeter length of nuclei  
    - `area_mean` — average area of nuclei  
    - `smoothness_mean` — variation in radius lengths  
    - `compactness_mean` — (perimeter² / area - 1.0)  
    - `concavity_mean` — severity of concave portions of the cell contour  
    - `concave points_mean` — number of concave portions on contour  
    - `symmetry_mean` — how symmetric the cell nuclei are  
    - `fractal_dimension_mean` — complexity of the cell border  

    **Standard Error Features (variation of measurements):**
    - `radius_se`, `texture_se`, `perimeter_se`, `area_se`, `smoothness_se`, `compactness_se`,  
      `concavity_se`, `concave points_se`, `symmetry_se`, `fractal_dimension_se`

    **Worst (Largest) Features (max observed values):**
    - `radius_worst`, `texture_worst`, `perimeter_worst`, `area_worst`, `smoothness_worst`,  
      `compactness_worst`, `concavity_worst`, `concave points_worst`, `symmetry_worst`,  
      `fractal_dimension_worst`
    """)

st.divider()

# --- Input Section ---
st.subheader("🧮 Input Diagnostic Feature Values")

with st.expander("Enter tumor feature values manually"):
    col1, col2, col3 = st.columns(3)
    user_input = {}

    for i, col in enumerate(feature_columns):
        if i % 3 == 0:
            user_input[col] = col1.number_input(f"{col}", value=0.0, step=0.01, format="%.4f")
        elif i % 3 == 1:
            user_input[col] = col2.number_input(f"{col}", value=0.0, step=0.01, format="%.4f")
        else:
            user_input[col] = col3.number_input(f"{col}", value=0.0, step=0.01, format="%.4f")

st.divider()

# --- Predict Button ---
if st.button("🔍 Predict Diagnosis", use_container_width=True, type="primary"):
    pred, prob = predict_breast_cancer(user_input)
    diagnosis = "🦠 Malignant (Cancerous)" if pred == 1 else "✅ Benign (Non-Cancerous)"

    st.markdown(f"### **Prediction Result:** {diagnosis}")
    st.progress(int(prob[1] * 100) if pred == 1 else int(prob[0] * 100))

    colA, colB = st.columns(2)
    with colA:
        st.metric(label="Probability (Benign)", value=f"{prob[0]*100:.2f}%")
    with colB:
        st.metric(label="Probability (Malignant)", value=f"{prob[1]*100:.2f}%")

    st.caption("Disclaimer: This prediction is based on statistical patterns from training data and should not replace medical diagnosis.")



# --- Sample Input Examples ---
with st.expander("📊 Sample Data (for testing)"):
    st.write("Here are two examples you can try filling into the inputs above:")

    st.markdown("""
    **🟢 Benign Sample (non-cancerous):**
    ```
    radius_mean: 12.32
    texture_mean: 12.39
    perimeter_mean: 78.85
    area_mean: 464.1
    smoothness_mean: 0.1028
    compactness_mean: 0.06981
    concavity_mean: 0.03987
    concave points_mean: 0.03700
    symmetry_mean: 0.1959
    fractal_dimension_mean: 0.05955
    radius_se: 0.2360
    texture_se: 1.380
    perimeter_se: 1.476
    area_se: 17.23
    smoothness_se: 0.0060
    compactness_se: 0.0082
    concavity_se: 0.0056
    concave points_se: 0.0051
    symmetry_se: 0.0200
    fractal_dimension_se: 0.0027
    radius_worst: 13.50
    texture_worst: 15.34
    perimeter_worst: 86.00
    area_worst: 540.0
    smoothness_worst: 0.1240
    compactness_worst: 0.0870
    concavity_worst: 0.0600
    concave points_worst: 0.0500
    symmetry_worst: 0.2500
    fractal_dimension_worst: 0.0670
    ```

    **🔴 Malignant Sample (cancerous):**
    ```
    radius_mean: 20.57
    texture_mean: 17.77
    perimeter_mean: 132.90
    area_mean: 1326.0
    smoothness_mean: 0.08474
    compactness_mean: 0.07864
    concavity_mean: 0.08690
    concave points_mean: 0.07017
    symmetry_mean: 0.1812
    fractal_dimension_mean: 0.05667
    radius_se: 0.5435
    texture_se: 0.7339
    perimeter_se: 3.398
    area_se: 74.08
    smoothness_se: 0.0052
    compactness_se: 0.0131
    concavity_se: 0.0186
    concave points_se: 0.0134
    symmetry_se: 0.0139
    fractal_dimension_se: 0.0035
    radius_worst: 24.99
    texture_worst: 23.41
    perimeter_worst: 158.80
    area_worst: 1956.0
    smoothness_worst: 0.1238
    compactness_worst: 0.1866
    concavity_worst: 0.2416
    concave points_worst: 0.1860
    symmetry_worst: 0.2750
    fractal_dimension_worst: 0.0890
    ```
    """)


# --- File Upload Section ---
uploaded_file = st.file_uploader("📂 Upload patient data (CSV file)", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.subheader("📄 Uploaded Data Preview:")
    st.write(data.head())

    # Ensure column alignment
    missing_cols = [col for col in feature_columns if col not in data.columns]
    if missing_cols:
        st.error(f"The following required columns are missing: {missing_cols}")
    else:
        # Predict
        preds = model.predict(data[feature_columns])
        probs = model.predict_proba(data[feature_columns])

        # Display results
        st.subheader("🔍 Prediction Results:")
        for i in range(len(preds)):
            diagnosis = "Malignant" if preds[i] == 1 else "Benign"
            st.write(f"**Patient {i+1}: {diagnosis}**")
            st.write(f" - Probability (Benign): {probs[i][0]:.4f}")
            st.write(f" - Probability (Malignant): {probs[i][1]:.4f}")
            st.write("---")

    st.caption("⚠️ Note: This system is for educational and research purposes only, not a substitute for medical diagnosis.")