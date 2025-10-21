
import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --- Load trained model and scaler ---
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

# --- Streamlit page setup ---
st.set_page_config(page_title="Heart Disease Predictor ❤️", page_icon="❤️", layout="wide")

# --- Background & Text Color Fix ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #ffffff, #fce4ec);
        color: #000000 !important;
    }

    h1, h2, h3, h4, h5, h6, p, div, span, label {
        color: #000000 !important;
    }

    .stSidebar {
        background-color: #ffe6e6 !important;
    }

    /* Buttons and headers */
    .stButton>button {
        background-color: #ff4d4d;
        color: white !important;
        font-weight: bold;
        border-radius: 10px;
    }

    .stButton>button:hover {
        background-color: #ff3333;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Sidebar Navigation ---
tab = st.sidebar.radio("📍 Navigate", ["Home", "Predict", "About"])

# =========================
# HOME TAB
# =========================
if tab == "Home":
    st.title("❤️ Heart Disease Prediction System")
    st.subheader("AI-Powered Health Risk Analysis")
    st.write("""
    Welcome to the **Heart Disease Prediction App**, a machine learning-based system developed by **Group 3**.
    This tool predicts whether a person is likely to have heart disease based on key medical attributes.
    """)
    st.image(
        "https://images.unsplash.com/photo-1588776814546-39d5585a40a4?auto=format&fit=crop&w=900&q=80",
        use_container_width=True
    )
    st.markdown("---")
    st.markdown("👨‍💻 **Developed by:** Group 3  \n🏫 **Project:** Heart Disease Prediction using Machine Learning")

# =========================
# PREDICTION TAB
# =========================
elif tab == "Predict":
    st.header("🩺 Enter Patient Details")
    st.markdown("Fill in the following information to predict heart disease risk:")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=45)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.number_input("Chest Pain Type (0-3)", min_value=0, max_value=3, value=0)
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        restecg = st.number_input("Resting ECG Results (0-2)", min_value=0, max_value=2, value=0)

    with col2:
        thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina (0 = No, 1 = Yes)", [0, 1])
        oldpeak = st.number_input("ST Depression (0.0–6.0)", min_value=0.0, max_value=6.0, value=1.0)
        slope = st.number_input("Slope of ST Segment (0-2)", min_value=0, max_value=2, value=0)
        ca = st.number_input("Major Vessels Colored by Fluoroscopy (0-4)", min_value=0, max_value=4, value=0)
        thal = st.number_input("Thalassemia (0-3)", min_value=0, max_value=3, value=1)

    st.markdown("---")

    if st.button("💡 Predict"):
        input_data = np.array([[age, 1 if sex == "Male" else 0, cp, trestbps, chol, fbs,
                                restecg, thalach, exang, oldpeak, slope, ca, thal]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]

        st.markdown("### 🔎 Prediction Result")
        if prediction == 1:
            st.error(f"⚠️ **Heart Disease Detected!**\nRisk Probability: {prob*100:.2f}%")
        else:
            st.success(f"✅ **No Heart Disease Detected.**\nConfidence: {(1-prob)*100:.2f}%")

# =========================
# ABOUT TAB
# =========================
elif tab == "About":
    st.header("📖 About the Project")
    st.write("""
    This project demonstrates how **Machine Learning** can be applied to healthcare for early detection of heart disease.
    Using patient data, the system predicts the likelihood of a person having heart disease.
    
    **Key Highlights:**
    - Algorithm: Random Forest Classifier  
    - Accuracy: ~85–90% (depends on dataset)  
    - Tools: Python, Scikit-Learn, Streamlit  
    - Dataset: Heart Disease (Kaggle)
    """)

    st.subheader("📊 Example Model Comparison")
    model_names = ["Random Forest", "Logistic Regression", "SVM", "KNN"]
    accuracies = [0.87, 0.82, 0.83, 0.80]

    fig, ax = plt.subplots()
    ax.bar(model_names, accuracies, color=['#ff4d4d', '#ff8080', '#ff9999', '#ffb3b3'])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Comparison")
    st.pyplot(fig)

    st.markdown("---")
    st.write("Made with ❤️ by **Group 3**")
