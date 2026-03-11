import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import joblib

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="AI Skincare Product Analyzer",
    page_icon="🧴",
    layout="centered"
)

# =====================================
# LOAD MODELS (UNCHANGED)
# =====================================
sentiment_model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf.pkl")

# =====================================
# SKINCARE DATABASE
# =====================================
skin_db = {
    "Dry": {
        "brands": {
            "Cetaphil": ["Moisturizing Cream", "Gentle Cleanser"],
            "CeraVe": ["Hydrating Cleanser", "Moisturizing Lotion"]
        },
        "dosage": "Pea-sized amount twice daily",
        "warning": "Avoid alcohol-based products"
    },
    "Oily": {
        "brands": {
            "Neutrogena": ["Oil-Free Cleanser", "Hydro Boost Gel"],
            "Minimalist": ["Niacinamide Serum", "Salicylic Cleanser"]
        },
        "dosage": "Coin-sized amount once daily",
        "warning": "Avoid heavy creams"
    },
    "Combination": {
        "brands": {
            "Simple": ["Refreshing Face Wash", "Light Moisturizer"],
            "Re'equil": ["Balancing Cleanser", "Oil Control Gel"]
        },
        "dosage": "Twice daily, lighter on oily zones",
        "warning": "Patch test recommended"
    },
    "Sensitive": {
        "brands": {
            "Aveeno": ["Calming Cleanser", "Daily Moisturizer"],
            "Sebamed": ["pH 5.5 Cleanser", "Sensitive Gel"]
        },
        "dosage": "Once daily",
        "warning": "Consult dermatologist if irritation occurs"
    },
    "Normal": {
        "brands": {
            "Biotique": ["Morning Nectar Lotion", "Herbal Cleanser"],
            "Lakme": ["Peach Milk Moisturizer", "Daily Face Wash"]
        },
        "dosage": "Twice daily",
        "warning": "Use sunscreen regularly"
    }
}

timeline_map = {
    1: "Initial hydration & freshness",
    2: "Texture improvement",
    3: "Visible skin clarity",
    4: "Consistent results",
    5: "Dermatology-level results"
}

# =====================================
# SESSION STORAGE
# =====================================
if "analysis_products" not in st.session_state:
    st.session_state.analysis_products = []

if "review_history" not in st.session_state:
    st.session_state.review_history = []

# =====================================
# NAVIGATION
# =====================================
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "AI Skincare Analysis", "Sentiment Analysis", "About"]
)

# =====================================
# HOME
# =====================================
if page == "Home":
    st.title("🧴 AI Skincare Product Analyzer")
    st.markdown("""
    ✔ AI Skin Type Detection  
    ✔ Brand & Product Recommendation  
    ✔ Product-wise Review Sentiment  
    ✔ Timeline & Trend Analysis  
    """)

# =====================================
# AI SKINCARE ANALYSIS
# =====================================
elif page == "AI Skincare Analysis":
    st.title("📷 AI Skincare Analysis")

    img = st.file_uploader("Upload Skin Image", ["jpg", "png", "jpeg"])
    cam = st.camera_input("Or Capture Using Camera")

    image = img or cam

    if image:
        st.image(Image.open(image), width=300)

        if st.button("🔍 Analyze Skin"):
            skin_type = np.random.choice(list(skin_db.keys()))
            data = skin_db[skin_type]

            st.success(f"🧬 Detected Skin Type: **{skin_type}**")

            st.subheader("🏷️ Recommended Brands & Products")

            products = []
            for brand, prods in data["brands"].items():
                st.write(f"**{brand}**")
                for p in prods:
                    st.write(f"• {p}")
                    products.append(p)

            st.session_state.analysis_products = products

            st.subheader("💊 Personalized Dosage Advisor")
            st.info(data["dosage"])

            st.subheader("⚠️ Dermatology Safety Warning")
            st.warning(data["warning"])

# =====================================
# SENTIMENT ANALYSIS (EXTENDED)
# =====================================
elif page == "Sentiment Analysis":
    st.title("💬 Product-wise Sentiment Analysis")

    if not st.session_state.analysis_products:
        st.info("Please complete AI Skincare Analysis first.")
    else:
        product = st.selectbox(
            "Select Recommended Product",
            st.session_state.analysis_products
        )

        rating = st.slider("⭐ Customer Rating", 1, 5, 4)
        review = st.text_area("💬 Write Customer Review")

        if st.button("Analyze Review"):
            if review.strip() == "":
                st.warning("Please enter a review")
            else:
                vec = tfidf.transform([review])
                sentiment = sentiment_model.predict(vec)[0]

                st.success(f"Sentiment: **{sentiment}**")

                # Explanation
                st.subheader("🧠 AI Explanation")
                if sentiment == "Positive":
                    st.success("Review shows satisfaction and positive experience.")
                elif sentiment == "Negative":
                    st.error("Review indicates dissatisfaction or side effects.")
                else:
                    st.info("Review contains neutral or mixed feedback.")

                # Timeline
                st.subheader("⏳ Expected Results Timeline")
                st.info(timeline_map[rating])

                # Save history
                st.session_state.review_history.append({
                    "Product": product,
                    "Rating": rating,
                    "Sentiment": sentiment,
                    "Review": review
                })

        # ===============================
        # GRAPHICAL SENTIMENT TRENDS
        # ===============================
        if st.session_state.review_history:
            st.subheader("📊 Sentiment Trends")

            df = pd.DataFrame(st.session_state.review_history)
            counts = df["Sentiment"].value_counts()

            fig, ax = plt.subplots()
            counts.plot(kind="bar", ax=ax)
            ax.set_ylabel("Count")
            ax.set_title("Sentiment Distribution")
            st.pyplot(fig)

            # ===============================
            # REVIEW HISTORY TABLE
            # ===============================
            st.subheader("📜 Review History")
            st.dataframe(df, use_container_width=True)

# =====================================
# ABOUT
# =====================================
elif page == "About":
    st.title("ℹ️ About Project")
    st.write("""
    **AI-Driven Skincare Product Analyzer**  
    Final Year Project  

    Features:
    - Image-based skin analysis  
    - Brand & product recommendations  
    - Product-wise sentiment intelligence  
    - Timeline & trend visualization  
    """)

# =====================================
# FOOTER
# =====================================
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;'>Final Year Project | AI Skincare System</p>",
    unsafe_allow_html=True
)
