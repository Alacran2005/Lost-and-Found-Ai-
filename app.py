import os
import tempfile
import time
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Lost & Found AI", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOUND_FOLDER = os.path.join(BASE_DIR, "images", "Found")
LOG_FILE = os.path.join(BASE_DIR, "results_log.csv")

# -----------------------------
# SESSION STATE
# -----------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "page" not in st.session_state:
    st.session_state.page = "matcher"

# -----------------------------
# DEMO LOGIN
# -----------------------------
VALID_USERNAME = "admin"
VALID_PASSWORD = "greenwich123"

# -----------------------------
# MODEL
# -----------------------------
@st.cache_resource
def load_model():
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def get_features(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        features = model(img)
    return features.numpy()

def similarity(img1, img2):
    f1 = get_features(img1)
    f2 = get_features(img2)
    return cosine_similarity(f1, f2)[0][0]

def find_matches(lost_image_path, found_root, selected_category):
    results = []
    category_path = os.path.join(found_root, selected_category)

    if not os.path.exists(category_path):
        return results

    for file in os.listdir(category_path):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(category_path, file)
            score = similarity(lost_image_path, path)
            results.append((file, selected_category, score, path))

    results.sort(key=lambda x: x[2], reverse=True)
    return results

def save_log(upload_name, category, best_match, score):
    data = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "uploaded": upload_name,
        "selected_category": category,
        "best_match": best_match,
        "score_percent": round(score * 100, 2)
    }
    df = pd.DataFrame([data])

    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(LOG_FILE, index=False)

def get_dataset_stats():
    stats = {}
    total = 0

    if os.path.exists(FOUND_FOLDER):
        for category in os.listdir(FOUND_FOLDER):
            category_path = os.path.join(FOUND_FOLDER, category)
            if os.path.isdir(category_path):
                count = len([
                    f for f in os.listdir(category_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ])
                stats[category] = count
                total += count

    return stats, total

def get_recommendation(score_percent):
    if score_percent >= 70:
        return "Likely match", "success"
    elif score_percent >= 40:
        return "Possible match - manual review recommended", "warning"
    else:
        return "Unlikely match", "error"

# -----------------------------
# LOGIN PAGE
# -----------------------------
def login_page():
    st.title("🔐 Lost and Found AI Login")
    st.markdown("""
    Welcome to the Lost and Found Image Matching System.  
    Please log in to continue.
    """)

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == VALID_USERNAME and password == VALID_PASSWORD:
            st.session_state.logged_in = True
            st.success("Login successful.")
            st.rerun()
        else:
            st.error("Invalid username or password.")

# -----------------------------
# SIDEBAR
# -----------------------------
def sidebar_menu():
    st.sidebar.title("Navigation")

    if st.sidebar.button("🔍 Matcher"):
        st.session_state.page = "matcher"
        st.rerun()

    if st.sidebar.button("📊 Admin Dashboard"):
        st.session_state.page = "dashboard"
        st.rerun()

    if st.sidebar.button("ℹ️ About System"):
        st.session_state.page = "about"
        st.rerun()

    if st.sidebar.button("🚪 Logout"):
        st.session_state.logged_in = False
        st.session_state.page = "matcher"
        st.rerun()

# -----------------------------
# MATCHER PAGE
# -----------------------------
def matcher_page():
    st.markdown("## 🎓 University of Greenwich - Lost & Found AI System")
    st.title("🔍 Image Matching System")

    st.markdown("""
    This prototype uses deep learning to compare an uploaded lost item image with a structured database of found items.
    The system extracts visual features and ranks the most similar images within the selected category.
    """)

    selected_category = st.selectbox(
        "Select item category",
        ["bags", "keys", "phones", "wallets"]
    )

    uploaded_file = st.file_uploader("📤 Upload Lost Item Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        start_time = time.time()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(uploaded_file.read())
            lost_image_path = tmp_file.name

        st.subheader("📌 Uploaded Item")
        st.image(lost_image_path, width=300)

        matches = find_matches(lost_image_path, FOUND_FOLDER, selected_category)

        if len(matches) == 0:
            st.error(f"No images found in category folder: {selected_category}")
        else:
            st.subheader("🏆 Top Matches")

            cols = st.columns(3)

            for i, (file_name, category, score, path) in enumerate(matches[:3]):
                confidence = score * 100
                recommendation, level = get_recommendation(confidence)

                with cols[i]:
                    if i == 0:
                        st.markdown("### 🥇 Best Match")

                    st.image(path, use_container_width=True)
                    st.write(f"**File:** {file_name}")
                    st.write(f"**Category:** {category.capitalize()}")
                    st.write(f"**Confidence:** {confidence:.2f}%")

                    if level == "success":
                        st.success(recommendation)
                    elif level == "warning":
                        st.warning(recommendation)
                    else:
                        st.error(recommendation)

            best_file, best_category, best_score, _ = matches[0]
            best_percent = best_score * 100
            best_recommendation, best_level = get_recommendation(best_percent)

            st.subheader("📊 Match Summary")
            st.write(f"**Best Match:** {best_file}")
            st.write(f"**Category:** {best_category.capitalize()}")
            st.write(f"**Confidence:** {best_percent:.2f}%")

            if best_level == "success":
                st.success(best_recommendation)
            elif best_level == "warning":
                st.warning(best_recommendation)
            else:
                st.error(best_recommendation)

            end_time = time.time()
            st.write(f"⏱ **Processing Time:** {end_time - start_time:.2f} seconds")

            st.info(
                "This system performs similarity-based retrieval rather than strict object classification. "
                "Results may be affected by lighting, background clutter, and object orientation."
            )

            save_log(uploaded_file.name, selected_category, best_file, best_score)

# -----------------------------
# DASHBOARD PAGE
# -----------------------------
def dashboard_page():
    st.markdown("## 🎓 University of Greenwich - Lost & Found AI System")
    st.title("📊 Admin Dashboard")

    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)

        if "score_percent" in df.columns:
            df["score_percent"] = df["score_percent"].astype(float).round(2)
            df["score_percent"] = df["score_percent"].astype(str) + "%"

        df = df.rename(columns={"score_percent": "Confidence (%)"})

        st.subheader("📁 Search Log")
        st.dataframe(df, use_container_width=True)

        st.subheader("📈 Summary Statistics")
        st.write(f"Total Searches: {len(df)}")

        if "selected_category" in df.columns:
            st.bar_chart(df["selected_category"].value_counts())

    else:
        st.warning("No log file found yet.")

    stats, total = get_dataset_stats()

    st.subheader("🗂 Dataset Statistics")
    st.write(f"Total Dataset Images: {total}")

# -----------------------------
# ABOUT PAGE
# -----------------------------
def about_page():
    st.markdown("## 🎓 University of Greenwich - Lost & Found AI System")
    st.title("ℹ️ About the System")

    st.markdown("""
    This system is a prototype AI-based lost and found application.

    It uses:
    - EfficientNet-B0 for feature extraction
    - Cosine similarity for comparison
    - Category-based filtering

    The system performs similarity-based retrieval rather than strict object classification,
    which explains occasional cross-category similarities.

    Limitations:
    - Sensitive to lighting and angles
    - Background noise affects results
    """)

# -----------------------------
# ROUTING
# -----------------------------
if st.session_state.logged_in:
    sidebar_menu()

    if st.session_state.page == "matcher":
        matcher_page()
    elif st.session_state.page == "dashboard":
        dashboard_page()
    elif st.session_state.page == "about":
        about_page()
else:
    login_page()