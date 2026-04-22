# 🎓 Lost and Found AI System

This project presents an AI-based system designed to match lost and found items using image recognition techniques. The system analyses uploaded images and compares them against a structured dataset to identify visually similar items.

---

## 🚀 Features

- Upload images of lost items  
- Automatic feature extraction using EfficientNet-B0  
- Similarity-based matching using cosine similarity  
- Category-based filtering (e.g. phones, wallets, keys)  
- Confidence scoring:
  - Likely match  
  - Possible match (manual review recommended)  
  - Unlikely match  

---

## 🧠 Technologies Used

- PyTorch  
- EfficientNet-B0  
- Streamlit  
- NumPy  
- Scikit-learn  
- Pillow  

---

## ⚙️ How the System Works

1. The user uploads an image  
2. The image is preprocessed (resized and normalised)  
3. EfficientNet-B0 extracts visual features  
4. Features are compared using cosine similarity  
5. The system ranks and displays the most similar matches  

---

## ▶️ How to Run

Install dependencies:

```bash
pip install -r requirements.txt
