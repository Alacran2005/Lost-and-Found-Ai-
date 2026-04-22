# Lost and Found AI System

This project presents an artificial intelligence-based system designed to match lost and found items using image recognition techniques. The system analyses uploaded images and compares them against a structured dataset to identify visually similar items.

---

## Features

* Upload images of lost items
* Feature extraction using EfficientNet-B0
* Similarity-based matching using cosine similarity
* Category-based filtering (e.g. phones, wallets, keys)
* Confidence-based classification:

  * Likely match
  * Possible match (manual review recommended)
  * Unlikely match

---

## Technologies Used

* PyTorch
* EfficientNet-B0
* Streamlit
* NumPy
* Scikit-learn
* Pillow

---

## System Overview

1. The user uploads an image
2. The image is preprocessed (resized and normalised)
3. EfficientNet-B0 extracts visual features
4. Feature vectors are compared using cosine similarity
5. The system ranks and displays the most relevant matches

---

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

---
## Project Purpose

The system was developed to improve traditional lost and found processes, which typically rely on manual descriptions. By incorporating image recognition, the system provides a more efficient and accurate method for identifying and matching lost items.

---

## Limitations

* Performance is sensitive to lighting conditions and image quality
* Limited dataset may reduce generalisation capability
* Visually similar objects may still produce ambiguous results

---

## Future Work

* Expansion of the dataset
* Integration of mobile functionality
* Implementation of user accounts and notifications
* Model fine-tuning for improved accuracy

---

## Author

Developed as part of a final year project in Computer Science.

