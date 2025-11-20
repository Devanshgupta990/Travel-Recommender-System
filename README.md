# 🧭 Travel Place Recommender System

A powerful **AI-based travel destination recommender system** built using **Streamlit, Python, TF-IDF, and Cosine Similarity**.  
Users can enter any travel-related description, and the system recommends the **Top 5 matching destinations** with images, details, and a full information page.

---

## 🚀 Features

- 🔍 **AI-powered text‑based recommendations**
- 🧠 **TF‑IDF + Cosine Similarity** model trained on a large dataset  
- 🖼️ High‑quality images for each location  
- 🎨 Beautiful UI with glass morphism and background image  
- 📍 Detailed page with attractions, accessibility, maps link  
- ⚡ Fast and lightweight, runs locally or can be deployed on Streamlit Cloud  

---

## 📂 Project Structure

```
📁 Travel-Recommender/
│── coding.py                     # Main Streamlit app
│── Expanded_Indian_Travel_Dataset_Updated.csv
│── imageee.png                   # Background image (optional)
│── tfidf_model.joblib            # Auto-generated TF‑IDF model
│── README.md                     # Documentation
```

---

## 🏗️ How It Works

1. User enters a text description  
2. System converts text → vector using **TF-IDF**
3. Compares input with dataset using **Cosine Similarity**
4. Shows **top 5 travel place recommendations**
5. User can view **detailed information** about any place

---

## 📊 Tech Stack

- **Python**
- **Streamlit**
- **Pandas**
- **Scikit-learn**
- **Joblib**
- **TF-IDF Vectorizer**
- **Cosine Similarity**

---

## ⚙️ Installation Guide

### 1️⃣ Clone this repo
```
git clone https://github.com/yourusername/Travel-Recommender.git
```

### 2️⃣ Install dependencies
```
pip install -r requirements.txt
```

### 3️⃣ Run the project
```
streamlit run coding.py
```

---

## 📝 Example Inputs

- *“hill station, cold weather, waterfalls”*
- *“beach nightlife budget”*
- *“historical temples architecture”*

---

## 📌 Author

**Devansh Gupta**  
B.Tech Student — IIIT Bhagalpur  
Specialization: Data Analysis, Machine Learning, Python

---

## ⭐ Support

If you like this project, don’t forget to ⭐ **star the repository** on GitHub!
