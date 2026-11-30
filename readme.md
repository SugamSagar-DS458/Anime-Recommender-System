# 🎌 AniMatch — Content-Based Anime Recommender System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.1.1-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2.0-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

**AniMatch** is an end-to-end content-based anime recommendation engine and interactive web dashboard built with **Python**, **Scikit-Learn**, **Plotly**, and **Streamlit**. Given an anime title you enjoy, it computes TF-IDF cosine similarity across genres and release formats—optionally blended with community ratings and normalized popularity—to surface tailored recommendations.

---

## ✨ Key Features

- **🎯 Hybrid-Weighted Content Filtering:** Combines TF-IDF vectorization (`linear_kernel` cosine similarity) on anime `genre` and `type` features with customizable ranking weights for **Genre Similarity**, **User Rating**, and **Log-Scaled Popularity**.
- **🎨 Modern Dark-Mode UI:** Custom glassmorphic card grid displaying match percentage bars, genre badges, episode counts, ratings, and community member counts.
- **🔍 Smart Filtering:** Filter recommendations by release format (`TV`, `Movie`, `OVA`, `Special`, `ONA`, `Music`), minimum rating threshold, and number of returned results.
- **📊 Interactive EDA Dashboard:** Built-in exploratory data analysis tab featuring interactive Plotly charts for rating distributions, format breakdowns, rating vs. $\log_{10}(\text{members})$ scatter plots, and top 15 genres.
- **🏆 Top Charts Explorer:** Filter out obscure titles via a minimum-member threshold to view the highest-rated and most popular anime in the catalog.

---

## 📂 Repository Structure

```text
├── anime_2.csv                       # Dataset containing 12,294 anime titles & metadata
├── content_based_recommender_system.ipynb  # Jupyter Notebook for EDA, skewness analysis & prototyping
├── content_recommender_system.py     # Main Streamlit web application
├── requirements.txt                  # Python dependencies for local & cloud deployment
└── README.md                         # Project documentation
```

*(Note: Ensure the dataset filename referenced in `content_recommender_system.py` matches `anime_2.csv` or `anime.csv` in your root directory, or upload the CSV directly via the app's sidebar uploader.)*

---

## 📊 Dataset & Exploratory Data Analysis (EDA)

The dataset comprises **12,294 anime entries** across **7 features**: `anime_id`, `name`, `genre`, `type`, `episodes`, `rating`, and `members`.

### Key Findings from `content_based_recommender_system.ipynb`:
- **Missing Value Handling:** Handled null entries in `genre` (62), `type` (25), and `rating` (230) via median/placeholder imputation, and decoded HTML entities in titles (e.g., `Gintama&#039;` $\rightarrow$ `Gintama'`).
- **Skewness & Log Transformation:**
  - `rating` shows a slight negative skew ($-0.54$) with a mean of **6.47**.
  - `members` is heavily right-skewed ($6.68$). Applying a $\log_{10}(\text{members} + 1)$ transformation normalizes the distribution for balanced popularity scoring.

---

## 🧠 How the Recommendation Engine Works

1. **Feature Engineering ("Content Soup"):** Multi-word genres and formats are tokenized cleanly (e.g., `Slice of Life` $\rightarrow$ `Slice_of_Life`, `type_TV`) so multi-word tags are treated as single tokens during vectorization.
2. **TF-IDF Vectorization:** `TfidfVectorizer` converts the text soup into a sparse term-frequency inverse-document-frequency matrix.
3. **Cosine Similarity & Weighted Scoring:** Pairwise similarity is computed via `linear_kernel`. In the Streamlit app, users can dynamically tune the final ranking formula:

$$\text{Final Score} = w_{\text{sim}} \cdot \text{Similarity} + w_{\text{rating}} \cdot \text{Rating}_{\text{norm}} + w_{\text{pop}} \cdot \log_{10}(\text{Members})_{\text{norm}}$$

---

## 🚀 Getting Started Locally

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
cd <YOUR_REPO_NAME>
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit App
```bash
streamlit run content_recommender_system.py
```
The application will open automatically in your browser at `http://localhost:8501`.

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push `content_recommender_system.py`, `anime_2.csv` (renamed to `anime.csv` or updated in `DATA_PATH`), and `requirements.txt` to your GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository and branch (`main`), and set **Main file path** to `content_recommender_system.py`.
4. Click **Deploy!**

#[My Live App- AniMatch](https://anime-recommender-system-sugamsagar-ds458.streamlit.app/)
---

## 🛠️ Tech Stack

- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `linear_kernel` / `cosine_similarity`)
- **Visualization:** Plotly Express, Matplotlib, Seaborn
- **Frontend / Web Framework:** Streamlit (with custom HTML/CSS styling)
