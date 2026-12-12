# Cross-Domain Sentiment Analysis (Rotten Tomatoes vs. IMDb)

A Big Data project investigating how well a fine-tuned DistilBERT model transfers sentiment knowledge between professional critic reviews (Rotten Tomatoes) and user-generated reviews (IMDb).

## Research Questions & Key Findings

**Q1: RT ➔ IMDb (Primary)**
*How many Rotten Tomatoes examples are needed for BERT to surpass 80% accuracy on held-out IMDb data?*
* **Result:** The 80% threshold is already crossed at the smallest subset tested (**10K examples = 82.86% accuracy**). Returns diminish significantly after 50K, with 200K examples only yielding 85.83%.
* **Baselines:** TF-IDF + Logistic Regression actually performs slightly better than BERT here (85.0%), showing that simple models are highly competitive when transferring from critic to user domains.

**Q2: IMDb ➔ RT (Secondary)**
*How does the model degrade when trained on smaller IMDb data and tested on RT, and what does this reveal?*
* **Result:** Trained on 40K IMDb reviews and tested on 480K RT reviews, accuracy drops to **78.26%**. 
* **Insight:** The asymmetry (85.8% RT➔IMDb vs 78.2% IMDb➔RT) highlights a fundamental linguistic difference: professional critics write descriptively (evaluating the movie), while users write personally (evaluating their experience).

## Repository Contents

* `Research_Question_1.ipynb` — The core notebook. Handles data processing, baselines, BERT fine-tuning across increasing data sizes, and cross-domain evaluation.
* `Research_Question_1.pdf` — Detailed write-up and results for the primary question.
* `Research_Question_2.pdf` — Detailed write-up and results for the reverse-transfer question.
* `datasets_download_links.txt` — Links to the IMDb and Rotten Tomatoes datasets.

## Setup & Requirements

To run the notebook, you will need:
* Python 3.12+
* `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
* `tensorflow==2.16.2` 
* `transformers`

**Data placement:** Download the datasets and place `IMDB Dataset.csv` and `rot_reviews.csv` in the same directory as the notebook.

**Platform Note:** The notebook was run on an Apple M1 Pro. It uses `tf.keras.optimizers.legacy.Adam`. If running on Linux/Windows, change this to `tf.keras.optimizers.Adam`.