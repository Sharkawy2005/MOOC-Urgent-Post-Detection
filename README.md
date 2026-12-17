# Urgent Post Detection in MOOC Forums

A machine learning project that predicts whether a post on an online-course (MOOC) forum is **urgent**, so instructors can find the posts that need a quick reply.

## Results

Final model: a **class-weighted Logistic Regression pipeline** on post metadata (course, post type, trending level, up-votes), tuned with 5-fold grid search (best `C=0.1`).

Test set: 5,917 posts, of which 1,103 (about 19%) are urgent.

| Metric | Baseline (4 selected features) | Final pipeline |
|---|---|---|
| Recall (urgent posts caught) | 0.844 | **0.75** |
| Precision | 0.319 | **0.37** |
| F1 | 0.463 | **0.50** |
| Accuracy | 0.635 | **0.72** |
| ROC-AUC | – | **0.824** |
| PR-AUC | – | **0.561** |

**What this means:** the final model catches **75% of urgent posts**, and a bit more than 1 in 3 posts it flags is truly urgent. The baseline catches more urgent posts (84%) but raises many more false alarms, so the final pipeline has the better balance (higher F1, accuracy and precision). Because fewer than 1 in 5 posts are urgent, accuracy alone is misleading: the model uses `class_weight="balanced"` and is tuned on F1.

The final model uses metadata only, not the post text. Metadata alone reaches a ROC-AUC of 0.82.

## Comparing text encodings

As a separate experiment, I compared four ways of turning post text into features, each with KNN and Random Forest, predicting the urgency score (test accuracy):

| Encoding | KNN | Random Forest |
|---|---|---|
| TF-IDF (1–2 grams) | 0.307 | 0.392 |
| Sentence embedding (all-MiniLM-L6-v2) | 0.377 | 0.370 |
| GloVe word embedding | 0.323 | 0.368 |
| Word2Vec (PPMI + SVD) | 0.336 | **0.402** |

## Data

- **29,604 forum posts**, 18 columns (text, sentiment, confusion and urgency scores, course, post type, up-votes, reads, ...)
- A post counts as urgent when its urgency score is above 4 (out of 7).
- The dataset is not included in this repository.

## Pipeline

1. Cleaned the data: renamed columns, dropped ID columns, dropped or imputed missing values
2. Added a `trending` feature from read counts (quartiles) and log-transformed up-votes (skew 41.6 → 2.8)
3. Split into training and test sets (80/20, stratified)
4. Compared text encodings (TF-IDF, sentence embeddings, GloVe, Word2Vec) with KNN and Random Forest
5. Encoded features: one-hot (course), label (post type), ordinal (trending)
6. Feature selection: variance threshold, Spearman correlation, chi-square, ANOVA F-test and mutual information, combined into one ranking; cross-validation picked the top 4
7. Baseline: Logistic Regression with class weights on the 4 selected features, then grid search
8. Final: a scikit-learn pipeline on all metadata features, tuned with grid search, evaluated with precision, recall, F1, ROC-AUC and PR-AUC

## Files

- `ModelBuilding.ipynb`: the full notebook

## Built with

Python, pandas, scikit-learn, sentence-transformers, seaborn, matplotlib
