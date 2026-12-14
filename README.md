# Urgent Post Detection in MOOC Forums

A machine learning project that predicts whether a post on an online-course (MOOC) forum is **urgent**, so instructors can find the posts that need a quick reply.

## Results

Final model: **Logistic Regression** with class weights, trained on selected features (course, post type, trending level, up-votes) and tuned with grid search (best: `C=0.1`, L1 penalty).

| Metric | Baseline | Optimized |
|---|---|---|
| Recall (urgent posts caught) | 0.795 | **0.796** |
| F1 | 0.487 | 0.488 |
| Precision | 0.351 | 0.352 |
| Accuracy | 0.643 | 0.644 |

**What this means:** the model catches about **80% of urgent posts**. Only about 21% of posts are urgent, so missing one is the costly mistake and recall matters most. Precision is lower: about 1 in 3 flagged posts is truly urgent. Accuracy alone is misleading on data this imbalanced, which is why the model uses `class_weight="balanced"` and grid search scores on F1.

## Comparing text encodings

Before building the final model, I compared four ways of turning post text into features, each with KNN and Random Forest (test accuracy, predicting the urgency score):

| Encoding | KNN | Random Forest |
|---|---|---|
| TF-IDF | 0.352 | 0.384 |
| Sentence embedding (all-MiniLM-L6-v2) | 0.377 | 0.370 |
| GloVe word embedding | 0.323 | 0.368 |
| Word2Vec | 0.336 | **0.402** |

## Data

- **29,604 forum posts**, 18 columns (text, sentiment, confusion and urgency scores, course, post type, up-votes, reads, ...)
- A post counts as urgent when its urgency score is 4 or higher (out of 7).
- The dataset is not included in this repository.

## Pipeline

1. Cleaned the data: renamed columns, dropped ID columns, imputed or dropped missing values
2. Added a `trending` feature from read counts (quartiles)
3. Split into training and test sets (80/20, stratified)
4. Compared text encodings (TF-IDF, sentence embeddings, GloVe, Word2Vec) with KNN and Random Forest
5. Encoded features: one-hot (course), label (post type), ordinal (trending)
6. Feature selection: variance threshold, correlation, chi-square, ANOVA F-test and mutual information
7. Trained a baseline Logistic Regression with class weights
8. Tuned it with grid search (5-fold cross-validation, scored on F1)
9. Compared the baseline and optimized models

## Files

- `elproject.ipynb`: the full notebook

## Built with

Python, pandas, scikit-learn, sentence-transformers, seaborn, matplotlib
