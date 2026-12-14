# Urgent Post Detection in MOOC Forums

A machine learning model that predicts whether a post on an online-course (MOOC) forum is **urgent**, so instructors can find the posts that need a quick reply.

## Results

Final model: **Logistic Regression on TF-IDF features**, tuned with grid search.

| Metric | Score |
|---|---|
| Recall (urgent posts caught) | **0.796** |
| F1 | 0.488 |
| Precision | 0.352 |
| Accuracy | 0.644 |

**What this means:** the model catches about **80% of urgent posts**. For this task, missing an urgent post is the costly mistake, so recall matters most. Precision is lower: about 1 in 3 flagged posts is truly urgent. Accuracy alone is misleading here because urgent posts are a minority of the data.

## Data

- **29,604 forum posts**, 18 columns
- The dataset is not included in this repository.

## Pipeline

1. Handled missing values
2. Split into training and test sets
3. Compared text encodings and chose TF-IDF
4. Feature selection
5. Trained a baseline model
6. Tuned hyperparameters with grid search
7. Compared the baseline and optimized models

## Files

- `elproject.ipynb`: the full notebook

## Built with

Python, pandas, scikit-learn
