# AI-Powered Sentiment Analysis Using Ensemble Learning

AI Applications — Faculty of Engineering

Dataset: /kaggle/input/imdb-dataset-of-50k-movie-reviews/IMDB Dataset.csv

## Objective
Classify English movie reviews as positive or negative with supervised machine learning.

## Data and experimental design
Original rows: 50000; cleaned unique reviews: 49576.
Removed rows: 424; conflicting normalized rows: 0.
Class counts: {'negative': 24695, 'positive': 24881}.
Training for selection: 31728; validation: 7932; held-out test: 9916.
Text cleaning preserves negation; TF-IDF uses up to 5,000 features and unigrams/bigrams. GridSearchCV places TF-IDF within each fold. Model selection uses validation only. Final models are refit on training plus validation before testing.

## Results
| Model | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 88.74% | 89.64% | 89.64% |
| Multinomial NB | 85.78% | 86.25% | 86.25% |
| Linear SVM | 88.09% | 89.18% | 89.18% |
| Tuned Linear SVM | 88.79% | 89.68% | 89.68% |
| Decision Tree | 71.91% | 74.46% | 74.26% |
| Tuned Decision Tree | 71.91% | 74.46% | 74.26% |
| Random Forest | 83.35% | 83.43% | 83.41% |
| Hard Voting | 88.74% | 89.61% | 89.61% |

Validation-selected model: **Tuned Linear SVM**. Its held-out test accuracy: **89.68%**.
Hard Voting held-out test accuracy: **89.61%**.
Hard Voting does not guarantee higher accuracy than an individual model.

![Model comparison](model_comparison.png)

![Selected model confusion matrix](confusion_matrix.png)

## Hyperparameter search
- Linear SVM: {'model__C': 0.1, 'model__loss': 'squared_hinge'}
- Decision Tree: {'model__criterion': 'gini', 'model__max_depth': 20}
- Random Forest OOB accuracy: 82.10%

## Application
The Streamlit application loads the validation-selected model and hard voting ensemble. It predicts English review sentiment and displays the measured comparison and confusion matrices.

## Limitations
The classifier is binary, not a neutral or mixed-sentiment detector. Sarcasm, word order, domain shifts and unfamiliar vocabulary can cause errors. Results are specific to this dataset and split.

## Course connection
Lecture 2: SVM and regularization parameter C; Lectures 4–5: Decision Trees, Gini impurity, entropy and tree complexity; Lecture 7: Hard Voting, Bagging and OOB evaluation.
