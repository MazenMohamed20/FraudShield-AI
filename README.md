<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/27-repo-fraudshield-ai.png" alt="fraudshield-ai" width="100%">
</p>

# FraudShield AI

Credit-card fraud detection: four models compared on the standard imbalanced fraud dataset, with the best one served in a Streamlit dashboard that scores uploaded transaction batches.

## The problem

Fraud is rare, so a model that calls everything legitimate is already "99.8% accurate" and useless. This project handles the imbalance explicitly, compares models on precision, recall, F1 and ROC-AUC instead of accuracy alone, and puts the chosen model behind an interface a reviewer could actually use.

## Pipeline

1. Load the credit-card transaction data (`Time`, `V1` to `V28`, `Amount`, `Class`).
2. Drop duplicate rows, then split 80/20 with stratification (`random_state=42`).
3. Scale `Time` and `Amount` with `RobustScaler`, fitted on the training split only.
4. Oversample the minority class with SMOTE on the **training split only**, so the test set stays realistic.
5. Train four models: logistic regression, decision tree, random forest, and a Keras neural network. The random forest script includes a randomized hyperparameter search.
6. Compare on the untouched test set and pick the best by F1.

## Results

Test-set metrics from `reports/model_comparison.csv`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.9915 | 0.1481 | 0.8526 | 0.2523 | 0.9626 |
| Decision tree | 0.9905 | 0.1273 | 0.8000 | 0.2197 | 0.8808 |
| **Random forest** | **0.9995** | **0.8902** | 0.7684 | **0.8249** | **0.9739** |
| Neural network | 0.9993 | 0.7957 | 0.7789 | 0.7872 | 0.9432 |

How to read it: the random forest has the best balance. The logistic regression catches more fraud (recall 0.85) but flags many legitimate transactions (precision 0.15), the usual cost of training on SMOTE-balanced data. The random forest misses about a quarter of fraud cases (recall 0.77), so it is not a replacement for human review.

Per-model metric files are in `reports/metrics/`, and plots (confusion matrices, ROC curves, comparisons) are in `reports/figures/`. The comparison table in `src/model_comparison.py` is typed in by hand from those runs rather than computed by the script.

## Dashboard

`app/app.py` is a Streamlit app: upload a CSV of transactions with the standard feature columns, and it scores every row with the random forest, shows the fraud rate, ranks the most suspicious transactions, lets you filter and sort, and exports the results as CSV.

The trained model and scaler are not stored in this repository. The app downloads `random_forest.pkl` and `robust_scaler.pkl` from the Hugging Face repository `MazenMohamed10/FraudShield-AI-Model` the first time it starts.

Screenshots of the dashboard are in `assets/`.

![FraudShield dashboard](assets/FraudShield-AI-1.png)

## Stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), TensorFlow/Keras, Plotly, Streamlit, joblib, Hugging Face Hub.

## Repository layout

```
app/app.py                 Streamlit dashboard
src/
  data_understanding.py    first look at the raw data
  eda.py                   exploratory charts (saved in images/)
  preprocessing.py         dedupe, split, scale, SMOTE
  train_logistic.py        train_decision_tree.py
  train_random_forest.py   train_neural_network.py
  feature_importance.py    model_comparison.py
  predict/predict.py       single-transaction prediction helper
reports/                   metrics, comparison table, figures
tests/                     unit tests for preprocessing and the prediction helper
images/, assets/           EDA charts and dashboard screenshots
requirements.txt
```

## Run the dashboard

```bash
git clone https://github.com/MazenMohamed20/FraudShield-AI.git
cd FraudShield-AI
pip install -r requirements.txt
streamlit run app/app.py
```

It needs an internet connection on first start to fetch the model. `requirements.txt` does not list TensorFlow, which is only needed to retrain the neural network.

## Tests

```bash
pip install pytest
pytest
```

`tests/test_preprocessing.py` covers dedupe, the feature and target split, the stratified 80/20 split, scaling fitted on the training split only, and SMOTE balancing the two classes. `tests/test_predict.py` covers the single-transaction helper: the loader returns the model, the scaler touches only `Time` and `Amount`, and a prediction comes back as a label with its probability. Both build synthetic frames and stub `joblib.load`, so they need no dataset and no model file. `.github/workflows/tests.yml` runs them on every push and on every pull request.

## Retrain from scratch

The training scripts expect the raw `creditcard.csv` (not included, it is a public Kaggle dataset) and read and write through absolute Windows paths from the author's machine (`E:\Internships\FraudShield AI ...`). Change those paths before running the `src/` scripts in order: `preprocessing.py`, then the `train_*.py` files, then `model_comparison.py`.

## Limitations

- Trained on one public, anonymised dataset (PCA features `V1` to `V28`). Real transaction data would need its own feature work.
- Recall of 0.77 for the chosen model means fraud still gets through.
- `main.py` is empty, and `src/predict/predict.py` still needs the model and scaler files on disk at the same hardcoded paths as the training scripts, so the dashboard is the supported entry point.
- Hardcoded local paths in the training scripts.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)



