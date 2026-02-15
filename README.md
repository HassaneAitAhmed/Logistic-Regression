# Logistic Regression (From Scratch)

A small NumPy-based logistic regression project trained and evaluated on the scikit-learn Breast Cancer dataset.

## Project Structure

- `reg.py`: custom logistic regression implementation (gradient descent + L2 regularization)
- `train.py`: dataset loading, train/test split, feature normalization, training, and threshold search

## Requirements

Install dependencies:

```bash
pip install numpy scikit-learn
```

## Run

```bash
python train.py
```

Example output:

```text
Best threshold: 0.45
Best accuracy : 0.97
```

(Exact numbers may vary slightly by environment.)

## How It Works

1. Loads `sklearn.datasets.load_breast_cancer()`.
2. Splits data into train/test sets (`test_size=0.2`, `random_state=1000`).
3. Normalizes features using train-set mean and standard deviation.
4. Trains the custom `logisiticregression` model.
5. Scans thresholds from `0.10` to `0.89` (step `0.01`) to find best test accuracy.

## Notes

- The class and method names in the current code are spelled as:
  - `logisiticregression`
  - `sigmod`
  - `predection`
- Despite naming typos, training and inference run as expected.

## Potential Improvements

- Rename identifiers for clarity (`sigmoid`, `prediction`, `logistic_regression`).
- Track and print training loss over iterations.
- Add precision/recall/F1 and confusion matrix reporting.
- Add tests for core methods (`fit`, `predict_proba`, thresholding).
