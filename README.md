# ML Algorithms From Scratch

Machine learning algorithms implemented from scratch using only Python and NumPy — no scikit-learn under the hood.

## Algorithms

### Supervised Learning
| Algorithm | File |
|-----------|------|
| Linear Regression | `supervised/linear_regression.py` |
| Logistic Regression | `supervised/logistic_regression.py` |
| K-Nearest Neighbors | `supervised/knn.py` |
| Decision Tree | `supervised/decision_tree.py` |

### Unsupervised Learning
| Algorithm | File |
|-----------|------|
| K-Means Clustering | `unsupervised/kmeans.py` |
| PCA | `unsupervised/pca.py` |

## Requirements

```bash
pip install numpy scikit-learn matplotlib
```

## Usage

Each file can be run directly as a script:

```bash
python supervised/linear_regression.py
python supervised/knn.py
python unsupervised/kmeans.py
```

## Project Structure

```
ML-Algorithms-From-Scratch/
├── supervised/
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── knn.py
│   └── decision_tree.py
├── unsupervised/
│   ├── kmeans.py
│   └── pca.py
└── utils/
    └── metrics.py
```

## Author

**Fatih Taşkın** — Computer Engineering Student @ Bandırma Onyedi Eylül University
