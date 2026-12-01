# Machine Learning Notebooks

A collection of hands-on Jupyter notebooks covering core machine learning algorithms with scikit-learn: classification, ensemble methods, and clustering.

## Notebooks

| Notebook | Topics | Dataset |
|---|---|---|
| `S5_Machine_Learning.ipynb` | K-Nearest Neighbors (with GridSearchCV), Support Vector Machines (linear kernel + decision boundary) | Synthetic (`make_classification`), Wine |
| `S7_Machine_Learning.ipynb` | Bagging (Decision Tree, KNN), Boosting (AdaBoost, Gradient Boosting, XGBoost) | Iris, synthetic, Breast Cancer |
| `S8_Machine_Learning.ipynb` | K-Means and DBSCAN clustering, outlier detection | Synthetic (`make_blobs`) |
| `k-means.ipynb` | Customer segmentation with K-Means (elbow method) and DBSCAN | Mall Customers |

## Highlights

- **KNN:** best `k = 3` found via 5-fold grid search, ~96% test accuracy.
- **SVM:** linear kernel with decision boundary visualization on a binary Wine subset.
- **Bagging:** Decision Tree ensemble on Iris, KNN ensemble with accuracy vs. number of estimators.
- **Boosting:** AdaBoost, Gradient Boosting, and XGBoost compared on Breast Cancer (~95-96% accuracy) with confusion matrices.
- **Clustering:** K-Means (k=3 on blobs, k=5 on Mall Customers) and DBSCAN with noise/outlier detection.

## Tech Stack

Python, NumPy, pandas, scikit-learn, XGBoost, Matplotlib, Seaborn

## Getting Started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install numpy pandas scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook
```

> `k-means.ipynb` expects `Mall_Customers.csv` in the same folder (the dataset is available on Kaggle).

## License

MIT
