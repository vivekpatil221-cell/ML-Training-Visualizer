# utils.py
from sklearn.datasets import make_classification, make_blobs

def get_dataset(name):
    if name == "Synthetic":
        X, y = make_classification(n_samples=200, n_features=2, n_classes=2, n_redundant=0, n_informative=2)
    elif name == "Blobs":
        X, y = make_blobs(n_samples=200, centers=2, random_state=42)
    else:
        raise ValueError("Dataset not supported.")
    return X, y
