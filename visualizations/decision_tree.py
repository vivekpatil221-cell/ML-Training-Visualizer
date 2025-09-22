# visualizations/decision_tree.py
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ----------------- Train Decision Tree -----------------
def train_decision_tree(X, y, max_depth=None):
    """
    Train a Decision Tree classifier.
    """
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf.fit(X, y)
    return clf

# ----------------- Plot Tree Structure -----------------
def plot_decision_tree(clf):
    """
    Plot the tree structure using matplotlib.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    plot_tree(
        clf,
        filled=True,
        feature_names=['Feature 1', 'Feature 2'],
        class_names=['Class 0', 'Class 1']
    )
    ax.set_title("Decision Tree Visualization")
    st.pyplot(fig)

# ----------------- Decision Boundary Plot -----------------
def plot_tree_decision_boundary(clf, X, y):
    """
    Plot the decision boundary for a 2D dataset.
    """
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots()
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    ax.scatter(X[:,0], X[:,1], c=y, cmap='viridis', edgecolors='k')
    ax.set_title("Decision Tree Decision Boundary")
    st.pyplot(fig)
