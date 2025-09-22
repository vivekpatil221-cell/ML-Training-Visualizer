# app.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from utils import get_dataset

# Gradient Descent imports
from visualizations.gd_linear import (
    gradient_descent,
    plot_loss_live,
    plot_decision_boundary,
    animate_decision_boundary,
    plot_3d_loss_surface_animated
)

# Decision Tree imports
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ----------------- Page Config -----------------
st.set_page_config(page_title="ML Training Visualizer", layout="centered")
st.title("🧠 ML Training Visualizer")

# ----------------- Sidebar -----------------
st.sidebar.title("Settings")
algo = st.sidebar.selectbox("Choose Algorithm", ["Linear Regression (GD)", "Decision Tree"])
dataset_name = st.sidebar.selectbox("Choose Dataset", ["Synthetic", "Blobs"])
lr = st.sidebar.slider("Learning Rate", 0.001, 1.0, 0.1)
epochs = st.sidebar.slider("Epochs", 10, 100, 20)
max_depth = st.sidebar.slider("Decision Tree Max Depth", 1, 10, 3)

# ----------------- Session State -----------------
if 'animate' not in st.session_state:
    st.session_state.animate = False

# ----------------- Run & Visualize -----------------
if st.button("Run & Visualize"):

    # Load dataset
    X, y = get_dataset(dataset_name)

    st.write("### 🧪 Training Dataset")
    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='k')
    st.pyplot(fig)

    # ----------------- Gradient Descent -----------------
    if algo == "Linear Regression (GD)":
        losses, weights, bias, weight_history, bias_history = gradient_descent(
            X, y, lr=lr, epochs=epochs
        )

        st.session_state.X = X
        st.session_state.y = y
        st.session_state.losses = losses
        st.session_state.final_weights = weights
        st.session_state.final_bias = bias
        st.session_state.weight_history = weight_history
        st.session_state.bias_history = bias_history

        st.write("### 📉 Live Loss Animation")
        plot_loss_live(losses)

        st.write("### 🧭 Live Decision Boundary Animation")
        animate_decision_boundary(X, y, weight_history, bias_history)

        st.write("### 📊 3D Loss Surface Animation")
        plot_3d_loss_surface_animated(weight_history, bias_history, losses)

        st.write("### 📌 Final Decision Boundary")
        plot_decision_boundary(X, y, weights, bias)

    # ----------------- Decision Tree -----------------
    elif algo == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        clf.fit(X, y)

        # 2D Decision Boundary
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                             np.linspace(y_min, y_max, 200))
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

        fig, ax = plt.subplots()
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='k')
        ax.set_title("Decision Tree Decision Boundary")
        st.pyplot(fig)

        # Tree structure
        st.write("### Decision Tree Structure")
        fig, ax = plt.subplots(figsize=(12, 6))
        plot_tree(clf, filled=True, feature_names=['x1', 'x2'], class_names=['0','1'], ax=ax)
        st.pyplot(fig)

# ----------------- Play / Pause Controls -----------------
col1, col2 = st.columns([1, 1])
with col1:
    if st.button("▶️ Play"):
        st.session_state.animate = True
with col2:
    if st.button("⏸ Pause"):
        st.session_state.animate = False

# ----------------- Educational GIF -----------------
st.image(
    "https://egallic.fr/Enseignement/ML/ECB/book/figs/coordinate_descent/coordinate_descent_contour_3D.gif",
    caption="Gradient Descent Animation",
    use_container_width=True
)
