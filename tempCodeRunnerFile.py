# app.py
from .utils import get_dataset

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from visualizations.gd_linear import (
    gradient_descent,
    plot_loss_live,
    plot_decision_boundary,
    animate_decision_boundary,
    plot_3d_loss_surface
)
from ml_visualizer.utils import get_dataset

st.set_page_config(page_title="ML Training Visualizer", layout="centered")
st.title("🧠 ML Training Visualizer")

# Sidebar
st.sidebar.title("Settings")
algo = st.sidebar.selectbox("Choose Algorithm", ["Linear Regression (GD)"])
dataset = st.sidebar.selectbox("Choose Dataset", ["Synthetic", "Blobs"])
lr = st.sidebar.slider("Learning Rate", 0.001, 1.0, 0.1)
epochs = st.sidebar.slider("Epochs", 10, 100, 20)

# Initialize session state
if 'animate' not in st.session_state:
    st.session_state.animate = False

# Run & Visualize
if st.button("Run & Visualize"):
    X, y = get_dataset(dataset)
    losses, weights, bias, weight_history, bias_history = gradient_descent(X, y, lr=lr, epochs=epochs)

    # Save to session
    st.session_state.X = X
    st.session_state.y = y
    st.session_state.losses = losses
    st.session_state.final_weights = weights
    st.session_state.final_bias = bias
    st.session_state.weight_history = weight_history
    st.session_state.bias_history = bias_history

    st.write("### 🧪 Training Dataset")
    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='k')
    st.pyplot(fig)

# Controls
col1, col2 = st.columns([1, 1])
with col1:
    if st.button("▶️ Play"):
        st.session_state.animate = True
with col2:
    if st.button("⏸ Pause"):
        st.session_state.animate = False

# Animations
if st.session_state.animate and 'losses' in st.session_state:
    st.write("### 📉 Live Loss Animation")
    plot_loss_live(st.session_state.losses)

    st.write("### 🧭 Live Decision Boundary Animation")
    animate_decision_boundary(
        st.session_state.X,
        st.session_state.y,
        st.session_state.weight_history,
        st.session_state.bias_history
    )

    st.session_state.animate = False

# Always show final decision
if 'final_weights' in st.session_state:
    st.write("### 📌 Final Decision Boundary")
    plot_decision_boundary(
        st.session_state.X,
        st.session_state.y,
        st.session_state.final_weights,
        st.session_state.final_bias
    )

    st.write("### 📊 3D Loss Surface")
    plot_3d_loss_surface(
        st.session_state.weight_history,
        st.session_state.bias_history,
        st.session_state.losses
    )

    # Show optional educational GIF




# ✅ From URL (no file needed)
st.image("https://egallic.fr/Enseignement/ML/ECB/book/figs/coordinate_descent/coordinate_descent_contour_3D.gif",
         caption="Gradient Descent Animation", use_container_width=True)


