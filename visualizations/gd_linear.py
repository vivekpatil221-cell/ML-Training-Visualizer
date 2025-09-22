import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import time

# ----------------- Gradient Descent -----------------
def gradient_descent(X, y, lr=0.1, epochs=20):
    n_samples, n_features = X.shape
    weights = np.random.randn(n_features)
    bias = 0
    losses = []
    weight_history = []
    bias_history = []

    for epoch in range(epochs):
        y_pred = np.dot(X, weights) + bias
        error = y_pred - y
        loss = np.mean(error ** 2)
        losses.append(loss)

        grad_w = (2 / n_samples) * np.dot(X.T, error)
        grad_b = (2 / n_samples) * np.sum(error)

        weights -= lr * grad_w
        bias -= lr * grad_b

        weight_history.append(weights.copy())
        bias_history.append(bias)

    return losses, weights, bias, weight_history, bias_history

# ----------------- Live Loss Plot -----------------
def plot_loss_live(losses):
    chart_placeholder = st.empty()
    text_placeholder = st.empty()
    progress_bar = st.progress(0)
    fig, ax = plt.subplots()

    for i in range(len(losses)):
        ax.clear()
        ax.plot(range(i + 1), losses[:i + 1], marker='o', color='blue')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Live Loss Over Time")
        chart_placeholder.pyplot(fig)

        text_placeholder.markdown(f"**Epoch {i+1} → Loss: `{losses[i]:.4f}`**")
        progress_bar.progress(int((i + 1) / len(losses) * 100))
        time.sleep(0.3)

    st.success(f"✅ Training complete! Final Loss: `{losses[-1]:.4f}`")

# ----------------- 2D Decision Boundary -----------------
def plot_decision_boundary(X, y, weights, bias):
    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='k')
    x_vals = np.array(ax.get_xlim())
    y_vals = -(weights[0] * x_vals + bias) / (weights[1] + 1e-6)
    ax.plot(x_vals, y_vals, '--', color='red', label="Decision Boundary")
    ax.set_title("Decision Boundary after Training")
    ax.legend()
    st.pyplot(fig)

def animate_decision_boundary(X, y, weight_history, bias_history):
    placeholder = st.empty()
    fig, ax = plt.subplots()
    for w, b in zip(weight_history, bias_history):
        ax.clear()
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='k')
        x_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
        y_vals = -(w[0] * x_vals + b) / (w[1] + 1e-6)
        ax.plot(x_vals, y_vals, 'r--')
        ax.set_title("Training Decision Boundary")
        placeholder.pyplot(fig)
        time.sleep(0.2)

# ----------------- 3D Animated Loss Surface -----------------
def plot_3d_loss_surface_animated(weight_history, bias_history, loss_history):
    weight_history = np.array(weight_history)
    bias_history = np.array(bias_history)
    loss_history = np.array(loss_history)

    # Create grid for surface
    w0_grid = np.linspace(weight_history[:,0].min()-1, weight_history[:,0].max()+1, 30)
    b_grid = np.linspace(bias_history.min()-1, bias_history.max()+1, 30)
    W0, B = np.meshgrid(w0_grid, b_grid)
    L = (W0 - weight_history[-1,0])**2 + (B - bias_history[-1])**2 + loss_history[-1]

    fig = go.Figure()

    # Static surface
    fig.add_trace(go.Surface(
        x=W0, y=B, z=L,
        opacity=0.6,
        colorscale='Viridis',
        name='Loss Surface'
    ))

    # Gradient path scatter
    scatter = go.Scatter3d(
        x=[], y=[], z=[],
        mode='lines+markers',
        marker=dict(size=4, color='red'),
        line=dict(color='blue', width=4),
        name='Gradient Path'
    )
    fig.add_trace(scatter)

    fig.update_layout(
        scene=dict(
            xaxis_title='Weight w',
            yaxis_title='Bias b',
            zaxis_title='Loss'
        ),
        width=800,
        height=600,
        title='3D Loss Surface - Gradient Descent'
    )

    # Single placeholder
    chart_placeholder = st.empty()

    # Animate gradient path in-place
    for i in range(len(weight_history)):
        scatter.x = weight_history[:i+1, 0]
        scatter.y = bias_history[:i+1]
        scatter.z = loss_history[:i+1]

        chart_placeholder.plotly_chart(fig, use_container_width=True)
        time.sleep(0.2)

    st.success(f"✅ Gradient Descent Complete! Final Loss: {loss_history[-1]:.4f}")
