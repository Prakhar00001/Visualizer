import streamlit as st
import torch

from src.visualizer.models import build_model
from src.visualizer.training import run_experiment
from src.visualizer.visualizations import make_sankey, make_gradient_heatmap, make_activation_distribution, make_loss_landscape

st.set_page_config(page_title="Neural Network Gradient Flow Visualizer", layout="wide")

st.title("Neural Network Gradient Flow Visualizer")
st.markdown("Explore gradient flow, activation distributions, and loss landscapes across modern neural network architectures.")

with st.sidebar:
    st.header("Configuration")
    architecture = st.selectbox("Architecture", ["MLP", "CNN", "LSTM", "Transformer", "ResNet"])
    hidden_size = st.slider("Hidden size", 16, 128, 32)
    num_layers = st.slider("Number of layers", 1, 4, 2)
    dropout = st.slider("Dropout", 0.0, 0.4, 0.1, 0.05)
    learning_rate = st.slider("Learning rate", 0.0001, 0.1, 0.01, 0.001)
    batch_size = st.slider("Batch size", 2, 32, 8)
    steps = st.slider("Landscape steps", 5, 13, 7)
    run_button = st.button("Run experiment")

if run_button:
    model = build_model(architecture=architecture, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    experiment = run_experiment(model, architecture, learning_rate=learning_rate, batch_size=batch_size)
    summary = experiment["summary"]

    col1, col2, col3 = st.columns([1.2, 1, 1])
    with col1:
        st.metric("Architecture", architecture)
        st.metric("Loss", f"{experiment['loss']:.4f}")
        st.metric("Learning rate", f"{learning_rate:.4f}")
    with col2:
        st.metric("Hidden size", hidden_size)
        st.metric("Layers", num_layers)
        st.metric("Batch size", batch_size)
    with col3:
        st.metric("Dropout", f"{dropout:.2f}")
        st.metric("Gradient summary points", len(summary))
        st.metric("Landscape steps", steps)

    st.subheader("Forward / Backward Propagation Graph")
    st.plotly_chart(make_sankey(summary), use_container_width=True)

    st.subheader("Gradient Magnitude Heatmap")
    st.plotly_chart(make_gradient_heatmap(summary), use_container_width=True)

    st.subheader("Activation Distribution")
    st.plotly_chart(make_activation_distribution(summary), use_container_width=True)

    st.subheader("3D Loss Landscape")
    st.plotly_chart(make_loss_landscape(model, experiment["x"], experiment["y"], steps=steps), use_container_width=True)
else:
    st.info("Adjust the settings in the sidebar and click Run experiment to visualize gradient flow.")
