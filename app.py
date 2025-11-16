# mnist_cnn_app.py
# Exam-ready implementation of Task 1: CNN Classification on MNIST
# Includes parts: a) Data loading/exploration, b) Preprocessing, c) Model building,
# d) Training & evaluation, e) Visualization, and a Streamlit UI.
# Author: (your name)
# Run: streamlit run mnist_cnn_app.py

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import io
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Try to import TensorFlow and Keras components. If unavailable, the app will
# still start but TF-dependent functionality (model build/train) will be
# disabled and a clear message will be shown in the UI.
try:
    import tensorflow as tf
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except Exception:
    tf = None
    TF_AVAILABLE = False

# ---------------------------
# Streamlit page config
# ---------------------------
st.set_page_config(page_title="MNIST CNN - Exam Task", layout="wide")
st.title("MNIST CNN — Complete Workflow (Exam version)")
st.markdown("Load → Preprocess → Build CNN → Train → Evaluate → Visualize\n\n"
            "Use the side panel to control actions and parameters.")

# ---------------------------
# Sidebar controls
# ---------------------------
st.sidebar.header("Controls")
run_part_a = st.sidebar.button("Run: Part (a) Data load & exploration")
do_preprocess = st.sidebar.button("Run: Part (b) Preprocessing")
build_model_btn = st.sidebar.button("Run: Part (c) Build model")
train_model_btn = st.sidebar.button("Run: Part (d) Train & Evaluate")
show_visuals = st.sidebar.button("Run: Part (e) Sample predictions")

# If TensorFlow is not available, disable TF-dependent operations and show
# a message explaining how to enable full functionality.
if not TF_AVAILABLE:
    st.sidebar.error("TensorFlow import failed — model training/building disabled.")
    st.sidebar.markdown("To enable: create a Python 3.11 (or supported) venv and install `tensorflow`.")
    # override action flags so clicking won't attempt TF operations
    run_part_a = False
    do_preprocess = False
    build_model_btn = False
    train_model_btn = False
    show_visuals = False

# Training params
st.sidebar.subheader("Training params")
EPOCHS = st.sidebar.slider("Epochs", min_value=5, max_value=20, value=8, step=1)
BATCH_SIZE = st.sidebar.selectbox("Batch size", [32, 64, 128], index=1)
LEARNING_RATE = st.sidebar.number_input("Learning rate", value=0.001, format="%.5f")
VALIDATION_SPLIT = st.sidebar.slider("Validation split", 0.0, 0.4, 0.1, 0.05)

# Placeholders for objects across runs
if "data_loaded" not in st.session_state:
    st.session_state["data_loaded"] = False
if "X_train" not in st.session_state:
    st.session_state["X_train"] = None
if "y_train" not in st.session_state:
    st.session_state["y_train"] = None
if "X_test" not in st.session_state:
    st.session_state["X_test"] = None
if "y_test" not in st.session_state:
    st.session_state["y_test"] = None
if "model" not in st.session_state:
    st.session_state["model"] = None
if "history" not in st.session_state:
    st.session_state["history"] = None
if "y_pred" not in st.session_state:
    st.session_state["y_pred"] = None

# ---------------------------
# --- part a) Data Loading & Basic Exploration (4 Marks) ---
# 1. Load the MNIST dataset (train and test sets).
# 2. Display the shapes of X_train, y_train, X_test, y_test.
# 3. Show the distribution of classes using value_counts on y_train.
# 4. Output: Balanced or Imbalanced (only output)
# ---------------------------
def run_part_a_logic():
    # Load from Keras
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    st.session_state["X_train_raw"] = X_train.copy()
    st.session_state["y_train_raw"] = y_train.copy()
    st.session_state["X_test_raw"] = X_test.copy()
    st.session_state["y_test_raw"] = y_test.copy()
    st.session_state["data_loaded"] = True

    # Show shapes
    st.subheader("Part (a) — Data Loading & Basic Exploration")
    st.write("Shapes:")
    st.write(f"X_train shape: {X_train.shape}")
    st.write(f"y_train shape: {y_train.shape}")
    st.write(f"X_test shape: {X_test.shape}")
    st.write(f"y_test shape: {y_test.shape}")

    # Class distribution using pandas value_counts
    y_train_series = pd.Series(y_train)
    st.write("Class distribution (y_train):")
    vc = y_train_series.value_counts().sort_index()
    st.dataframe(vc.rename("count").to_frame())

    # Determine balance — output only
    counts = vc.values
    # Simple threshold: difference between max and min counts
    if counts.max() - counts.min() < 500:
        st.write("Dataset is: **Balanced**")
        st.session_state["balance"] = "Balanced"
    else:
        st.write("Dataset is: **Imbalanced**")
        st.session_state["balance"] = "Imbalanced"

# ---------------------------
# --- part b) Preprocessing & Train/Test Preparation (2 Marks) ---
# 1. Normalize image pixel values to 0–1.
# 2. Reshape images to (28,28,1).
# ---------------------------
def preprocessing_logic():
    st.subheader("Part (b) — Preprocessing & Train/Test Preparation")
    if not st.session_state.get("data_loaded", False):
        st.warning("Please run Part (a) first (Load data).")
        return

    X_train = st.session_state["X_train_raw"]
    X_test = st.session_state["X_test_raw"]
    y_train = st.session_state["y_train_raw"]
    y_test = st.session_state["y_test_raw"]

    # Normalize
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    # Reshape to (28,28,1)
    X_train = X_train.reshape((-1, 28, 28, 1))
    X_test = X_test.reshape((-1, 28, 28, 1))

    # Keep labels as integers (use sparse loss) OR one-hot encode if desired
    # Here we'll keep integer labels and use sparse_categorical_crossentropy.
    st.session_state["X_train"] = X_train
    st.session_state["X_test"] = X_test
    st.session_state["y_train"] = y_train
    st.session_state["y_test"] = y_test

    st.write("Preprocessing complete:")
    st.write(f"X_train shape after reshape & norm: {X_train.shape}")
    st.write(f"X_test shape after reshape & norm: {X_test.shape}")
    st.write("Pixel range example: min/max from X_train:", float(X_train.min()), float(X_train.max()))

# ---------------------------
# --- part c) CNN Model Building (3 Marks) ---
# 1. Build Sequential CNN with Conv2D, MaxPooling2D, Flatten, Dense(ReLU), Dense(softmax 10)
# 2. Compile with suitable multiclass loss, optimizer, accuracy metric.
# 3. Display model summary.
# ---------------------------
def build_model_logic():
    st.subheader("Part (c) — CNN Model Building")
    if st.session_state.get("X_train") is None:
        st.warning("Please run Part (b) Preprocessing first.")
        return

    input_shape = st.session_state["X_train"].shape[1:]  # (28,28,1)
    model = Sequential(name="MNIST_CNN")
    # Conv + Pool
    model.add(Conv2D(32, (3, 3), activation="relu", input_shape=input_shape, padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    # Second block
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    # Optional dropout
    model.add(Dropout(0.25))
    # Flatten + Dense
    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))
    # Output
    model.add(Dense(10, activation="softmax"))

    # Compile
    opt = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    st.session_state["model"] = model

    st.write("Model built and compiled.")
    # Show summary
    buf = io.StringIO()
    model.summary(print_fn=lambda x: buf.write(x + "\n"))
    summary_str = buf.getvalue()
    st.text(summary_str)

# ---------------------------
# Helper: Plot training curves
# ---------------------------
def plot_training_history(history):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    # Accuracy
    axs[0].plot(history.history["accuracy"], label="train_acc")
    if "val_accuracy" in history.history:
        axs[0].plot(history.history["val_accuracy"], label="val_acc")
    axs[0].set_title("Accuracy")
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("Accuracy")
    axs[0].legend()
    # Loss
    axs[1].plot(history.history["loss"], label="train_loss")
    if "val_loss" in history.history:
        axs[1].plot(history.history["val_loss"], label="val_loss")
    axs[1].set_title("Loss")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Loss")
    axs[1].legend()
    st.pyplot(fig)

# ---------------------------
# Helper: Plot confusion matrix
# ---------------------------
def plot_confusion_matrix(cm, classes):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)

# ---------------------------
# --- part d) Model Training & Evaluation (5 Marks) ---
# 1. Train for EPOCHS and store history.
# 2. Report test accuracy.
# 3. Generate confusion matrix.
# 4. Plot training & validation loss/accuracy curves.
# 5. Decide overfitting/underfitting/performing well (simple judgement).
# ---------------------------
def train_and_evaluate():
    st.subheader("Part (d) — Model Training & Evaluation")
    # checks
    if st.session_state.get("model") is None:
        st.warning("Please build the model first (Part c).")
        return
    if st.session_state.get("X_train") is None:
        st.warning("Please run preprocessing first (Part b).")
        return

    X_train = st.session_state["X_train"]
    y_train = st.session_state["y_train"]
    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]
    model = st.session_state["model"]

    # Train
    st.write(f"Training model for {EPOCHS} epochs, batch_size={BATCH_SIZE} ...")
    with st.spinner("Training in progress — this may take a few minutes depending on your machine"):
        history = model.fit(
            X_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,
            verbose=1
        )
    st.session_state["history"] = history

    # Evaluate on test set
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    st.write(f"Test loss: {test_loss:.4f}")
    st.write(f"Test accuracy: {test_acc:.4f}")

    # Predictions and confusion matrix
    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)
    st.session_state["y_pred"] = y_pred

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, classes=[str(i) for i in range(10)])

    # Classification report
    st.write("Classification report:")
    cr = classification_report(y_test, y_pred, output_dict=True)
    cr_df = pd.DataFrame(cr).transpose()
    st.dataframe(cr_df)

    # Training curves
    plot_training_history(history)

    # Simple judgement on fit:
    # If val_loss >> train_loss or val_acc much lower => overfitting
    judgement = "Unable to decide"
    if "val_loss" in history.history:
        train_loss_final = history.history["loss"][-1]
        val_loss_final = history.history["val_loss"][-1]
        train_acc_final = history.history["accuracy"][-1]
        val_acc_final = history.history["val_accuracy"][-1]
        # heuristics
        if val_loss_final > train_loss_final * 1.2 and val_acc_final + 0.03 < train_acc_final:
            judgement = "Model shows signs of OVERFITTING"
        elif val_loss_final < train_loss_final and val_acc_final > train_acc_final:
            judgement = "Model may be UNDERFITTING (validation better than train) - unusual"
        else:
            judgement = "Model is performing reasonably well (no strong over/underfitting detected)"
    else:
        judgement = "No validation split used — can't judge overfitting/underfitting reliably."

    st.write("Fit assessment:", judgement)

# ---------------------------
# --- part e) Visualization Task (1 Mark) ---
# Display a 3x3 grid of test images along with predicted labels.
# ---------------------------
def show_sample_predictions():
    st.subheader("Part (e) — Sample predictions (3×3 grid)")
    if st.session_state.get("X_test") is None:
        st.warning("Run preprocessing & training first.")
        return
    if st.session_state.get("y_pred") is None:
        st.warning("Run training to generate predictions first.")
        return

    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]
    y_pred = st.session_state["y_pred"]

    # Pick 9 random indices
    rng = np.random.default_rng(seed=42)
    idxs = rng.choice(len(X_test), size=9, replace=False)

    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    axes = axes.flatten()
    for ax, idx in zip(axes, idxs):
        img = X_test[idx].reshape(28, 28)
        ax.imshow(img, cmap="gray")
        ax.axis("off")
        ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred[idx]}")
    st.pyplot(fig)

# ---------------------------
# Main: respond to button clicks
# ---------------------------
if run_part_a:
    run_part_a_logic()

if do_preprocess:
    preprocessing_logic()

if build_model_btn:
    build_model_logic()

if train_model_btn:
    train_and_evaluate()

if show_visuals:
    show_sample_predictions()

# Also allow running steps sequentially with small UI buttons for convenience
st.markdown("---")
st.write("Quick run (recommended sequence):")
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("1) Load data (a)"):
        run_part_a_logic()
with col2:
    if st.button("2) Preprocess (b)"):
        preprocessing_logic()
with col3:
    if st.button("3) Build model (c)"):
        build_model_logic()
with col4:
    if st.button("4) Train & Eval (d)"):
        train_and_evaluate()

st.write("5) Show sample predictions (e)")
if st.button("Show 3x3 predictions"):
    show_sample_predictions()

# Footer: tips & how to run locally
st.markdown("---")
st.markdown(
    """
**Notes / Tips**
- To run locally: `streamlit run mnist_cnn_app.py`
- If GPU is available (TensorFlow configured), training will be faster.
- This uses `sparse_categorical_crossentropy` and keeps labels as integers (no one-hot).
- Modify architecture or hyperparameters in the sidebar for experiments.
"""
)
