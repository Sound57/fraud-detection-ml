print("App is starting...")
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gradio as gr
import numpy as np
import joblib  # ← FIX #1: was missing, caused NameError on scaler load

from src.predict import predict_transaction

# Load scaler once at startup
scaler = joblib.load("model/amount_scaler.pkl")


def predict_ui(threshold, *inputs):
    """Receives threshold + 29 feature values from Gradio, returns label + summary."""
    # FIX #2: Cast everything to Python float (handles None, numpy.float64, etc.)
    clean_inputs = []
    for x in inputs:
        try:
            clean_inputs.append(float(x) if x is not None else 0.0)
        except (TypeError, ValueError):
            clean_inputs.append(0.0)

    if len(clean_inputs) != 29:
        return (
            {"FRAUD": 0.0, "SAFE": 1.0},
            f"❌ Error: Expected 29 features, got {len(clean_inputs)}"
        )

    result = predict_transaction(clean_inputs, threshold)

    return (
        {
            "FRAUD": round(result["probability"], 4),
            "SAFE": round(1 - result["probability"], 4)
        },
        f"Prediction : {result['label']}\n"
        f"Risk Level : {result['risk_level']}\n"
        f"Probability: {result['probability']:.4f}"
    )


def simulate_transaction():
    """Generate a realistic synthetic transaction. Returns 29 plain Python floats."""
    is_fraud = np.random.rand() > 0.7  # ~30% fraud rate

    if is_fraud:
        # Fraud: anomalous PCA features, high amount
        v_features = np.random.normal(loc=2.0, scale=1.5, size=28)
        raw_amount = float(np.random.uniform(2000, 10000))
    else:
        # Legit: normal PCA features, small amount
        v_features = np.random.normal(loc=0.0, scale=1.0, size=28)
        raw_amount = float(np.random.uniform(1, 500))

    # FIX #3: Scale the amount the same way training did
    scaled_amount = float(scaler.transform([[raw_amount]])[0][0])

    # FIX #4: Return plain Python floats (not numpy.float64) — Gradio is happier
    return [float(v) for v in v_features] + [scaled_amount]


# ── UI Layout ──────────────────────────────────────────────────────────────────
with gr.Blocks(title="Fraud Detection") as demo:
    gr.Markdown("## 💳 Credit Card Fraud Detection System")
    gr.Markdown("Adjust the threshold, enter features manually or simulate a transaction, then click **Predict**.")

    with gr.Row():
        threshold = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Fraud Threshold")

    with gr.Accordion("Transaction Features (V1–V28 + Amount)", open=True):
        with gr.Row():
            inputs = [gr.Number(label=f"V{i}", value=0.0) for i in range(1, 29)]
        amount = gr.Number(label="Amount (scaled)", value=0.0)

    with gr.Row():
        simulate_btn = gr.Button("🎲 Simulate Transaction", variant="secondary")
        predict_btn = gr.Button("🔍 Predict", variant="primary")

    with gr.Row():
        output_label = gr.Label(label="Fraud Probability")
        output_text = gr.Textbox(label="Result Summary", lines=4)

    all_feature_outputs = inputs + [amount]   # 29 components, matches simulate return
    all_predict_inputs = [threshold] + inputs + [amount]  # threshold + 29 = 30

    simulate_btn.click(
        fn=simulate_transaction,
        inputs=[],
        outputs=all_feature_outputs   # unpacks list of 29 floats into 29 Number boxes
    )

    predict_btn.click(
        fn=predict_ui,
        inputs=all_predict_inputs,    # threshold + V1..V28 + Amount
        outputs=[output_label, output_text]
    )

demo.launch()