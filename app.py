from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from brisc_multitask.inference import EnsemblePredictor

predictor = EnsemblePredictor(Path(__file__).parent / "weights")
DISCLAIMER = "Research prototype built on the BRISC 2025 dataset. Not a medical device; do not use for diagnosis."


def analyse(image, threshold):
    if image is None:
        return None, None, None, "Upload an MRI slice first."
    r = predictor.predict(image, review_threshold=threshold)
    base = cv2.cvtColor(r["gray"], cv2.COLOR_GRAY2RGB)
    overlay = base.copy()
    cnts, _ = cv2.findContours(r["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (255, 60, 60), 2)
    u = (255 * np.clip(r["seg_unc"] / 0.3, 0, 1)).astype(np.uint8)       # fixed scale, not per-image
    heat = cv2.cvtColor(cv2.applyColorMap(u, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    heat = cv2.addWeighted(base, 0.4, heat, 0.6, 0)
    verdict = ("NEEDS HUMAN REVIEW: " + "; ".join(r["flags"])) if r["needs_review"] else "No uncertainty flags raised"
    text = (f"Prediction: {r['label']} ({r['confidence'] * 100:.1f}% confidence)\n"
            f"Predicted tumor area: {r['tumor_area_pct']:.2f}% of the slice\n"
            f"Ensemble disagreement (mutual information): {r['mutual_info']:.4f}\n"
            f"{verdict}\n\n{DISCLAIMER}")
    return r["probs"], overlay, heat, text


with gr.Blocks(title="BRISC multitask brain tumor MRI demo") as demo:
    gr.Markdown("# Brain tumor MRI: segmentation, classification and uncertainty\n"
                "Upload one 2D MRI slice. A 3-model ensemble predicts the tumor type, outlines the tumor "
                "and shows where the models disagree.\n\n" + DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="MRI slice", image_mode="L")
            thr = gr.Slider(0.5, 0.99, value=0.90, step=0.01, label="Flag for review if confidence is below")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            lab_out = gr.Label(num_top_classes=4, label="Class probabilities (ensemble)")
            txt = gr.Textbox(label="Summary", lines=7)
    with gr.Row():
        ov = gr.Image(label="Predicted tumor outline")
        hm = gr.Image(label="Segmentation uncertainty (brighter = models disagree)")
    btn.click(analyse, [inp, thr], [lab_out, ov, hm, txt])

if __name__ == "__main__":
    demo.launch()

