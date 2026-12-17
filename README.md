# BRISC Multitask: brain tumor MRI segmentation, classification and uncertainty

One Swin-Tiny network that outlines the tumor (segmentation) and classifies it (glioma, meningioma, pituitary, no tumor) on the BRISC 2025 MRI dataset, with ensemble-based uncertainty and a leakage-aware evaluation.

**Research prototype. Not a medical device. Do not use for diagnosis.**

Author: Ashish Kumar, B.Tech CSE (AI & ML), Central University of Karnataka

![Interface demo 1](assets/demo1.png)
![Interface demo 2](assets/demo2.png)

## Results (official BRISC test set, mean of 3 seeds)

| Model | Dice | Accuracy |
|---|---|---|
| U-Net (ResNet34) | 0.854 | n/a |
| DeepLabV3+ (ResNet34) | 0.852 | n/a |
| Swin U-Net | 0.861 | n/a |
| EfficientNet-B0 | n/a | 99.07% |
| Swin classifier only | n/a | 99.43% |
| **Multitask (single model)** | **0.863** | **99.53%** |
| **Multitask (3-model ensemble)** | **0.867** | **99.70%** |

- The multitask model matches the best same-backbone dedicated models (no significant difference after Holm correction) and uses one encoder instead of two.
- On an unseen imaging plane, accuracy falls to about 85% (axial), 94% (coronal) and 92.5% (sagittal), and the multitask model beats separate models on all three.
- About 28.5% of official test images have a near-duplicate in train. In a controlled 5-fold comparison, the effect on headline metrics was small (about 0.002 Dice).
- Numbers are not comparable to the BRISC paper (different architecture and metrics).

## Quick start

```bash
pip install -r requirements.txt
python app.py          # opens the interface at http://127.0.0.1:7860
```

```python
from brisc_multitask.inference import EnsemblePredictor
predictor = EnsemblePredictor("weights")
result = predictor.predict(image)     # image: numpy array, grayscale or RGB
print(result["label"], result["confidence"], result["needs_review"])
```

## Repository layout

- `brisc_multitask/`: model definition and inference code
- `weights/`: three trained ensemble members (pickle files, half precision, about 64 MB each)
- `app.py`: Gradio interface
- `notebooks/`: the full experiment notebook (data audit, baselines, multitask training, uncertainty, statistics, ablations)
- `results/`: saved metrics and figures

## Notes

- Dataset not included. Download BRISC 2025 from its official source and follow its license.
- Weights are Python pickle files. Only load pickle files from sources you trust.
- To rerun the notebook, install `requirements-train.txt` and edit the dataset paths at the top.
