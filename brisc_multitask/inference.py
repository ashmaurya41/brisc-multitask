import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import MultiTaskNet

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]


def _bin_ent(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def _ent(p):
    return -(p * np.log(np.clip(p, 1e-9, 1))).sum(-1)


class EnsemblePredictor:
    """3-model ensemble of the multitask network (weights stored as pickle files)."""

    def __init__(self, weights_dir, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models, self.meta = [], None
        for f in sorted(Path(weights_dir).glob("multitask_seed*.pkl")):
            with open(f, "rb") as fh:          # only load pickle files you trust
                bundle = pickle.load(fh)
            m = MultiTaskNet(pretrained=False)
            m.load_state_dict(bundle["state_dict"])
            self.models.append(m.to(self.device).eval())
            self.meta = bundle["meta"]
        if not self.models:
            raise FileNotFoundError(f"No multitask_seed*.pkl files in {weights_dir}")
        self.mean, self.std, self.size = self.meta["mean"], self.meta["std"], self.meta["img_size"]

    def to_gray224(self, img):
        img = np.asarray(img)
        if img.ndim == 3:
            img = cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if img.dtype != np.uint8:
            img = (255 * (img - img.min()) / (np.ptp(img) + 1e-9)).astype(np.uint8)
        return cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)

    @torch.no_grad()
    def predict_batch(self, grays, bs=32):
        """grays: uint8 array (N, 224, 224). Returns class probs (M, N, 4) and mask probs (M, N, H, W)."""
        grays = np.asarray(grays, dtype=np.uint8)
        use_amp = self.device == "cuda"
        P, S = [], []
        for i in range(0, len(grays), bs):
            x = torch.from_numpy(grays[i:i + bs]).float().div(255)
            x = ((x - self.mean) / self.std).unsqueeze(1).repeat(1, 3, 1, 1).to(self.device)
            cp, sp = [], []
            for m in self.models:
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    seg, cls = m(x)
                cp.append(torch.softmax(cls.float(), 1).cpu().numpy())
                sp.append(torch.sigmoid(seg.float())[:, 0].cpu().numpy())
            P.append(np.stack(cp)); S.append(np.stack(sp))
        return np.concatenate(P, 1), np.concatenate(S, 1)

    def predict(self, img, review_threshold=0.90):
        g = self.to_gray224(img)
        cp, sp = self.predict_batch(g[None])
        probs = cp.mean(0)[0]
        seg_mean = sp.mean(0)[0]
        mask = seg_mean > 0.5
        unc_map = _bin_ent(seg_mean) - _bin_ent(sp[:, 0]).mean(0)      # mutual information per pixel
        pred = int(probs.argmax()); conf = float(probs[pred])
        flags = []
        if conf < review_threshold:
            flags.append("low classification confidence")
        if pred != 3 and mask.sum() == 0:
            flags.append("tumor class predicted but no mask found")
        if pred == 3 and mask.sum() > 0:
            flags.append("no-tumor class predicted but a mask was found")
        return dict(gray=g, label=CLASSES[pred], probs={c: float(p) for c, p in zip(CLASSES, probs)},
                    confidence=conf, mutual_info=float(_ent(cp.mean(0))[0] - _ent(cp)[:, 0].mean()),
                    mask=mask, seg_prob=seg_mean, seg_unc=unc_map, tumor_area_pct=float(100 * mask.mean()),
                    needs_review=bool(flags), flags=flags)
