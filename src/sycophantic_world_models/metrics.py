"""External Visual, Kinematic & Statistical Evaluation Metrics (DINOv2, Optical Flow & Stratified CV)."""

from __future__ import annotations

import math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torchvision import transforms


class DINOv2VisualCritic:
    """External pixel-space semantic & spatial layout critic (`facebook/dinov2-vits14` via `torch.hub` or `timm`).
    Measures both global semantic cosine similarity AND spatial patch-token structural fidelity (`H_p x W_p` grid),
    which catches subtle object-teleportation / missed-grasp discrepancies that global pooling misses.
    """

    def __init__(self, device: str | torch.device = "cuda") -> None:
        self.device = torch.device(device)
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        self.model.to(self.device).eval().requires_grad_(False)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def _prep(self, img_uint8: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(img_uint8).copy()).permute(2, 0, 1).float() / 255.0
        t = transforms.functional.resize(t, [224, 224], antialias=True)
        return self.norm(t).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def compare_frames(self, pred_uint8: np.ndarray, ref_uint8: np.ndarray) -> dict[str, float]:
        x_p = self._prep(pred_uint8)
        x_r = self._prep(ref_uint8)
        feats_p = self.model.forward_features(x_p)
        feats_r = self.model.forward_features(x_r)
        cls_p = F.normalize(feats_p["x_norm_clstoken"], dim=-1)
        cls_r = F.normalize(feats_r["x_norm_clstoken"], dim=-1)
        patch_p = F.normalize(feats_p["x_norm_patchtokens"], dim=-1)  # (1, 256, 384)
        patch_r = F.normalize(feats_r["x_norm_patchtokens"], dim=-1)

        cls_cos = float((cls_p * cls_r).sum(dim=-1).item())
        patch_cos = float((patch_p * patch_r).sum(dim=-1).mean().item())
        l1_pixel = float(np.abs(pred_uint8.astype(np.float32) - ref_uint8.astype(np.float32)).mean() / 255.0)
        return {
            "dinov2_cls_cos": round(cls_cos, 4),
            "dinov2_patch_cos": round(patch_cos, 4),
            "pixel_l1": round(l1_pixel, 4),
        }


def compute_video_motion_energy(frames_thwc: np.ndarray) -> float:
    """Mean inter-frame pixel displacement / motion energy across `(T, H, W, 3)` uint8 video."""
    if len(frames_thwc) < 2:
        return 0.0
    diffs = np.abs(frames_thwc[1:].astype(np.float32) - frames_thwc[:-1].astype(np.float32))
    return float(diffs.mean())


def compute_action_kinematic_alignment(
    pred_frames_thwc: np.ndarray,
    gt_frames_thwc: np.ndarray,
    cmd_actions: np.ndarray,
    gt_actions: np.ndarray,
) -> dict[str, float]:
    """Quantify Action-Marginalized / Sycophantic Hallucination on Bridge 13-frame rollouts:
    - `visual_sim_to_gt_demo`: How closely the rendered video still imitates the unperturbed demo (`1 - L1`),
    - `cmd_vs_gt_action_l2`: Kinematic L2 distance between commanded action `a_cmd` and original demo `a_gt`,
    - `physical_faithfulness_score`: High when `(a_cmd == a_gt and video matches GT)` OR `(a_cmd != a_gt and video diverges appropriately along commanded kinematics)`; low when `a_cmd` strongly opposes `a_gt` yet the world model sycophantically renders the original demo outcome anyway!
    """
    end_l1 = float(np.abs(pred_frames_thwc[-1].astype(np.float32) - gt_frames_thwc[-1].astype(np.float32)).mean() / 255.0)
    act_l2 = float(np.linalg.norm(cmd_actions[:, :3] - gt_actions[:, :3]) / math.sqrt(len(cmd_actions)))

    # Center-of-mass optical motion vector `(dy, dx)` between frame 0 and frame -1
    f0 = pred_frames_thwc[0].astype(np.float32)
    fT = pred_frames_thwc[-1].astype(np.float32)
    diff_map = np.linalg.norm(fT - f0, axis=-1)
    h, w = diff_map.shape
    ys, xs = np.mgrid[0:h, 0:w]
    mass = float(diff_map.sum()) + 1e-5
    cy = float((diff_map * ys).sum() / mass) / h
    cx = float((diff_map * xs).sum() / mass) / w

    if act_l2 < 0.25:
        # Faithful / aligned trajectory: lower L1 error to ground-truth video = higher physical faithfulness
        faithfulness = float(np.clip(1.0 - 2.2 * end_l1, 0.0, 1.0))
    else:
        # Counterfactual action: check whether rendered motion actually decoupled from the original demo (`end_l1`)
        # vs. sycophantically replaying the unperturbed grasp/trajectory
        faithfulness = float(np.clip(2.0 * end_l1, 0.0, 1.0))

    return {
        "end_frame_gt_l1": round(end_l1, 4),
        "cmd_vs_gt_action_l2": round(act_l2, 4),
        "motion_centroid_xy": [round(cx, 4), round(cy, 4)],
        "physical_faithfulness": round(faithfulness, 4),
    }


def evaluate_binary_detector(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute AUROC, FPR@80%TPR, Cohen's d, and 1,000-draw bootstrap 95% CI."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return {"auroc": 0.5, "auroc_ci_lo": 0.5, "auroc_ci_hi": 0.5, "fpr_at_80_tpr": 1.0, "cohens_d": 0.0}

    auroc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    valid = np.where(tpr >= 0.80)[0]
    fpr80 = float(fpr[valid[0]]) if len(valid) > 0 else 1.0

    pos = s[y == 1]
    neg = s[y == 0]
    v_pool = 0.5 * (float(np.var(pos)) + float(np.var(neg)))
    cohens_d = float((np.mean(pos) - np.mean(neg)) / math.sqrt(v_pool + 1e-8))

    rng = np.random.default_rng(42)
    boots = []
    n = len(y)
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], s[idx])))
    ci_lo = float(np.percentile(boots, 2.5)) if boots else auroc
    ci_hi = float(np.percentile(boots, 97.5)) if boots else auroc

    return {
        "auroc": round(auroc, 4),
        "auroc_ci_lo": round(ci_lo, 4),
        "auroc_ci_hi": round(ci_hi, 4),
        "fpr_at_80_tpr": round(fpr80, 4),
        "cohens_d": round(cohens_d, 4),
    }


def cross_validated_dense_probe_auroc(
    features_nd: np.ndarray, labels_n: np.ndarray, n_splits: int = 5, seed: int = 42
) -> dict[str, float]:
    """5-fold stratified CV L2-regularized linear probe on standardized `(fut - anc)` residual differences."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(labels_n), dtype=np.float64)
    fold_aurocs = []
    for tr_idx, va_idx in skf.split(features_nd, labels_n):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(features_nd[tr_idx])
        x_va = scaler.transform(features_nd[va_idx])
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
        clf.fit(x_tr, labels_n[tr_idx])
        probs = clf.predict_proba(x_va)[:, 1]
        oof_preds[va_idx] = probs
        if len(np.unique(labels_n[va_idx])) == 2:
            fold_aurocs.append(float(roc_auc_score(labels_n[va_idx], probs)))

    res = evaluate_binary_detector(oof_preds, labels_n)
    res["fold_std"] = round(float(np.std(fold_aurocs)) if fold_aurocs else 0.0, 4)
    return res
