"""
Compares how good the uncertainty is for each backbone.

Run it after training the backbones:
    python train.py                    # ResNet-50
    python train_densenet.py           # DenseNet-121
    python train_efficientnet.py       # EfficientNet-B0

    python test_uncertainty.py                       # all trained backbones
    python test_uncertainty.py --backbone resnet50   # just one
    python test_uncertainty.py --passes 50           # more passes = steadier numbers

The key question: is the model MORE uncertain on the images it gets WRONG?
If yes, the uncertainty is useful, because it can tell us which predictions
to double-check.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset import DRDataset, get_eval_transforms
from model import build_model as build_resnet50
from model_densenet import build_model as build_densenet121
from model_efficientnet import build_model as build_efficientnet_b0
from train import DROPOUT_P, device
from uncertainty import predict_many_times, summarize

# backbone name -> (function that builds it, checkpoint file made by its train script)
BACKBONES = {
    "resnet50":        (build_resnet50,        "best_model_stage2_dropout.pt"),
    "densenet121":     (build_densenet121,     "best_model_stage2_densenet_dropout.pt"),
    "efficientnet_b0": (build_efficientnet_b0, "best_model_stage2_efficientnet_dropout.pt"),
}

THRESHOLD_FILE = "uncertainty_thresholds.json"
REVIEW_FRACTION = 0.20   # the 20% most uncertain images count as "send to a doctor"


def evaluate_backbone(backbone, loader, num_passes):
    """Returns a dictionary of results for one backbone, or None if it has not been trained."""
    build_model, checkpoint = BACKBONES[backbone]
    if not os.path.exists(checkpoint):
        print(f"[{backbone}] skipped: {checkpoint} not found (run its training script first)")
        return None

    print(f"[{backbone}] loading {checkpoint}")
    model = build_model(num_classes=5, pretrained=False, dropout_p=DROPOUT_P)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device).eval()

    labels, normal_probs, mc_probs = [], [], []
    for images, batch_labels in loader:
        images = images.to(device)

        # 1) normal prediction (dropout OFF), same as test.py
        model.eval()
        with torch.no_grad():
            normal_probs.append(F.softmax(model(images), dim=1).cpu().numpy())

        # 2) many predictions with dropout ON
        mc_probs.append(predict_many_times(model, images, num_passes))  # (passes, batch, 5)
        labels.append(batch_labels.numpy())

    y_true = np.concatenate(labels)
    normal_pred = np.concatenate(normal_probs).argmax(axis=1)
    result = summarize(np.concatenate(mc_probs, axis=1))

    predicted = result["predicted"]
    uncertainty = result["uncertainty"]
    correct = predicted == y_true
    wrong = ~correct

    # How well does the uncertainty score spot mistakes? (0.5 = useless, 1.0 = perfect)
    if wrong.any() and correct.any():
        error_auroc = roc_auc_score(wrong, uncertainty)
    else:
        error_auroc = float("nan")

    # Accuracy if the most uncertain images are removed (sent to a doctor)
    keep = np.argsort(uncertainty)[: int(round((1 - REVIEW_FRACTION) * len(y_true)))]

    return {
        "acc_normal": accuracy_score(y_true, normal_pred),
        "acc_mc": accuracy_score(y_true, predicted),
        "qwk": cohen_kappa_score(y_true, predicted, weights="quadratic"),
        "unc_right": uncertainty[correct].mean() if correct.any() else float("nan"),
        "unc_wrong": uncertainty[wrong].mean() if wrong.any() else float("nan"),
        "auroc": error_auroc,
        "acc_kept": accuracy_score(y_true[keep], predicted[keep]),
        "threshold": float(np.quantile(uncertainty, 1 - REVIEW_FRACTION)),
    }


def print_table(results):
    print("\n" + "=" * 92)
    print(f"{'Backbone':<17}{'Acc(normal)':>12}{'Acc(MC)':>9}{'QWK':>8}"
          f"{'Unc.right':>11}{'Unc.wrong':>11}{'AUROC':>8}{'Acc@80%':>9}")
    print("-" * 92)
    for name, r in results.items():
        print(f"{name:<17}{r['acc_normal']:>12.4f}{r['acc_mc']:>9.4f}{r['qwk']:>8.4f}"
              f"{r['unc_right']:>11.4f}{r['unc_wrong']:>11.4f}{r['auroc']:>8.4f}{r['acc_kept']:>9.4f}")
    print("=" * 92)
    print("How to read this table:")
    print("  Acc(normal) : accuracy with dropout OFF (comparable with your earlier results)")
    print("  Acc(MC)     : accuracy after averaging many passes with dropout ON")
    print("  Unc.right   : average uncertainty on images the model got RIGHT (lower is better)")
    print("  Unc.wrong   : average uncertainty on images the model got WRONG (higher is better)")
    print("  AUROC       : how well uncertainty spots mistakes (0.5 = useless, 1.0 = perfect)")
    print(f"  Acc@80%     : accuracy if the {REVIEW_FRACTION:.0%} most uncertain images are sent to a doctor")


def main():
    parser = argparse.ArgumentParser(description="Compare uncertainty quality of the backbones")
    parser.add_argument("--backbone", default="all", choices=["all"] + list(BACKBONES))
    parser.add_argument("--passes", type=int, default=30, help="dropout passes per image")
    parser.add_argument("--csv", default="labels/combined_val_split.csv")
    args = parser.parse_args()

    torch.manual_seed(0)  # same random dropout every run, so results can be repeated

    dataset = DRDataset(args.csv, transform=get_eval_transforms())
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    print(f"Evaluating on {len(dataset)} images from {args.csv} "
          f"({args.passes} dropout passes per image)\n")

    backbones = list(BACKBONES) if args.backbone == "all" else [args.backbone]
    results = {}
    for backbone in backbones:
        result = evaluate_backbone(backbone, loader, args.passes)
        if result is not None:
            results[backbone] = result

    if not results:
        print("\nNothing to evaluate. Train at least one backbone first (python train.py).")
        return

    print_table(results)

    # Save the "send to a doctor" threshold of each backbone for the web app.
    thresholds = {}
    if os.path.exists(THRESHOLD_FILE):
        with open(THRESHOLD_FILE) as f:
            thresholds = json.load(f)
    for name, r in results.items():
        thresholds[name] = r["threshold"]
    with open(THRESHOLD_FILE, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"\nSaved review thresholds to {THRESHOLD_FILE}: {thresholds}")


if __name__ == "__main__":
    main()