"""
Monte Carlo (MC) Dropout, in three small steps.

The idea
--------
During training, Dropout randomly switches off some of the model's features.
Normally Dropout is turned OFF when we make predictions. For MC Dropout we
leave it ON and show the SAME image to the model many times (say 30). Each
time, different features are switched off, so the answers differ a little.

  - If the 30 answers are almost the same  -> the model is sure.
  - If the 30 answers jump around          -> the model is unsure.

Step 1: turn_on_dropout()       switch Dropout on (and nothing else)
Step 2: predict_many_times()    run the image through the model many times
Step 3: summarize()             turn the many answers into one prediction
                                plus an "uncertainty score"
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def turn_on_dropout(model):
    """
    Puts the model in eval mode (so BatchNorm layers behave normally), then
    switches ONLY the Dropout layers back on.

    Do not use model.train() for this: it would also change how BatchNorm
    works and give wrong predictions.
    """
    model.eval()
    dropout_layers = 0
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.train()
            dropout_layers += 1

    if dropout_layers == 0:
        raise RuntimeError(
            "This model has no Dropout layer, so every pass would give the same "
            "answer (zero uncertainty). Train it with dropout, e.g. python train.py"
        )


@torch.no_grad()
def predict_many_times(model, images, num_passes=30):
    """
    images: a batch of images, shape (batch, 3, 224, 224), already on the
    same device as the model.

    Returns an array of shape (num_passes, batch, 5): for every pass, the
    probability of each of the 5 DR grades for every image.
    """
    turn_on_dropout(model)
    try:
        if images.shape[0] == 1:
            # One image (the web app): copy it num_passes times and run ONE
            # batch. Each copy gets its own random dropout, so this equals
            # num_passes separate passes, but it is much faster.
            batch = images.repeat(num_passes, 1, 1, 1)
            probs = F.softmax(model(batch), dim=1)             # (num_passes, 5)
            return probs.unsqueeze(1).cpu().numpy()            # (num_passes, 1, 5)

        all_passes = []
        for _ in range(num_passes):
            all_passes.append(F.softmax(model(images), dim=1).cpu().numpy())
        return np.stack(all_passes)                            # (num_passes, batch, 5)
    finally:
        model.eval()  # always switch Dropout back off afterwards


def summarize(probs):
    """
    probs: the array from predict_many_times, shape (num_passes, batch, 5).

    Returns a dictionary with one value per image:
      mean_probs   average probability of each grade over all passes
      predicted    the grade with the highest average probability
      confidence   that highest average probability
      uncertainty  score from 0 (very sure) to 1 (just guessing), calculated
                   as the entropy of mean_probs divided by its maximum value
      spread       how much the predicted grade's probability jumps around
                   between passes (standard deviation)
    """
    num_classes = probs.shape[2]
    mean_probs = probs.mean(axis=0)                            # (batch, 5)
    predicted = mean_probs.argmax(axis=1)
    rows = np.arange(len(predicted))

    entropy = -(mean_probs * np.log(mean_probs + 1e-12)).sum(axis=1)
    entropy = np.maximum(entropy, 0.0)                         # avoid tiny negative values

    return {
        "mean_probs": mean_probs,
        "predicted": predicted,
        "confidence": mean_probs[rows, predicted],
        "uncertainty": entropy / np.log(num_classes),
        "spread": probs[:, rows, predicted].std(axis=0),
    }