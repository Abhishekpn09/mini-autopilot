"""Step 3: score the model on the 977 test pictures, at the original size of the picture.

IoU ("intersection over union") per class: pixels both agree on, divided by pixels at least one of them marked.
1.0 is perfect. Unlike plain accuracy, it can't be won by ignoring something small like lane lines.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from classes import NAMES, SIZE, mask_to_class
from model import WithInput, build, device

HERE = Path(__file__).parent
DATA = HERE / "data"


def load_model():
    net = WithInput(build())
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in
                         torch.load(HERE / "outputs" / "model.pt", map_location="cpu").items()})
    return net.eval()


def confusion(guess, truth):
    return np.bincount(truth.ravel().astype(np.int64) * 5 + guess.ravel(), minlength=25).reshape(5, 5)


def iou(c):
    return np.diag(c) / np.maximum(1, c.sum(0) + c.sum(1) - np.diag(c))


def report(c):
    i = iou(c)
    return {"iou": dict(zip(NAMES, i.round(4).tolist())), "mean_iou": round(float(i.mean()), 4),
            "accuracy": round(float(np.diag(c).sum() / c.sum()), 4),
            "found": dict(zip(NAMES, (np.diag(c) / c.sum(1)).round(4).tolist())),
            "correct_when_marked": dict(zip(NAMES, (np.diag(c) / np.maximum(1, c.sum(0))).round(4).tolist()))}


def light(image):
    """How bright is the scene? Brightness of the upper 60% of the picture, without the lamps (median)."""
    m = float(np.median(image[:int(0.6 * image.shape[0])].max(-1)))
    return "night" if m < 40 else "dim" if m < 90 else "day"


if __name__ == "__main__":
    names = (DATA / "test_names.txt").read_text().split("\n")
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(names)
    small = np.load(DATA / "test_images.npy", mmap_mode="r")
    dev = device()
    net = load_model().to(dev)
    # The lazy answer to beat: for every position in the picture, always say what is most common there.
    train_masks = np.load(DATA / "train_masks.npy", mmap_mode="r")[::10]
    lazy = np.stack([(train_masks == k).mean(0) for k in range(5)]).argmax(0).astype(np.uint8)

    total = {k: np.zeros((5, 5), np.int64) for k in ("model", "lazy", "day", "dim", "night")}
    rows = []
    for i, name in enumerate(names[:limit]):
        truth, _ = mask_to_class(cv2.cvtColor(cv2.imread(str(DATA / "comma10k" / "masks" / name)), cv2.COLOR_BGR2RGB))
        h, w = truth.shape
        with torch.no_grad():
            x = torch.from_numpy(small[i].transpose(2, 0, 1)[None].copy()).float().to(dev)
            logits = torch.nn.functional.interpolate(net(x).float(), (h, w), mode="bilinear", align_corners=False)
        c = confusion(logits.argmax(1)[0].cpu().numpy(), truth)
        when = light(small[i])
        total["model"] += c
        total[when] += c
        total["lazy"] += confusion(cv2.resize(lazy, (w, h), interpolation=cv2.INTER_NEAREST), truth)
        rows.append([name, when, *iou(c).round(4)])
        if i % 200 == 0:
            print(i, "of", limit, flush=True)
    out = {k: report(c) for k, c in total.items() if c.sum()}
    for k in ("day", "dim", "night"):
        if k in out:
            out[k]["pictures"] = sum(r[1] == k for r in rows)
    out["confusion"] = total["model"].tolist()
    if limit == len(names):
        (HERE / "outputs" / "scores.json").write_text(json.dumps(out, indent=1))
        with open(HERE / "outputs" / "scores_per_picture.csv", "w", newline="") as f:
            csv.writer(f).writerows([["picture", "light", *NAMES], *rows])
    for k in ("model", "lazy", "day", "dim", "night"):
        if k in out:
            print(f"{k:6s} mean IoU {out[k]['mean_iou']:.3f} | accuracy {out[k]['accuracy']:.3f} |",
                  "  ".join(f"{n} {v:.3f}" for n, v in out[k]["iou"].items()), "|", out[k].get("pictures", ""))
