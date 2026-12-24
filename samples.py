"""Paint chosen test pictures for the page and the README.   python samples.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

from classes import PAINT_ALPHA, PAINT_RGB, SIZE
from export import session

HERE = Path(__file__).parent


def run(net, name):
    bgr = cv2.imread(str(HERE / "data/comma10k/imgs" / name))
    small = cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    scores = net.run(None, {"image": small.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    h, w = bgr.shape[:2]
    classes = cv2.resize(scores.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR).argmax(-1).astype(np.uint8)
    a = PAINT_ALPHA[classes]
    painted = cv2.blendLinear(bgr, PAINT_RGB[classes][..., ::-1].copy(), 1 - a, a)
    return bgr, painted, classes


def save(net, name, out):
    folder = HERE / "page" / "samples"
    folder.mkdir(exist_ok=True)
    bgr, painted, classes = run(net, name)
    cv2.imwrite(str(folder / f"{out}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    cv2.imwrite(str(folder / f"{out}_painted.jpg"), cv2.resize(painted, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 82])
    small = cv2.resize(classes, SIZE, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(folder / f"{out}_paint.png"), np.dstack([PAINT_RGB[small][..., ::-1], (PAINT_ALPHA[small] * 255).astype(np.uint8)]))
