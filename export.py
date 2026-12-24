"""Step 4: make it faster. PyTorch -> ONNX -> 8-bit numbers, with speed and score of every version.

    python export.py            writes outputs/model.onnx and page/model_int8.onnx
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from classes import NAMES, SIZE, mask_to_class
from evaluate import confusion, iou, load_model

HERE = Path(__file__).parent
CORES = 2


class Examples(CalibrationDataReader):
    """200 training pictures show the converter how large the numbers inside the network get."""
    def __init__(self):
        x = np.load(HERE / "data" / "train_images.npy", mmap_mode="r")
        self.it = iter({"image": x[i].transpose(2, 0, 1)[None].astype(np.float32)}
                       for i in np.linspace(0, len(x) - 1, 200).astype(int))

    def get_next(self):
        return next(self.it, None)


def session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = CORES
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def speed(run, x, n=60):
    for _ in range(5):
        run(x)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        run(x)
        times.append(time.perf_counter() - t)
    return float(np.median(times)) * 1000


def score(run):
    """Mean IoU on all test pictures at the original size."""
    names = (HERE / "data" / "test_names.txt").read_text().split("\n")
    small = np.load(HERE / "data" / "test_images.npy", mmap_mode="r")
    c = np.zeros((5, 5), np.int64)
    for i, name in enumerate(names):
        truth, _ = mask_to_class(cv2.cvtColor(cv2.imread(str(HERE / "data/comma10k/masks" / name)), cv2.COLOR_BGR2RGB))
        out = run(small[i].transpose(2, 0, 1)[None].astype(np.float32)).transpose(1, 2, 0)
        c += confusion(cv2.resize(out, truth.shape[::-1], interpolation=cv2.INTER_LINEAR).argmax(-1), truth)
    return iou(c)


if __name__ == "__main__":
    torch.set_num_threads(CORES)
    net = load_model()
    x = np.load(HERE / "data" / "test_images.npy", mmap_mode="r")[0].transpose(2, 0, 1)[None].astype(np.float32)
    full, small8 = HERE / "outputs" / "model.onnx", HERE / "page" / "model_int8.onnx"
    small8.parent.mkdir(exist_ok=True)
    torch.onnx.export(net, torch.from_numpy(x), str(full), input_names=["image"], output_names=["scores"],
                      opset_version=17, dynamo=False)
    ready = HERE / "outputs" / "ready.onnx"
    quant_pre_process(str(full), str(ready))
    last = [n.name for n in __import__("onnx").load(str(ready)).graph.node if n.op_type == "Conv"][-1]
    quantize_static(str(ready), str(small8), Examples(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=[last])
    os.remove(ready)

    def torch_run(a):
        with torch.no_grad():
            return net(torch.from_numpy(a))[0].numpy()

    versions = {"PyTorch": torch_run}
    for name, path in (("ONNX Runtime", full), ("ONNX Runtime, 8-bit", small8)):
        s = session(path)
        versions[name] = lambda a, s=s: s.run(None, {"image": a})[0][0]
    out = {}
    for name, run in versions.items():
        ms = speed(run, x)
        i = score(run)
        out[name] = {"ms": round(ms, 1), "fps": round(1000 / ms, 1), "mean_iou": round(float(i.mean()), 4),
                     "iou": dict(zip(NAMES, i.round(4).tolist()))}
        print(name, out[name], flush=True)
    out["size_mb"] = {"PyTorch / ONNX": round(full.stat().st_size / 1e6, 1), "8-bit": round(small8.stat().st_size / 1e6, 1)}
    out["computer"] = f"{CORES} processor cores, no graphics card"
    (HERE / "outputs" / "speed.json").write_text(json.dumps(out, indent=1))
