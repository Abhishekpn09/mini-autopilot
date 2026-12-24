"""Step 2: train.    python train.py            (Mac with Apple chip or any NVIDIA card: uses it by itself)

First a few rounds on small pictures (fast), then on the full training size (fine lines).
Stops and continues: a finished round is saved, running the command again goes on from there.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from classes import SIZE
from model import WithInput, build, device

HERE = Path(__file__).parent
WEIGHT = torch.tensor([1.0, 3.0, 1.0, 1.5, 1.0])       # lane lines are only 0.6% of all pixels


class Pictures(torch.utils.data.Dataset):
    """Training pictures with random changes, so the network sees every scene a bit different each time."""
    def __init__(self, size):
        self.images = np.load(HERE / "data" / "train_images.npy", mmap_mode="r")
        self.masks = np.load(HERE / "data" / "train_masks.npy", mmap_mode="r")
        self.size = size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        r = np.random.default_rng(torch.randint(2 ** 31, (1,)).item())
        image, mask = self.images[i], self.masks[i]
        w, h = SIZE
        s = r.uniform(0.7, 1.0)                                              # zoom in a little
        cw, ch = int(w * s), int(h * s)
        x, y = r.integers(w - cw + 1), r.integers(h - ch + 1)
        image = cv2.resize(image[y:y + ch, x:x + cw], self.size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask[y:y + ch, x:x + cw], self.size, interpolation=cv2.INTER_NEAREST)
        if r.random() < 0.5:                                                 # mirror
            image, mask = image[:, ::-1], mask[:, ::-1]
        gamma, light = np.exp(r.normal(0, 0.25)), r.uniform(0.7, 1.3)        # darker, brighter
        table = np.clip(((np.arange(256) / 255) ** gamma) * 255 * light, 0, 255).astype(np.uint8)
        image = table[image]
        if r.random() < 0.15:
            image = cv2.GaussianBlur(image, (5, 5), 0)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64))


def loss_of(logits, target):
    """Cross entropy for every pixel plus Dice, which looks at the overlap of each whole class."""
    logits = logits.float()
    ce = F.cross_entropy(logits, target, WEIGHT.to(logits.device))
    p = logits.softmax(1)
    t = F.one_hot(target, 5).permute(0, 3, 1, 2).float()
    dice = 1 - (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return ce + 0.5 * dice.mean()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--small", type=int, default=3, help="rounds on small pictures")
    a.add_argument("--full", type=int, default=4, help="rounds on full size")
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--rate", type=float, default=1.5e-3)
    a.add_argument("--workers", type=int, default=2)
    args = a.parse_args()
    torch.manual_seed(0)
    dev = device()
    net = WithInput(build(pretrained=True)).to(dev).to(memory_format=torch.channels_last)
    average = {k: v.detach().clone() for k, v in net.state_dict().items()}   # running average, steadier than the last step
    head = [p for n, p in net.named_parameters() if ".encoder." not in n]
    body = [p for n, p in net.named_parameters() if ".encoder." in n]
    opt = torch.optim.AdamW([{"params": body, "lr": args.rate / 4}, {"params": head, "lr": args.rate}], weight_decay=0.01)
    rounds = [(288, 224)] * args.small + [SIZE] * args.full
    per_round = 8911 // args.batch
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [args.rate / 4, args.rate], total_steps=per_round * len(rounds), pct_start=0.1)
    saved, start = HERE / "outputs" / "training_state.pt", 0
    if saved.exists():
        s = torch.load(saved, map_location=dev)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); plan.load_state_dict(s["plan"])
        average, start = s["average"], s["round"]
    print(f"on {dev}, {len(rounds)} rounds, starting at {start + 1}", flush=True)
    for n in range(start, len(rounds)):
        torch.manual_seed(n)
        loader = torch.utils.data.DataLoader(Pictures(rounds[n]), args.batch, shuffle=True, drop_last=True,
                                             num_workers=args.workers, persistent_workers=False)
        net.train()
        t0, seen = time.time(), []
        for i, (x, y) in enumerate(loader):
            x = x.to(dev).float().to(memory_format=torch.channels_last)
            with torch.autocast(dev, torch.bfloat16 if dev == "cpu" else torch.float16, enabled=dev == "cpu"):
                logits = net(x)
            loss = loss_of(logits, y.to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            plan.step()
            k = min(0.998, (n * per_round + i + 1) / (n * per_round + i + 10))
            for key, v in net.state_dict().items():
                average[key].lerp_(v, 1 - k) if v.is_floating_point() else average[key].copy_(v)
            seen.append(loss.item())
            if i % 50 == 0:
                print(f"round {n + 1} step {i}/{per_round} loss {np.mean(seen[-50:]):.3f} "
                      f"{(i + 1) * args.batch / (time.time() - t0):.1f} pictures/s", flush=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(),
                    "average": average, "round": n + 1}, saved)
        with open(HERE / "outputs" / "training_log.csv", "a") as f:
            f.write(f"{n + 1},{rounds[n][0]},{np.mean(seen):.4f},{time.time() - t0:.0f}\n")
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in average.items()}, HERE / "outputs" / "model.pt")
    print("saved outputs/model.pt")
