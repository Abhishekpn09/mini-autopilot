"""Step 1: shrink the images, turn mask colors into class numbers, and split into training and test.

    git clone --depth 1 https://github.com/commaai/comma10k data/comma10k      (about 7 GB of pictures)
    python prepare.py                                                          (a few minutes)

The split is the one comma.ai suggests: every picture whose number ends in 9 is only used for testing.
"""
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from classes import SIZE, mask_to_class

DATA = Path(__file__).parent / "data"
SOURCE = DATA / "comma10k"


def one(name):
    image = cv2.cvtColor(cv2.imread(str(SOURCE / "imgs" / name)), cv2.COLOR_BGR2RGB)
    mask = cv2.cvtColor(cv2.imread(str(SOURCE / "masks" / name)), cv2.COLOR_BGR2RGB)
    assert image.shape == mask.shape, name
    classes, odd = mask_to_class(mask)
    return (cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA),
            cv2.resize(classes, SIZE, interpolation=cv2.INTER_NEAREST), odd, np.bincount(classes.ravel(), minlength=5))


if __name__ == "__main__":
    names = sorted(p.name for p in (SOURCE / "masks").glob("*.png") if (SOURCE / "imgs" / p.name).exists())
    test = [n.endswith("9.png") for n in names]
    pixels, odd = np.zeros(5, np.int64), 0
    with Pool() as pool:
        for part, wanted in (("train", False), ("test", True)):
            chosen = [n for n, t in zip(names, test) if t == wanted]
            images = np.lib.format.open_memmap(DATA / f"{part}_images.npy", "w+", np.uint8, (len(chosen), SIZE[1], SIZE[0], 3))
            masks = np.lib.format.open_memmap(DATA / f"{part}_masks.npy", "w+", np.uint8, (len(chosen), SIZE[1], SIZE[0]))
            for i, (image, mask, o, count) in enumerate(pool.imap(one, chosen, chunksize=8)):
                images[i], masks[i] = image, mask
                pixels += count
                odd += o
            (DATA / f"{part}_names.txt").write_text("\n".join(chosen))
            print(part, len(chosen), "pictures")
    print("share of pixels per class:", (pixels / pixels.sum()).round(4), "| pixels with an odd color:", odd / pixels.sum())
