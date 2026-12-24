"""The five classes of comma10k: mask color -> class number."""
import numpy as np

NAMES = ("road", "lane line", "background", "car", "my car")
FULL_NAMES = ("Road", "Lane line", "Everything else", "Cars and people", "My own car")
MASK_RGB = np.array([(0x40, 0x20, 0x20), (0xFF, 0, 0), (0x80, 0x80, 0x60), (0, 0xFF, 0x66), (0xCC, 0, 0xFF)], np.int32)
PAINT_RGB = np.array([(38, 110, 255), (255, 214, 0), (0, 0, 0), (255, 72, 40), (0, 0, 0)], np.uint8)   # our own colors
PAINT_ALPHA = np.array([0.45, 0.95, 0, 0.60, 0], np.float32)
ROAD, LANE, BACKGROUND, CAR, MY_CAR = range(5)
SIZE = (416, 320)                       # width, height the model sees


def mask_to_class(rgb):
    """Every pixel gets the class with the nearest color (some masks have slightly blurred edges)."""
    codes = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
    found, back = np.unique(codes, return_inverse=True)
    colors = np.stack([found >> 16, (found >> 8) & 255, found & 255], -1)
    nearest = ((colors[:, None] - MASK_RGB[None]) ** 2).sum(-1)
    return nearest.argmin(1).astype(np.uint8)[back].reshape(codes.shape), int((nearest.min(1) > 0)[back].sum())


def paint(rgb, classes):
    """Color the picture by class."""
    a = PAINT_ALPHA[classes][..., None]
    return (rgb * (1 - a) + PAINT_RGB[classes] * a).astype(np.uint8)
