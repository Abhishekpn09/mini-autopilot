"""Step 5: run the model on a dashcam or phone video, frame by frame.

    python drive.py example_drive.mp4                  writes example_drive_painted.mp4
    python drive.py ~/Downloads/your_video.mp4         your own video

Film in landscape, camera level, near the middle of the windscreen.
"""
import argparse
import csv
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from classes import CAR, LANE, PAINT_ALPHA, PAINT_RGB, ROAD, SIZE

HERE = Path(__file__).parent
W, H = SIZE
RATIO = 1164 / 874                       # shape of the training pictures
FOCAL = 910 / 1164 * W                   # their camera: focal length in pixels of the small picture


class Lane:
    """Turns painted lane lines into one number: how many degrees left or right is the middle of my lane?

    Two straight lines, left and right of the car, are fitted to the lane pixels of the lower part of the picture and
    smoothed over time, because dashed lines come and go. No line in sight for a second: no signal.
    """
    LOOK = 0.62                          # how far ahead: this height in the picture
    ROWS = (0.53, 0.76)
    HORIZON = 0.45                       # straight lane lines meet about here, in the middle of the picture

    def __init__(self, fps):
        self.keep = math.exp(-1 / (0.4 * fps))
        self.sums = {-1: np.zeros((2, 3)), 1: np.zeros((2, 3))}
        self.age = {-1: 999, 1: 999}
        self.fps = fps
        self.line = {-1: (0.5 * W, -1.6), 1: (0.5 * W, 1.6)}     # x at the look-ahead height, slope

    def update(self, classes):
        y0, y1 = int(self.ROWS[0] * H), int(self.ROWS[1] * H)
        ys, xs = np.nonzero(classes[y0:y1] == LANE)
        ys = ys + y0 - self.LOOK * H
        for side in (-1, 1):
            self.age[side] += 1
            self.sums[side] *= self.keep
            if len(xs) == 0:
                continue
            if self.age[side] < self.fps:                          # follow the line we already have
                x, slope = self.line[side]
                near = np.abs(xs - (x + slope * ys)) < 9
            else:                                                  # look for a new one in the usual place
                x = xs - 0.5 * W
                near = (x * side > 12 + 1.0 * ys) & (x * side < 62 + 2.3 * ys)
            if near.sum() >= 12:
                a, b = ys[near].astype(float), xs[near].astype(float)
                # A single dash says little about the direction, so the horizon counts as extra points on the line.
                extra = len(a) // 2
                a = np.append(a, np.full(extra, (self.HORIZON - self.LOOK) * H))
                b = np.append(b, np.full(extra, 0.5 * W))
                self.sums[side] += (1 - self.keep) * np.array([[len(a), a.sum(), (a * a).sum()], [b.sum(), (a * b).sum(), 0]])
                self.age[side] = 0
            (n, sy, syy), (sx, sxy, _) = self.sums[side]
            d = n * syy - sy * sy
            if n > 3 and d > 40 * n * n * 0.25:
                slope = (n * sxy - sx * sy) / d
                self.line[side] = ((sx - slope * sy) / n, slope)
        if max(self.age.values()) > self.fps:
            return None
        middle = (self.line[-1][0] + self.line[1][0]) / 2
        return math.degrees(math.atan((middle - W / 2) / FOCAL))


def crop(w, h):
    """The part of the video with the same shape as the training pictures."""
    if w / h > RATIO:
        cw = int(h * RATIO)
        return (w - cw) // 2, 0, cw, h
    ch = int(w / RATIO)
    return 0, (h - ch) // 2, w, ch


def find_ffmpeg():
    """The program that writes the finished video: the installed one, or the one that comes with imageio-ffmpeg."""
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        sys.exit("One part is missing. Please run:   pip install imageio-ffmpeg")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--out")
    p.add_argument("--model", default=str(HERE / "page" / "model_int8.onnx"))
    p.add_argument("--fps", type=float, help="frames per second, if the file doesn't know")
    p.add_argument("--seconds", type=float, default=1e9)
    p.add_argument("--cores", type=int, default=2)
    args = p.parse_args()
    if not Path(args.video).is_file():
        sys.exit(f"There is no file {args.video}\nCheck the name, or try the example:   python drive.py example_drive.mp4")
    ffmpeg = find_ffmpeg()
    o = ort.SessionOptions()
    o.intra_op_num_threads = args.cores
    net = ort.InferenceSession(args.model, o, providers=["CPUExecutionProvider"])
    film = cv2.VideoCapture(args.video)
    if not film.isOpened() or film.get(3) < 1:
        sys.exit(f"{args.video} can't be read as a video. Try an .mp4 or .mov file.")
    fps = args.fps or film.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(film.get(3)), int(film.get(4))
    x0, y0, cw, ch = crop(w, h)
    out = args.out or str(Path(args.video).with_suffix("")) + "_painted.mp4"
    writer = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt",
                               "yuv420p", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", out], stdin=subprocess.PIPE)
    lane, rows, clock = Lane(fps), [], dict(prepare=0.0, model=0.0, paint=0.0)
    colors = PAINT_RGB[:, ::-1].copy()
    n = 0
    while n < args.seconds * fps:
        ok, frame = film.read()
        if not ok:
            break
        t0 = time.perf_counter()
        part = frame[y0:y0 + ch, x0:x0 + cw]
        small = cv2.cvtColor(cv2.resize(part, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        scores = net.run(None, {"image": small.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        t2 = time.perf_counter()
        classes = scores.argmax(0).astype(np.uint8)
        angle = lane.update(classes)
        color = cv2.resize(colors[classes], (cw, ch), interpolation=cv2.INTER_NEAREST)
        cover = cv2.resize(PAINT_ALPHA[classes], (cw, ch), interpolation=cv2.INTER_LINEAR)
        part[:] = cv2.blendLinear(part, color, 1 - cover, cover)
        if angle is not None:
            y, k = lane.LOOK * H, ch / H
            mid = [(lane.line[-1][0] + lane.line[1][0]) / 2 + (lane.line[-1][1] + lane.line[1][1]) / 2 * d for d in (0, 0.12 * H)]
            pts = [(int(x0 + m * k * (cw / ch) / (W / H)), int(y0 + (y + d) * k)) for m, d in zip(mid, (0, 0.12 * H))]
            cv2.line(part, (pts[0][0] - x0, pts[0][1] - y0), (pts[1][0] - x0, pts[1][1] - y0), (255, 255, 255), max(2, h // 150), cv2.LINE_AA)
            cv2.circle(part, (pts[0][0] - x0, pts[0][1] - y0), h // 70, (255, 255, 255), -1, cv2.LINE_AA)
        t3 = time.perf_counter()
        writer.stdin.write(frame.tobytes())
        for key, d in zip(clock, (t1 - t0, t2 - t1, t3 - t2)):
            clock[key] += d
        share = np.bincount(classes.ravel(), minlength=5) / classes.size
        rows.append([n, round(n / fps, 3), "" if angle is None else round(angle, 3), *share[[ROAD, LANE, CAR]].round(4)])
        n += 1
    writer.stdin.close()
    writer.wait()
    if not n:
        sys.exit("The video has no pictures.")
    with open(Path(out).with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([["frame", "second", "lane_middle_degrees", "road", "lane_line", "car"], *rows])
    ms = {k: round(1000 * v / n, 1) for k, v in clock.items()}
    print(f"Done: {n} pictures at {1000 / sum(ms.values()):.1f} per second (prepare {ms['prepare']}, network {ms['model']}, "
          f"paint {ms['paint']} milliseconds each)\nYour painted video: {out}")


if __name__ == "__main__":
    main()
