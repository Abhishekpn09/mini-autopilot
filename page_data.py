"""Step 6: collect everything the page shows.   python page_data.py my_drive.mp4 my_drive_painted.mp4 --start 14 --seconds 26"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from export import session
from samples import save

HERE = Path(__file__).parent
SAMPLES = [("218", "Busy road with a motorbike"), ("556", "Truck on the motorway"), ("175", "Traffic in the evening"),
           ("837", "City at dusk"), ("744", "Waiting at night"), ("914", "Motorway at night")]
NIGHTS = [("744", "City at night, seen by the network"), ("914", "Motorway at night, seen by the network")]
FAILS = [("936", "The car transporter on the left is mostly missed"), ("847", "Boxes with gas bottles are taken for cars")]
FAIL_TEXT = ("Unusual things confuse it, and so do wipers and glare. Lane lines are the weakest part: they are only a few pixels "
             "wide, so being off by one pixel already costs a lot.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("film")
    p.add_argument("painted")
    p.add_argument("--fps", type=float, default=20)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=26)
    a = p.parse_args()
    names = (HERE / "data" / "test_names.txt").read_text().split("\n")
    net = session(HERE / "page" / "model_int8.onnx")
    for i, _ in SAMPLES + FAILS:
        save(net, names[int(i)], i)
    cut = f"trim={a.start}:{a.start + a.seconds},setpts=PTS-STARTPTS,crop=1164:760:0:0,scale=800:522"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-r", str(a.fps), "-i", a.film, "-i", a.painted, "-filter_complex",
                    f"[0]{cut}[a];[1]{cut}[b];[a][b]vstack", "-an", "-c:v", "libx264", "-crf", "25", "-preset", "slow", "-pix_fmt",
                    "yuv420p", "-movflags", "+faststart", str(HERE / "page" / "drive.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "6", "-i", str(HERE / "page" / "drive.mp4"), "-frames:v", "1", "-q:v", "4",
                    str(HERE / "page" / "drive_still.jpg")], check=True)
    rows = list(csv.DictReader(open(Path(a.painted).with_suffix(".csv"))))
    angle = np.array([float(r["lane_middle_degrees"] or "nan") for r in rows])
    angle -= np.nanmedian(angle)                              # the camera doesn't point exactly forward
    angle = angle[int(a.start * a.fps):int((a.start + a.seconds) * a.fps)]
    pack = lambda s: [{"file": i, "label": t} for i, t in s]
    data = {"scores": {k: v for k, v in json.loads((HERE / "outputs/scores.json").read_text()).items() if k != "confusion"},
            "speed": json.loads((HERE / "outputs/speed.json").read_text()), "samples": pack(SAMPLES), "nights": pack(NIGHTS),
            "fails": pack(FAILS), "fail_text": FAIL_TEXT, "angle_fps": a.fps,
            "angles": [None if np.isnan(x) else round(float(x), 2) for x in angle],
            "model_bytes": (HERE / "page" / "model_int8.onnx").stat().st_size}
    (HERE / "page" / "data.js").write_text("window.DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print("page ready")
