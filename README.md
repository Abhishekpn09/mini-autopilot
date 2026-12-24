# Mini Autopilot: what does a self-driving car see?

A neural network gives every pixel of a dashcam picture a meaning: **road**, **lane line**, **cars and people**, or everything else. That is the first step of self-driving. I trained it on 8,911 street pictures from comma.ai, tested it on 977 it had never seen, and made it fast enough to run without a graphics card, even inside a web browser.

![The network on a real drive in California](images/drive.gif)

Blue is road, yellow is a lane line, red means cars and people. The white line points to the middle of the lane.

**Video (2 minutes, with sound):** [download mini_autopilot_explained.mp4](https://github.com/Abhishekpn09/mini-autopilot/raw/main/video/mini_autopilot_explained.mp4)

> This is a learning project. It must never control a real car.

## Results

Scored on 977 unseen pictures, at the original picture size.

| Class | IoU, all pictures | Bright pictures (595) | Dark pictures, mostly night (155) |
|---|---:|---:|---:|
| Road | **89.6%** | 90.3% | 88.6% |
| Lane lines | **42.2%** | 41.6% | 44.9% |
| Cars and people | **81.2%** | 83.7% | 70.0% |
| Everything else | 97.0% | 97.3% | 96.3% |
| My own car (bonnet, dashboard) | 97.4% | 97.6% | 96.7% |
| **Average (mean IoU)** | **81.5%** | 82.1% | 79.3% |

The remaining 227 pictures lie in between.

![The network on street pictures](images/examples.jpg)

### Why not just accuracy?

A lazy program that always paints the same picture and **never finds a single car or lane line** still gets **88% of all pixels right**, because most of a street picture is sky, trees and your own car. So every class gets its own score, IoU: of all pixels that are a car or were painted as a car, how many match?

![A lazy program gets 88 percent of the pixels right](images/lazy.png)

### Speed

The network alone, on two processor cores without a graphics card:

| Version | Pictures per second | Mean IoU | Size |
|---|---:|---:|---:|
| PyTorch | 7.2 | 81.5% | 50 MB |
| ONNX Runtime | 10.4 | 81.5% | 50 MB |
| **ONNX Runtime, 8-bit numbers** | **30.3** | **81.3%** | **13 MB** |

4.2 times as fast for 0.2 points less score. The complete video tool, with reading, painting and lane signal, reached 17 pictures per second on the same computer.

## Try it

### In the browser, with your own photo

The network runs on your device and the photo never leaves it.

```bash
git clone https://github.com/Abhishekpn09/mini-autopilot.git
cd mini-autopilot
python3 -m http.server 8000 -d page
```

Then open http://localhost:8000. (Opening the file directly doesn't work, because browsers block loading the network that way.)

![The interactive page](images/page.png)

### On your own video

Film in landscape through the windscreen, camera level, from the passenger seat or a fixed holder. Never use a phone in your hand while driving.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy opencv-python-headless onnxruntime imageio-ffmpeg
python drive.py example_drive.mp4              # try the example first: writes example_drive_painted.mp4
python drive.py ~/Downloads/your_video.mp4     # then your own video, with its real file name
```

The painted video lands next to the original, together with a table of the lane signal.

## How it works

```mermaid
flowchart LR
  A[comma10k<br>9,888 painted pictures] --> B[prepare.py<br>color to class number]
  B --> C[train.py<br>U-Net, 7 rounds]
  C --> D[evaluate.py<br>IoU per class, day and night]
  C --> E[export.py<br>ONNX, 8-bit]
  E --> F[drive.py<br>video and lane signal]
  E --> G[page/<br>runs in the browser]
```

**Data.** [comma10k](https://github.com/commaai/comma10k) holds real dashcam pictures in which people painted every pixel. I use the split comma.ai suggests: pictures whose number ends in 9 are only for testing. I also searched for near-copies between training and test pictures; the most similar pairs were clearly different roads.

![Pictures and their painted labels](images/labels.png)

**Network.** A U-Net from [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) with a ResNet-18 as its first half, which had already learned to see from ImageNet photos. It has 12.5 million numbers and looks at pictures of 416 × 320 pixels.

**Training.** Three rounds on small pictures, then four on the full training size, about 1 hour 55 minutes on two processor cores. Random zoom, mirroring, brightness and blur make every round a bit different. The loss is cross entropy plus Dice. Lane lines are only 0.6% of all pixels, so they count three times as much. The final network is a running average of the last steps.

**Did it just memorise?** No: a sample of 250 training pictures scores 82.3%, the unseen ones 81.5%.

**8-bit version.** The converter looks at 200 training pictures to learn how large the numbers inside the network get, then stores them in 8 bits instead of 32. The last layer stays in full precision.

![Under the hood](images/under_the_hood.png)

**Lane signal.** Two straight lines are fitted to the lane pixels left and right of the car and smoothed over time, because dashed lines come and go. When only a single dash is visible, the horizon helps to keep the direction right. Halfway between them is the middle of the lane, given as an angle.

I compared this angle with the real steering wheel, which was recorded on the test drive. They tend to move together (correlation 0.62), but the road is almost straight and the wheel mostly stays within one degree. So this is a hint, not proof that it could steer.

## Where it fails

![Two mistakes](images/fails.jpg)

- **Unusual vehicles:** the car transporter on the left is mostly missed. In the right picture, boxes with gas bottles are taken for cars.
- **Lane lines:** they are only a few pixels wide in the picture the network sees. Being off by one pixel already costs a lot.
- **Cars at night:** often only the lights are visible.
- **Wipers and glare** hide parts of the road.
- **"Cars and people" is one class** in the data, so it can't tell a pedestrian from a truck.

A real self-driving system also has to know distances and speeds, plan a path, steer, brake and be right almost always.

## Train it yourself

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/commaai/comma10k data/comma10k    # needs about 14 GB of disk space
python prepare.py       # 1. masks to class numbers, training and test split
python train.py         # 2. uses an Apple chip or NVIDIA card if there is one, continues after a stop
python evaluate.py      # 3. IoU per class, by brightness, and the lazy program
python export.py        # 4. ONNX and 8-bit, with speed and score
```

Your scores will differ slightly, because training on another computer is never exactly the same. I trained on a processor only; the Apple and NVIDIA paths are written but not tested.

## What is in here

| Path | What it is |
|---|---|
| `classes.py` | The five classes, their colors, and how pictures are painted |
| `prepare.py`, `train.py`, `evaluate.py`, `export.py` | The four steps |
| `model.py` | The network |
| `drive.py`, `example_drive.mp4` | Paints a video, and 10 seconds to try it with |
| `samples.py`, `page_data.py` | Build the page material |
| `outputs/` | Trained network, all scores, speed, training log |
| `page/` | The interactive page with the 8-bit network |
| `video/`, `images/` | The explanation video and the pictures above |

## Sources

- Pictures: [comma10k](https://github.com/commaai/comma10k), MIT license, © comma.ai
- Test drive: [comma2k19](https://github.com/commaai/comma2k19), MIT license, © 2018 comma.ai
- Browser engine: [ONNX Runtime Web](https://onnxruntime.ai), MIT license
- The license texts are in [THIRD_PARTY.md](THIRD_PARTY.md)

This is an independent project. It is not connected to comma.ai or Tesla.

## Author

Abhishek PN · [LinkedIn](https://www.linkedin.com/in/abhishek-pn) · [GitHub](https://github.com/Abhishekpn09)
