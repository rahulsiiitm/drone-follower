<p align="center">
  <a href="https://raw.githubusercontent.com/rahulsiiitm/drone-follower/main/docs/media/hud-forest.avif"><picture>
    <source type="image/avif" srcset="docs/media/hud-forest.avif">
    <img src="docs/media/hud-forest.webp" alt="Live HUD holding a lock on a drone in front of a forest" width="100%">
  </picture></a>
</p>

<h1 align="center">Drone Follower</h1>

<p align="center"><strong>The onboard eye of a follower drone: it finds another drone, locks on by itself and holds the lock.</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Jetson-Orin%20Nano%20Super-76B900" alt="Jetson Orin Nano Super">
  <img src="https://img.shields.io/badge/Detector-YOLO26s-orange" alt="YOLO26s detector">
  <img src="https://img.shields.io/badge/Inference-TensorRT-76B900" alt="TensorRT inference">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/Status-research%20prototype-yellow" alt="Research prototype">
</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/rahulsiiitm/drone-follower/main/docs/media/hud-forest.avif"><strong>Watch the demo</strong></a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/RUNBOOK.md">Runbook</a>
</p>

---

Drone Follower watches a camera, finds a drone against forest, sky or hills, locks on without a drawn box, and shows
direction, size and lock state on a live HUD. The whole app runs on a Jetson Orin Nano Super at 29 pictures per second
from a 4K clip.

Later it is meant to follow a leader drone at a safe distance. Movement is switched off today, **nothing here has
flown**, and no contact or terminal logic is included, by design.

## Contents
- [Features](#features)
- [Demo](#demo)
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Run on the Jetson](#run-on-the-jetson)
- [Configuration](#configuration)
- [Train the detector](#train-the-detector)
- [Project layout](#project-layout)
- [Safety](#safety)
- [Known limits](#known-limits)
- [Roadmap](#roadmap)
- [Licence](#licence)

## Features

| | |
| --- | --- |
| **Finds drones by itself** | Searches the whole picture, confirms what is clear or moves against the background, and locks on if there is exactly one drone |
| **Holds the lock** | A tracker follows every picture, and the detector corrects position and size many times a second so the lock does not drift onto a tree |
| **Finds it again** | After a short loss it takes the same drone back, if no other one was about. Otherwise the operator chooses |
| **Ignores birds** | The detector also knows birds, airplanes and helicopters, so they are rarely taken for drones (0.2% of birds in the test) |
| **Live HUD** | Direction, confidence, trail and gap since the lock, in the browser, for up to 3 people. It cannot send a command |
| **Edge inference** | Two TensorRT engines built on the board and checked against the original model |
| **Safety first** | Hard stand-off floor, Hold on target loss, the pilot's radio always wins, Stop is never rejected |

## Demo

The clip at the top is the app itself, live on a recorded video: found and locked after 0.4 s, held to the end.
[Download (MP4, 1080p)](https://raw.githubusercontent.com/rahulsiiitm/drone-follower/main/docs/media/hud-forest.mp4)

<p align="center">
  <a href="https://raw.githubusercontent.com/rahulsiiitm/drone-follower/main/docs/media/hud-river.avif"><picture>
    <source type="image/avif" srcset="docs/media/hud-river.avif">
    <img src="docs/media/hud-river.webp" alt="Losing and finding a tiny drone again" width="100%">
  </picture></a>
</p>

*A harder clip: the drone flies away until it is only a few pixels wide. The lock is lost for about 2.4 seconds, the HUD
says so, and the drone is found again without help. [Download (MP4, 1080p)](https://raw.githubusercontent.com/rahulsiiitm/drone-follower/main/docs/media/hud-river.mp4)*

![Control page: live with the lock, and frozen to draw a box](docs/media/control-page.jpg)

*The control page, for one operator at a time. Tap a found drone, or freeze the picture and draw a box; the lock is then
brought from the frozen picture to the present.*

### Reading the HUD

| Shown | Meaning |
| --- | --- |
| Orange frame | The lock, with the detector's confidence. `HOLD`: not seen by the detector for 0.3 s, the tracker holds it |
| Scale on top | Where the drone is, in degrees left or right of the camera axis |
| `GAP` | Distance compared with the moment of the lock, from its width in the picture. x1.20 is 20% farther away |
| White line | Where the drone flew in the last seconds, fixed to the landscape |
| `NO LIVE PICTURE` | The connection or the camera stopped. An old picture is never shown as live |

## Results

**Detector**, on 3,321 test pictures at confidence 0.25:

| | First model | Now |
| --- | --- | --- |
| Drones found | 76.7% | **90.1%** |
| Found boxes that are right | 84.4% | **93.2%** |
| Tiny drones found (up to 16 px) | 55.9% | **86.6%** |
| Birds taken for drones | 0.2% | 0.2% |
| Pictures with a false alarm | 1.6% | 1.2% |

It stays between 85 and 90% in simulated low light, fog, rain, noise, glare and blur.

**On the Jetson Orin Nano Super**, at 25 W:

| | |
| --- | --- |
| Whole app on a 4K clip, decoded on the board | 29 pictures per second |
| Picture received to lock updated | 10 ms typical, 95% within 25 ms |
| Lock accepted on the forest clip | 99% of pictures |
| Lock engine, 640 x 640 | 62 to 74 looks per second (16 ms, against 33 ms for the same model in PyTorch) |
| Search engine, 1280 x 736 | 28 to 40 looks per second |
| GPU load | 31 to 42%, about 3 GB of memory still free |

<details>
<summary><strong>Following, in simulation only</strong></summary>

Synthetic render, 640x480, 30 fps, 0.05 s image and 0.10 s command latency. The leader is 0.6 m wide, desired separation
3.0 m, minimum stand-off 2.0 m. True centre distance after settling:

| Scenario | Outcome |
| --- | --- |
| `straight` (0.8 m/s) | Settles at about 3.5 m, always inside the 2 to 4 m band, range within about 3% of truth |
| `circle` | 3.3 to 4.0 m, always inside the band |
| `stop_go` | 2.09 to 4.1 m, 95.7% inside the band, floor never violated |
| `scale_error` (leader width assumed 25% too large) | True gap shrinks to 2.6 to 4.0 m: range is only as good as the assumed width |
| `camera_dropout` (3 s) | Hold within 0.4 s, found again later, did not resume without a new Follow |
| `vanish` (leader disappears) | Hold through the appearance check |
| `no_select` | Zero motion |

- **OpenCV's CSRT tracker does not update the box size as the leader gets closer.** Size-based range froze at about 6 m
  while the true gap closed to 0.9 m. A multi-scale template refinement and a braking envelope in the controller fix it.
- **A moving leader leaves a steady offset** (leader speed / kp), because the controller is proportional. It stayed
  inside the band here.
- **The simulation proves logic and sign conventions, not real-world perception.** Rendered drones are easy.

</details>

## How it works

```mermaid
flowchart LR
    CAM[Camera or clip] --> CAP[capture<br/>frame ids, times, history]
    CAP --> TRK[tracking<br/>every picture]
    CAP --> SEA[search<br/>whole picture]
    CAP --> DET[detector<br/>close look at the lock]
    SEA -- exactly one drone --> TRK
    DET -- corrects place and size --> TRK
    TRK --> EST[estimation<br/>Kalman filter, range]
    EST --> WEB[web<br/>HUD and control page]
    EST --> SUP[supervisor<br/>who may do what]
    SUP --> CTL[controller<br/>limits, stand-off floor]
    CTL -.off by default.-> MAV[mavlink_link<br/>Pixhawk]
    MAV -- armed, mode, altitude, battery --> SUP
```

The tracker (CSRT) gives a position in every picture but has no confidence of its own, so the detector has to confirm
the lock again and again. Simulation and live run share the same code.

The app is always in one of seven states: preview, tracking, ready, following, hold, manual or fault. Every run is logged.

## Quick start

You need Python 3.12. Everything lives in a `.venv` inside the project folder.

**1. Clone:**

```bash
git clone https://github.com/rahulsiiitm/drone-follower.git
cd drone-follower
```

**2. Set up and activate the environment** on Linux:

```bash
bash setup.sh
source .venv/bin/activate
```

or on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
.\.venv\Scripts\Activate.ps1
```

**3. Run the simulation.** It needs no camera, model or drone:

```bash
python -m sim.closed_loop --all
```

**4. Run the app on a clip or a webcam**, then open `http://127.0.0.1:8000` (the HUD is at `/hud`):

```bash
python -m app.main --config configs/bench.yaml --source clip.mp4     # tracker alone, no model needed
python -m app.main --config configs/pc-eye.yaml --source clip.mp4    # search and lock, needs the model and a GPU
python -m app.main --config configs/pc-eye.yaml --source 0           # the same with a webcam
```

The trained model is **not in this repository**. `pc-eye.yaml` expects it at `models/drone.pt` and also needs the extras
in [requirements-train.txt](requirements-train.txt), which lists the install steps. Without a model there is no automatic
search, and far or small targets get lost.

| Command | What it does |
| --- | --- |
| `python -m pytest tests -q` | Runs all tests |
| `python -m pytest tests -q -m "not slow"` | Skips the simulations |
| `python -m sim.closed_loop --scenario straight` | Runs one simulated scenario |
| `python -m sim.fake_pixhawk` | Stands in for a Pixhawk on `tcp:127.0.0.1:5760` |

## Run on the Jetson

JetPack 7.2, Ubuntu 24.04. One package holds the code and the model. One script installs everything, builds the two
TensorRT engines on the board and checks them against the original model.

```bash
python -m tools.make_jetson_package     # on the PC, writes dist/drone-follower-jetson.tar.gz
bash deploy/jetson_setup.sh             # on the Jetson, in the unpacked folder
.venv/bin/python -m app.main --config configs/jetson-eye.yaml     # the eye alone: nothing can move
```

The [runbook](docs/RUNBOOK.md) goes step by step through camera, Pixhawk and bench test.

**Hardware:** S500 quad, Pixhawk 2.4.8, ELRS receiver, 433 MHz telemetry, M8N GPS, Jetson Orin Nano Super 8 GB, IMX477
CSI camera.

## Configuration

| File | Use it for |
| --- | --- |
| `configs/pc-eye.yaml` | PC with a GPU and the model: search, lock and HUD |
| `configs/bench.yaml` | PC without the model: tracker and page only |
| `configs/jetson-eye.yaml` | Jetson, the eye alone. No Pixhawk, nothing can move |
| `configs/jetson-bench.yaml` | Jetson with a Pixhawk, propellers off. Never sends a movement command |
| `configs/jetson.yaml` | All settings. Its safety flags ship as `false` |
| `configs/simulation.yaml` | The closed-loop simulation |

The values are starting experiments, not flight-approved parameters.

## Train the detector

YOLO26s with five classes: drone, bird, airplane, helicopter and other. Only drones reach the app. The dataset has 30,637
pictures from Seraphim, MBAOD, AOD-4 and Purdue, cleaned of duplicates, wrong labels and drones nobody can see. It is
split by video, so no clip is in two parts.

```bash
python -m tools.build_detector_dataset     # build the dataset from the downloaded sources
python -m tools.train_detector --data datasets/drone5c/drone.yaml
python -m tools.eval_detector --weights runs/detect/drone/weights/best.pt --split test
```

![Training curves](docs/media/training.png)

## Project layout

```text
app/                  the app
├── capture.py        camera or clip, frame ids and times
├── search.py         finds drones in the whole picture
├── detection.py      YOLO detector, close look at the lock
├── tracking.py       CSRT tracker with scale refinement
├── estimation.py     Kalman filter
├── ranging.py        approximate range from the leader's width
├── supervisor.py     states, and who may do what
├── controller.py     speed limits and stand-off floor
├── mavlink_link.py   Pixhawk link
├── web.py, hud.py    control page and HUD
└── runtime.py        wires it all together
web/                  control page and HUD, fonts included, no internet needed
configs/              one file per way of running
sim/                  closed-loop simulation and a stand-in for the Pixhawk
tools/                dataset, training, evaluation, engines, calibration, range check
deploy/               setup and service files for the Jetson
docs/                 runbook and media
tests/                more than 250 automatic tests
```

## Safety
- **Movement is off by default**, and always off in `bench` and `replay` modes. Flight mode refuses to start until a
  human has set `flight_reviewed: true`, and refuses to move until `mavlink_encoding_verified: true`.
- **Follow is a separate command.** It is refused unless telemetry is fresh and the drone is armed, in GUIDED, high
  enough, and has GPS and battery.
- **Lost target or old data means Hold.** Going on always needs a new Follow.
- **The pilot's radio always wins**, and Stop is never rejected.
- **The stand-off floor is hard.** The controller never commands a distance below `min_standoff_m`.
- **The web page has no password.** Use it only on a network you trust.

## Known limits
- **Not flown.** Following exists in simulation only, and the velocity commands are not verified on the Pixhawk's
  firmware.
- **Tested on recorded video only.** The IMX477 camera is not connected yet.
- **Range is approximate.** It comes from the leader's known width (`Z = fx*L/w_px`), and the camera is not calibrated
  yet, so angles and range are not metric. The 2 to 4 m band is not guaranteed.
- **Real use is harder than the test pictures**, which are mostly filmed from the ground. On five test videos with very
  distant drones the lock was held in 30, 46, 95, 20 and 88% of looks.
- **Some drones are missed**: white fixed-wing drones over ground, and quads of only a few dots.
- **Bare trees can make the box much too big.**
- **A hand-drawn box must contain a drone the detector knows**, otherwise the lock is refused.
- **The lock was tuned on the forest clip above**, so other footage may score lower.

## Roadmap
- [x] Detector trained and measured
- [x] Automatic search, lock and re-find on recorded clips
- [x] Live HUD and control page
- [x] Jetson Orin Nano Super with TensorRT
- [ ] IMX477 camera on the Jetson
- [ ] Camera calibration and range check against measured distances
- [ ] Training on own footage from the real camera
- [ ] Velocity commands verified in SITL on the Pixhawk's firmware

### Before any flight
These checks come first, in this order:

- **A.** Perception on recorded video
- **B.** Camera timing and latency, measured from capture to process, and calibration
- **C.** Range against independent distances
- **D.** Frame and time conventions
- **E.** Simulation (done in part)
- **F.** Bench test with propellers off
- **G.** Staged flight: hover and track, yaw only, then low-speed translation

Also pending: Pixhawk firmware check, a 19 V boost supply for the Jetson (a step-down UBEC from 4S is not suitable),
payload and hover margin, DGCA rules and an RC kill switch.

## Licence
[MIT](LICENSE) for the code in this repository. Other parts keep their own terms:

| Part | Terms |
| --- | --- |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), installed separately for the detector | AGPL-3.0 |
| Fonts in `web/fonts/` | SIL Open Font License 1.1 |
| Test photo `models/check.jpg`, from [BLM drone training](https://commons.wikimedia.org/wiki/File:BLM_drone_training_%2834216006294%29.webm) | Public domain |
| Training datasets, not included | Set by their publishers |

Created by [Rahul Sharma](https://github.com/rahulsiiitm), IIIT Manipur.
