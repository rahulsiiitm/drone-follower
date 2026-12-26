"""The camera on the Jetson needs the system's OpenCV. Nothing that is installed may bring another one along."""
import importlib.metadata
import os
import re
import sys
import tarfile
import time
import types
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
import pytest

from app import capture
from app.capture import opencv_problems
from app.config import load_config
from app.search import settings as search_settings
from app.types import Frame
from tools import check_jetson, export_engines, make_jetson_package

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSI = "nvarguscamerasrc ! video/x-raw ! appsink"


def text(name):
    return open(os.path.join(ROOT, name), encoding="utf-8").read()


def names(name):
    lines = [re.split(r"[#\s]", x.strip())[0] for x in text(name).splitlines()]
    return {re.split(r"[<>=!\[]", x)[0].lower() for x in lines if x}


def test_an_opencv_that_cannot_open_the_camera_is_reported(monkeypatch):
    monkeypatch.setattr(capture.cv2, "getBuildInformation", lambda: "  Video I/O:\n    GStreamer:                   NO\n")
    assert len(opencv_problems(CSI)) == 1 and "GStreamer" in opencv_problems(CSI)[0]
    assert opencv_problems("clip.mp4") == [] and opencv_problems(0) == []         # only the CSI camera needs it
    monkeypatch.setattr(capture.cv2, "getBuildInformation", lambda: "    GStreamer:                   YES (1.20.3)\n")
    assert opencv_problems(CSI) == []


def test_an_opencv_without_csrt_is_reported(monkeypatch):
    monkeypatch.delattr(cv2, "TrackerCSRT_create", raising=False)
    monkeypatch.delattr(cv2, "legacy", raising=False)
    assert len(opencv_problems("clip.mp4")) == 1 and "CSRT" in opencv_problems("clip.mp4")[0]


@pytest.mark.parametrize("seconds, problems", [(0.0, 0), (0.15, 1)])
def test_a_model_that_is_too_slow_is_reported(seconds, problems, monkeypatch, tmp_path, capsys):
    class Model:
        def __init__(self, *a):
            pass

        def detect(self, frame):
            time.sleep(seconds)

    monkeypatch.setattr(check_jetson, "YoloDetector", Model)
    (tmp_path / "drone.engine").write_bytes(b"")
    cfg = load_config(None, {"detector": {"enabled": True, "weights": str(tmp_path / "drone.engine")}})
    assert len(check_jetson.slow_models(cfg)) == problems
    assert "looks per second" in capsys.readouterr().out


def test_a_model_that_is_not_there_yet_is_no_problem(monkeypatch, capsys):
    monkeypatch.setattr(check_jetson, "YoloDetector", None)
    cfg = load_config(None, {"detector": {"enabled": True, "weights": "models/not-there.engine"}})
    assert check_jetson.slow_models(cfg) == []                                    # the setup ends with this check
    assert capsys.readouterr().out.count("no engine yet") == 2


def test_no_opencv_comes_from_pip_on_the_jetson():
    assert not [n for n in names("requirements-jetson.txt") if "opencv" in n]
    assert "--no-deps -r requirements-train.txt" in text("deploy/jetson_setup.sh")
    assert names("requirements-train.txt") == {"ultralytics"}


def test_the_jetson_gets_everything_else():
    have = names("requirements-jetson.txt")
    assert {n for n in names("requirements.txt") if "opencv" not in n} <= have
    try:
        needs = importlib.metadata.requires("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("ultralytics is not installed here")
    needs = [r for r in needs if "extra ==" not in r and 'python_version >= "3.11"' not in r]
    needs = {re.split(r"[<>=!; \[]", r)[0].lower() for r in needs}
    assert needs - {"opencv-python", "torch", "torchvision"} <= have


# ---------- the camera ----------
def camera(monkeypatch, pictures, fps=30, size=(720, 1280)):
    class Capture:
        def __init__(self, source, on_frame, *a):
            self.on_frame, self.n = on_frame, 0

        def start(self):
            for i in range(pictures):
                self.on_frame(Frame(i, i / fps, np.zeros((*size, 3), np.uint8)))

        def stop(self):
            pass
    monkeypatch.setattr(check_jetson, "CaptureService", Capture)
    return check_jetson.camera_problems(load_config(os.path.join(ROOT, "configs", "jetson-eye.yaml")), seconds=0, wait_s=0.1)


def test_the_camera_check(monkeypatch):
    assert camera(monkeypatch, 90) == []
    assert "no picture" in camera(monkeypatch, 0)[0]
    assert "instead of 30" in camera(monkeypatch, 90, fps=10)[0]
    assert "640 x 480" in camera(monkeypatch, 90, size=(480, 640))[0]


def test_the_camera_is_asked_for_the_size_that_the_config_says():
    c = load_config(os.path.join(ROOT, "configs", "jetson-eye.yaml"))["camera"]
    assert "width=%d,height=%d,framerate=%d/1" % (c["width"], c["height"], c["fps"]) in c["source"]


def test_a_camera_pipeline_is_not_restarted(monkeypatch):
    """OpenCV stops and starts a GStreamer pipeline for every property that is set."""
    class Video:
        def __init__(self, *a):
            self.sets = []

        def set(self, *a):
            self.sets.append(a)
    monkeypatch.setattr(capture.cv2, "VideoCapture", Video)
    assert capture.CaptureService(CSI, None, 640, 480, 30)._open().sets == []
    assert len(capture.CaptureService(0, None, 640, 480, 30)._open().sets) == 4


# ---------- the engines ----------
@pytest.fixture
def workshop(monkeypatch, tmp_path):
    """export_engines with a pretended TensorRT. seen: what the model and the engines see."""
    seen = {".pt": [(10, 10, 40, 20, 0.8)], ".engine": [(10.5, 10, 40, 20, 0.79)]}
    made = []

    class Yolo:
        def __init__(self, path):
            self.path = path

        def export(self, **a):
            made.append(a)
            out = self.path[:-3] + ".engine"
            open(out, "w").close()
            return out

    class Detector:
        def __init__(self, weights, *a):
            self.kind = os.path.splitext(weights)[1]

        def detect(self, frame):
            return seen[self.kind]

    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "drone.pt").write_bytes(b"model 1")
    monkeypatch.setattr(export_engines, "ROOT", str(tmp_path))
    monkeypatch.setattr(export_engines, "MODEL", str(tmp_path / "models" / "drone.pt"))
    monkeypatch.setattr(export_engines, "YoloDetector", Detector)
    monkeypatch.setattr(export_engines, "alone", lambda work, *a: work(*a))       # another process would not know the pretended ones
    monkeypatch.setitem(sys.modules, "tensorrt", types.SimpleNamespace(__version__="10.3.0"))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Yolo))

    def run():
        made.clear()
        with pytest.raises(SystemExit) as e:
            export_engines.main()
        return e.value.code, [a["imgsz"] for a in made]
    return types.SimpleNamespace(run=run, seen=seen, models=tmp_path / "models")


def test_both_engines_are_made_once(workshop):
    assert workshop.run() == (0, [640, [736, 1280]])
    assert {"drone.engine", "drone-search.engine"} <= {p.name for p in workshop.models.iterdir()}
    assert workshop.run() == (0, [])
    (workshop.models / "drone.pt").write_bytes(b"model 2")
    assert workshop.run() == (0, [640, [736, 1280]])                                     # a new model needs new engines


@pytest.mark.parametrize("sees", [[], [(80, 10, 40, 20, 0.8)], [(10, 10, 40, 20, 0.5)], [(10, 10, 40, 20, 0.8), (200, 10, 40, 20, 0.7)]])
def test_an_engine_that_sees_something_else_is_not_used(workshop, sees, capsys):
    workshop.seen[".engine"] = sees
    assert workshop.run()[0] == 1 and "PROBLEM" in capsys.readouterr().out
    assert [p.name for p in workshop.models.iterdir()] == ["drone.pt"]


def test_an_engine_whose_making_is_killed_is_reported_and_leaves_nothing(workshop, monkeypatch, capsys):
    def killed(*a):
        raise BrokenProcessPool()
    monkeypatch.setattr(export_engines, "alone", killed)
    assert workshop.run() == (1, []) and "memory" in capsys.readouterr().out
    assert [p.name for p in workshop.models.iterdir()] == ["drone.pt"]


def test_each_step_has_a_process_of_its_own_and_a_kill_is_noticed():
    assert export_engines.alone(os.getpid) != os.getpid()
    with pytest.raises(BrokenProcessPool):
        export_engines.alone(os._exit, 9)


def test_half_precision_is_made_node_by_node(workshop, monkeypatch):
    """All layers at once need more memory than the Jetson has, for pictures of 1280 px."""
    asked = []
    autocast = types.SimpleNamespace(convert_to_mixed_precision=lambda *a, **k: asked.append(k))
    for name, module in (("modelopt", types.SimpleNamespace()), ("modelopt.onnx", types.SimpleNamespace(autocast=autocast))):
        monkeypatch.setitem(sys.modules, name, module)
    export_engines.export(str(workshop.models / "drone.pt"), 1280, 0)
    autocast.convert_to_mixed_precision("drone.onnx", keep_io_types=True)
    assert asked == [{"keep_io_types": True, "calibrate_per_node": True}]


def test_the_app_uses_the_engines_that_are_made():
    for name in ("jetson-eye.yaml", "jetson-bench.yaml"):
        cfg = load_config(os.path.join(ROOT, "configs", name))
        assert export_engines.wanted(cfg) == [(os.path.join(ROOT, "models/drone.engine"), 640), (os.path.join(ROOT, "models/drone-search.engine"), [736, 1280])]


def test_the_search_engine_has_the_shape_of_the_camera_picture():
    """An engine takes one size only: what the picture does not fill is padding, and costs the same time."""
    cfg = load_config(os.path.join(ROOT, "configs", "jetson-eye.yaml"))
    (h, w), c = search_settings(cfg)["imgsz"], cfg["camera"]
    assert h % 32 == w % 32 == 0 and 0 <= h - w * c["height"] / c["width"] < 32


def test_the_eye_alone_needs_no_pixhawk_and_cannot_move():
    cfg = load_config(os.path.join(ROOT, "configs", "jetson-eye.yaml"), {"movement_enabled": True, "mavlink_encoding_verified": True})
    assert cfg["mode"] == "bench" and not cfg["mavlink"]["connect"] and not cfg["movement_enabled"]


# ---------- the package ----------
def test_the_package_has_what_the_jetson_needs_and_nothing_private(tmp_path):
    if not os.path.isdir(os.path.join(ROOT, ".git")):
        pytest.skip("packages are made from the repository")
    (tmp_path / "best.pt").write_bytes(b"model")
    make_jetson_package.build(str(tmp_path / "best.pt"), str(tmp_path / "p.tar.gz"))
    with tarfile.open(tmp_path / "p.tar.gz") as tar:
        files = {m.name.split("/", 1)[1]: m for m in tar.getmembers()}
        assert {"app/main.py", "configs/jetson-eye.yaml", "models/drone.pt", "models/check.jpg", "tools/export_engines.py", "VERSION"} <= set(files)
        assert not [n for n in files if n.split("/")[0] in ("recordings", "datasets", "runs") or n.startswith((".", "docs/media/")) or n.endswith(".pyc")]
        assert [n for n in files if "/" not in n and n.endswith(".md")] == ["README.md"]
        assert files["deploy/jetson_setup.sh"].mode & 0o111
        assert b"\r" not in tar.extractfile(files["deploy/jetson_setup.sh"]).read()
