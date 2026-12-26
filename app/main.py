"""Entry point: python -m app.main --config configs/bench.yaml [--source video.mp4]"""
import argparse
import os
import time

import uvicorn

from .capture import CaptureService, opencv_problems
from .config import load_config
from .mavlink_link import DryRunLink, MavlinkLink
from .recorder import Recorder, VideoRecorder
from .runtime import Runtime
from .search import settings as search_settings
from .web import create_app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bench.yaml")
    ap.add_argument("--source", default=None, help="camera index, device path or video file (replay)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    src = a.source if a.source is not None else cfg["camera"]["source"]
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    d = cfg["detector"]
    if d["enabled"] and not d["weights"]:
        print("WARNING: detector.enabled but no detector.weights set: running tracker-only (far/small targets will be lost)")
    if d["enabled"] and d["weights"] and not os.path.exists(d["weights"]):
        raise SystemExit("detector.weights not found: " + d["weights"])
    s = search_settings(cfg)
    if d["enabled"] and s["enabled"] and s["weights"] and not os.path.exists(s["weights"]):
        raise SystemExit("search.weights not found: " + s["weights"])
    for problem in opencv_problems(src):
        raise SystemExit(problem)
    run = os.path.join(cfg["log_dir"], time.strftime("run-%Y%m%d-%H%M%S"))
    rec = Recorder(run + ".jsonl")
    link = MavlinkLink(cfg) if cfg["mode"] == "flight" or cfg["mavlink"]["connect"] else DryRunLink()
    rt = Runtime(cfg, link, rec)
    if cfg["video"]["record"]:
        rt.video = VideoRecorder(run + ".mjpeg", rec, cfg["video"]["jpeg_quality"], cfg["video"]["min_free_gb"])
    cam = CaptureService(src, rt.on_frame, cfg["camera"]["width"], cfg["camera"]["height"], cfg["camera"]["fps"])
    cam.start()
    rt.start_control_thread()
    print("mode=%s movement_enabled=%s" % (cfg["mode"], cfg["movement_enabled"]))
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app = create_app(rt, os.path.join(here, "web", "index.html"))
    try:
        uvicorn.run(app, host=cfg["web"]["host"], port=cfg["web"]["port"], log_level="warning",
                    ws_per_message_deflate=False)       # pictures are packed already
    finally:
        cam.stop(); rt.shutdown()


if __name__ == "__main__":
    main()
