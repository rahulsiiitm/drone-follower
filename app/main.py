"""Entry point: python -m app.main --config configs/bench.yaml [--source video.mp4]"""
import argparse
import os
import time

import uvicorn

from .capture import CaptureService
from .config import load_config
from .mavlink_link import DryRunLink, MavlinkLink
from .recorder import Recorder
from .runtime import Runtime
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
    rec = Recorder(os.path.join(cfg["log_dir"], time.strftime("run-%Y%m%d-%H%M%S.jsonl")))
    link = MavlinkLink(cfg) if cfg["mode"] == "flight" else DryRunLink()
    rt = Runtime(cfg, link, rec)
    cam = CaptureService(src, rt.on_frame, cfg["camera"]["width"], cfg["camera"]["height"], cfg["camera"]["fps"])
    cam.start()
    rt.start_control_thread()
    print("mode=%s movement_enabled=%s" % (cfg["mode"], cfg["movement_enabled"]))
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app = create_app(rt, os.path.join(here, "web", "index.html"))
    try:
        uvicorn.run(app, host=cfg["web"]["host"], port=cfg["web"]["port"], log_level="warning")
    finally:
        cam.stop(); rt.shutdown()


if __name__ == "__main__":
    main()
