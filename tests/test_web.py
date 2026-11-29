import os

import numpy as np
from fastapi.testclient import TestClient

from app.config import load_config
from app.mavlink_link import DryRunLink
from app.recorder import Recorder
from app.runtime import Runtime
from app.types import Frame
from app.web import create_app

INDEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "index.html")


def make():
    cfg = load_config(None, {"mode": "bench"})
    rt = Runtime(cfg, DryRunLink(), Recorder(None))
    img = np.full((480, 640, 3), 120, np.uint8)
    img[200:260, 280:360] = 20
    rt.on_frame(Frame(7, rt.clock(), img))
    return rt, TestClient(create_app(rt, INDEX))


def test_control_requires_active_client_and_selection_is_frame_aware():
    rt, c = make()
    body = {"request_id": "req-0001", "frame_id": 7, "rect": [0.42, 0.40, 0.14, 0.15]}
    assert c.post("/target", json=body).status_code == 403            # no hello yet
    cid = c.post("/hello").json()["client_id"]
    assert c.post("/hello").status_code == 409                        # one active control client only
    h = {"X-Client-Id": cid}
    assert c.get("/snapshot").headers["x-frame-id"] == "7"
    bad = c.post("/target", json={**body, "request_id": "req-0002", "frame_id": 999}, headers=h).json()
    assert not bad["ok"] and "frame_not_in_history" in bad["error"]   # never applied to a different frame
    ok = c.post("/target", json=body, headers=h).json()
    assert ok["ok"]
    again = c.post("/target", json=body, headers=h).json()
    assert again == ok                                                # idempotent by request_id
    st = c.get("/status", headers=h).json()
    assert st["state"] == "tracking" and st["movement_enabled"] is False
    # follow before READY is rejected and never claims success
    f = c.post("/follow", json={"request_id": "req-0003", "session_id": ok["session_id"], "target_id": ok["target_id"]}, headers=h).json()
    assert not f["ok"]
    assert c.post("/stop", json={"request_id": "req-0004"}, headers=h).json()["ok"]


def test_cross_origin_control_rejected():
    rt, c = make()
    cid = c.post("/hello").json()["client_id"]
    r = c.post("/stop", json={"request_id": "req-0009"}, headers={"X-Client-Id": cid, "Origin": "http://evil.example"})
    assert r.status_code == 403
