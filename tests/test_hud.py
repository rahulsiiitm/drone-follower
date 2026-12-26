"""The HUD page: picture and marks in one message, for looking only."""
import json
import math
import struct

import cv2
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from app.hud import Gap, HudView, Pace
from app.types import Frame
from tests.test_follow_lock import rig  # noqa: F401
from tests.test_web import INDEX, make


def read(msg):
    n = struct.unpack(">I", msg[:4])[0]
    return json.loads(msg[4:4 + n]), cv2.imdecode(np.frombuffer(msg[4 + n:], np.uint8), cv2.IMREAD_COLOR)


def locked():
    rt, c = make()
    assert rt.select_target(7, (0.42, 0.40, 0.14, 0.15), "req-0001")["ok"]
    return rt, c


def test_picture_and_box_come_together():
    rt, c = locked()
    img = np.full((480, 640, 3), 120, np.uint8)
    img[200:260, 280:360] = 20
    rt.on_frame(Frame(8, rt.clock(), img))
    with c.websocket_connect("/hud/stream") as ws:
        d, pic = read(ws.receive_bytes())
    assert d["frame_id"] == 8 and pic.shape == (480, 640, 3)
    x, y, w, h = d["box"]
    assert abs(x + w / 2 - 0.5) < 0.03 and abs(y + h / 2 - 0.479) < 0.03                 # on the dark target
    assert d["lock"]["gap"] == pytest.approx(1, abs=0.1) and d["state"] in ("locked", "unsure")
    assert d["calibrated"] is False and d["altitude_m"] is None and d["range_m"] is None  # nothing is made up


def test_the_full_picture_is_sent_and_only_once():
    rt, _ = make()
    rt.on_frame(Frame(8, rt.clock(), np.zeros((720, 1280, 3), np.uint8)))
    view = HudView(rt)
    d, pic = read(view.next())
    assert pic.shape == (720, 1280, 3) and d["box"] is None and d["lock"] is None and d["trail"] == []
    assert view.next() is None
    assert read(HudView(rt, width=640).next())[1].shape == (360, 640, 3)


def test_another_site_cannot_watch_and_viewers_are_limited():
    rt, c = make()
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/hud/stream", headers={"Origin": "http://evil.example"}) as ws:
            ws.receive_bytes()
    rt.cfg["web"]["hud_viewers"] = 1
    with c.websocket_connect("/hud/stream") as one:
        one.receive_bytes()
        with c.websocket_connect("/hud/stream") as two:
            with pytest.raises(WebSocketDisconnect) as e:
                two.receive_bytes()
            assert e.value.code == 1013


def test_watching_does_not_take_the_control_or_change_anything():
    rt, c = locked()
    before = {k: v for k, v in rt.status().items() if k in ("state", "session_id", "target_id", "movement_enabled")}
    with c.websocket_connect("/hud/stream") as ws:
        ws.receive_bytes(); ws.send_text("got")
        assert c.post("/hello").status_code == 200                                        # the operator still gets it
    assert before == {k: v for k, v in rt.status().items() if k in before}


def test_the_page_and_its_fonts_need_no_internet():
    _, c = make()
    page = c.get("/hud").text
    assert "/hud/stream" in page and "http://" not in page and "https://" not in page
    assert all(word not in page for word in ("/follow", "/target", "/stop", "/hello", "fetch("))      # no command
    for name in ("jetbrains-mono.woff2", "big-shoulders.woff2"):
        assert name in page and c.get("/hud/fonts/" + name).content[:4] == b"wOF2"
    assert c.get("/hud/fonts/README.md").status_code == 404
    assert "/hud" in open(INDEX, encoding="utf-8").read()


def test_gap():
    g, t = Gap(), 0.0
    assert g.as_dict(0.0) is None
    for i in range(300):                                    # 1 s still, then the drone gets twice as far away in 9 s
        t = i / 30
        far = 1 + max(0, t - 1) / 9
        g.see(t, "a", (0, 0, 80 / far, 30))
    d = g.as_dict(t)
    assert d["gap"] == pytest.approx(2, rel=0.05) and d["locked_s"] == 10.0
    assert d["rate"] == pytest.approx((1 / 9) / 2, rel=0.25)          # opening, as a part of the distance per second
    assert 40 <= len(d["past"]) <= 60 and d["past"][-1][1] == pytest.approx(d["gap"], rel=0.05)
    g.see(t + 3, "a", None)
    assert g.as_dict(t + 3)["gap"] == d["gap"]                         # not sure: the last value stays
    g.see(t + 4, "b", (0, 0, 40, 20))
    assert g.as_dict(t + 4)["gap"] == pytest.approx(1) and len(g.past) == 1


def test_the_trail_stays_on_the_landscape():
    rng = np.random.default_rng(1)
    land = cv2.GaussianBlur(cv2.resize(rng.integers(0, 255, (90, 200, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_CUBIC), (0, 0), 2)
    v = HudView(None)
    for i in range(20):                                     # the camera pans right by 6 px per picture, the drone keeps ahead
        v._trail(land[:, 6 * i:6 * i + 1280], i / 15, (0.5, 0.5, 0.1, 0.05), 1280, 720)
    assert len(v.trail) == 20
    first, last = v.trail[0], v.trail[-1]
    assert last[1] - first[1] == pytest.approx(6 * 19, abs=6) and math.dist(last[2:], first[2:]) < 4
    v._trail(np.zeros((720, 1280, 3), np.uint8), 20 / 15, None, 1280, 720)
    assert v.trail == []                                    # movement unknown: no trail rather than a wrong one


def test_confidence_and_age_of_the_last_look(rig):
    rt, step, select = rig
    box = lambda n: (200 + 2 * n, 200, 30, 12)
    step(0, [box(0)], [box(0)])
    assert rt.hud()["lock"] is None
    assert select(0, box(0))["ok"]
    for n in range(1, 10):
        step(n, [box(n)], [box(n)])
        assert rt.hud()["conf"] == pytest.approx(0.9)
    seen = []
    for n in range(10, 32):                                 # the model does not see it any more
        step(n, [box(n)], [])
        d = rt.hud()
        seen.append((d["conf"] is not None, d["box"] is not None))
    assert seen[0] == (True, True) and seen[12] == (False, True) and seen[-1] == (False, False)   # number, HOLD, no box


def line(mb_s, trip_s, seconds=40, fps=15):
    """A connection as a queue: sizes like those of the forest pictures. Returns the last 20 s: pictures/s, worst trip, widths."""
    now, p, free, answers, due, out = 0.0, Pace(1 / fps, 0.0), 0.0, [], 0.0, []
    while now < seconds:
        while answers and answers[0] <= now:
            p.answered(answers.pop(0))
        if now >= due and p.may_send(now):
            part, less = Pace.LEVELS[p.level]
            free = max(free, now) + 230e3 * part ** 1.7 * (1 + less / 70) / (mb_s * 1e6)
            answers.append(free + trip_s)
            p.sent(now)
            out.append((now, free + trip_s - now, part))
            due = max(due + 1 / fps, now - 1 / fps)
        now += 0.005
    end = [o for o in out if o[0] > seconds - 20]
    return len(end) / 20, max(o[1] for o in end), {o[2] for o in end}


def test_a_near_viewer_gets_the_full_picture():
    fps, trip, parts = line(20, 0.005)
    assert fps > 14 and trip < 0.1 and parts == {1}


def test_a_far_and_slow_viewer_gets_smaller_pictures_but_many_and_soon():
    fps, trip, parts = line(0.65, 0.37)                    # as measured over the internet: it was 2 to 4 a second before
    assert fps > 11 and trip < 1.0 and max(parts) <= 0.6


def test_a_far_but_fast_viewer_gets_them_all():
    fps, trip, parts = line(10, 0.4)
    assert fps > 14 and trip < 0.6 and parts == {1}


def test_a_viewer_who_stops_answering_gets_no_more():
    p = Pace(1 / 15, 0.0)
    n = 0
    for i in range(600):
        if p.may_send(i / 15):
            p.sent(i / 15); n += 1
    assert n <= 3
