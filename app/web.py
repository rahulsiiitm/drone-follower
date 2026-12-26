"""Local control/preview API. This is an aircraft command interface: one active client, validated
payloads, same-origin check, and acknowledgements instead of optimistic UI state.
Neither the MJPEG preview nor the browser is in the flight feedback path."""
import asyncio
import secrets
import time

import cv2
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field


class TargetReq(BaseModel):
    request_id: str = Field(min_length=4, max_length=64)
    frame_id: int
    rect: list[float] = Field(min_length=4, max_length=4)  # x, y, w, h normalized to the native frame


class PickReq(BaseModel):
    request_id: str = Field(min_length=4, max_length=64)
    candidate_id: int
    t_shown: float                 # t_seen of this drone in the status the human saw


class AutoReq(BaseModel):
    on: bool


class FollowReq(BaseModel):
    request_id: str = Field(min_length=4, max_length=64)
    session_id: str
    target_id: str


class StopReq(BaseModel):
    request_id: str = Field(min_length=4, max_length=64)


def create_app(rt, index_path):
    app = FastAPI(title="drone-follower")
    web_cfg = rt.cfg["web"]
    client = {"id": None, "t": 0.0}
    TIMEOUT = rt.cfg["supervisor"]["client_timeout_s"]

    def _touch(cid):
        if cid and cid == client["id"]:
            client["t"] = time.monotonic()
            rt.sup.client_heartbeat()

    def _auth(cid, request):
        origin = request.headers.get("origin")
        if origin and request.headers.get("host") and origin.split("://")[-1] != request.headers["host"]:
            raise HTTPException(403, "cross-origin control request rejected")
        if not cid or cid != client["id"]:
            raise HTTPException(403, "not the active control client; call /hello")
        _touch(cid)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return open(index_path, encoding="utf-8").read()

    @app.post("/hello")
    def hello():
        now = time.monotonic()
        if client["id"] and now - client["t"] < TIMEOUT * 3:
            return JSONResponse({"ok": False, "error": "another client is active"}, status_code=409)
        client["id"], client["t"] = secrets.token_hex(8), now
        rt.sup.client_heartbeat()
        return {"ok": True, "client_id": client["id"]}

    def _jpeg(img, box=None):
        im = img
        if box is not None:
            im = img.copy()
            x, y, w, h = [int(v) for v in box]
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 2)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, web_cfg["jpeg_quality"]])
        return buf.tobytes()

    @app.get("/snapshot")
    def snapshot(x_client_id: str = Header(default=None)):
        """The picture to draw a box on. For the client in control, those that follow are kept until the box is confirmed."""
        f = rt.freeze() if x_client_id and x_client_id == client["id"] else rt.history.latest()
        if f is None:
            raise HTTPException(503, "no frame yet")
        h, w = f.img.shape[:2]
        return Response(_jpeg(f.img), media_type="image/jpeg",
                        headers={"X-Frame-Id": str(f.frame_id), "X-Frame-W": str(w), "X-Frame-H": str(h),
                                 "X-Keep-S": str(rt.cfg["selection_max_age_s"]),
                                 "Access-Control-Expose-Headers": "X-Frame-Id,X-Frame-W,X-Frame-H"})

    @app.get("/video")
    async def video():
        async def gen():
            last = -1
            period = 1.0 / web_cfg["preview_fps"]
            while True:
                f = rt.history.latest()
                if f is not None and f.frame_id != last:
                    last = f.frame_id
                    box = rt.shown_box()
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + _jpeg(f.img, box) + b"\r\n"
                await asyncio.sleep(period)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/status")
    def status(x_client_id: str = Header(default=None)):
        _touch(x_client_id)
        return rt.status()

    @app.post("/unfreeze")
    def unfreeze(request: Request, x_client_id: str = Header(default=None)):
        _auth(x_client_id, request)
        rt.unfreeze()
        return {"ok": True}

    @app.post("/target")
    def target(body: TargetReq, request: Request, x_client_id: str = Header(default=None)):
        _auth(x_client_id, request)
        return rt.select_target(body.frame_id, tuple(body.rect), body.request_id)

    @app.post("/pick")
    def pick(body: PickReq, request: Request, x_client_id: str = Header(default=None)):
        _auth(x_client_id, request)
        return rt.pick_target(body.candidate_id, body.t_shown, body.request_id)

    @app.post("/auto")
    def auto(body: AutoReq, request: Request, x_client_id: str = Header(default=None)):
        _auth(x_client_id, request)
        return rt.set_auto_lock(body.on)

    @app.post("/follow")
    def follow(body: FollowReq, request: Request, x_client_id: str = Header(default=None)):
        _auth(x_client_id, request)
        return rt.follow(body.request_id, body.session_id, body.target_id)

    @app.post("/stop")
    def stop(body: StopReq, request: Request, x_client_id: str = Header(default=None)):
        # Stop is accepted from the active client only to prevent cross-origin abuse, but never rejected
        # for session mismatch. The RC override is the independent stop path.
        _auth(x_client_id, request)
        return rt.stop(body.request_id)

    @app.post("/clear")
    def clear(request: Request, x_client_id: str = Header(default=None)):
        _auth(x_client_id, request)
        rt.clear_target()
        return {"ok": True, "state": rt.sup.state.value}

    @app.websocket("/events")
    async def events(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await ws.send_json(rt.status())
                try:
                    msg = await asyncio.wait_for(ws.receive_text(), timeout=0.2)
                    if msg.startswith("ping:"):
                        _touch(msg[5:])
                except asyncio.TimeoutError:
                    pass
        except Exception:
            return

    return app
