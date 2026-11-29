"""Flight-controller adapters. DryRunLink logs only. MavlinkLink talks to ArduCopter GUIDED.

WARNING: the velocity/yaw-rate encoding below (BODY_OFFSET_NED frame, type mask 1479) follows common
ArduPilot usage but is UNVERIFIED on your firmware. Verify in SITL on the exact release, including the
GUIDED command timeout behaviour, before any flight. Flight mode refuses to move until
mavlink_encoding_verified is set in config. PX4 uses a different offboard interface and is not covered."""
import threading
import time

from .types import Telemetry

TYPE_MASK_VEL_YAWRATE = 0b010111000111  # use vx,vy,vz and yaw_rate; ignore pos, accel, yaw  (== 1479)


class LinkBase:
    def send(self, req):  # pragma: no cover
        raise NotImplementedError

    def telemetry(self):
        return None

    def close(self):
        pass


class DryRunLink(LinkBase):
    """Never transmits. Optionally supplies synthetic telemetry (bench/sim)."""

    def __init__(self, clock=time.monotonic, telem=None):
        self.clock, self.sent, self.last = clock, 0, None
        self._telem = telem

    def send(self, req):
        self.last = req
        self.sent += 1

    def telemetry(self):
        if self._telem is not None:
            self._telem.t_rx = self.clock()
        return self._telem


class MavlinkLink(LinkBase):
    def __init__(self, cfg, clock=time.monotonic):
        from pymavlink import mavutil  # imported lazily so sim/tests need no hardware stack
        self.mavutil = mavutil
        m = cfg["mavlink"]
        self.cfg, self.clock = cfg, clock
        self.sysid, self.compid = m["target_system"], m["target_component"]
        self.conn = mavutil.mavlink_connection(m["device"], baud=m["baud"], autoreconnect=True)
        self._t = Telemetry()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)  # single owner of the link's input
        self._reader.start()
        self.can_move = bool(cfg["movement_enabled"]) and bool(cfg["mavlink_encoding_verified"])

    def request_message_interval(self, msg_id, hz):
        self.conn.mav.command_long_send(self.sysid, self.compid,
                                        self.mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                        msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def _read(self):
        ml = self.mavutil.mavlink
        while not self._stop.is_set():
            msg = self.conn.recv_match(blocking=True, timeout=0.5)
            if msg is None:
                continue
            t, now = msg.get_type(), self.clock()
            with self._lock:
                if t == "HEARTBEAT" and msg.get_srcSystem() == self.sysid:
                    self._t.armed = bool(msg.base_mode & ml.MAV_MODE_FLAG_SAFETY_ARMED)
                    self._t.mode = self.conn.flightmode
                    self._t.rc_override = self._t.armed and self._t.mode != "GUIDED"
                    self._t.t_rx = now
                elif t == "ATTITUDE":
                    self._t.yaw = msg.yaw
                elif t == "GLOBAL_POSITION_INT":
                    self._t.rel_alt_m = msg.relative_alt / 1000.0
                elif t == "LOCAL_POSITION_NED":
                    self._t.vn, self._t.ve, self._t.vd = msg.vx, msg.vy, msg.vz
                elif t == "SYS_STATUS":
                    if msg.battery_remaining >= 0:
                        self._t.battery_pct = float(msg.battery_remaining)
                elif t == "GPS_RAW_INT":
                    self._t.nav_ok = msg.fix_type >= 3  # heuristic; refine with EKF status on your firmware

    def telemetry(self):
        with self._lock:
            return Telemetry(**self._t.__dict__)

    def send(self, req):
        if not self.can_move:
            return
        if self.clock() - req.t_issue > req.expiry_s:
            return  # never send an expired request
        self.conn.mav.set_position_target_local_ned_send(
            0, self.sysid, self.compid, self.mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            TYPE_MASK_VEL_YAWRATE, 0, 0, 0, req.vx, req.vy, req.vz, 0, 0, 0, 0, req.yaw_rate)

    def close(self):
        self._stop.set()
        self.conn.close()
