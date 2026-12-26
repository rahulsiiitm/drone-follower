"""Flight-controller adapters. DryRunLink logs only. MavlinkLink talks to ArduCopter GUIDED.

WARNING: the velocity/yaw-rate encoding below (BODY_OFFSET_NED frame, type mask 1479) follows common
ArduPilot usage but is UNVERIFIED on your firmware. Verify in SITL on the exact release, including the
GUIDED command timeout behaviour, before any flight. Flight mode refuses to move until
mavlink_encoding_verified is set in config. PX4 uses a different offboard interface and is not covered."""
import math
import threading
import time

from .types import Telemetry

ASK_EVERY_S = 5.0       # the Pixhawk sends data only on request, and forgets the request when it restarts
HEARTBEAT_OLD_S = 2.5   # it comes once a second; armed and mode are known from it alone
DATA_OLD_S = 5.0        # altitude, GPS and battery that are older count as unknown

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
        ml = mavutil.mavlink
        # The same system as the Pixhawk, as its onboard computer. pymavlink's default is the ground station's id.
        self.conn = mavutil.mavlink_connection(m["device"], baud=m["baud"], autoreconnect=True,
                                               source_system=self.sysid,
                                               source_component=ml.MAV_COMP_ID_ONBOARD_COMPUTER)
        self.rates = {ml.MAVLINK_MSG_ID_ATTITUDE: 10, ml.MAVLINK_MSG_ID_GLOBAL_POSITION_INT: 5,
                      ml.MAVLINK_MSG_ID_GPS_RAW_INT: 2, ml.MAVLINK_MSG_ID_SYS_STATUS: 2}       # message id -> Hz
        self._t = Telemetry()
        self._seen = {}                                  # message type -> when the last one came
        self._lock, self._tx = threading.Lock(), threading.Lock()
        self.can_move = bool(cfg["movement_enabled"]) and bool(cfg["mavlink_encoding_verified"])
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)  # single owner of the link's input
        self._reader.start()

    def request_message_interval(self, msg_id, hz):
        """Ask for a message now, and again every few seconds."""
        self.rates[msg_id] = hz
        with self._tx:
            self.conn.mav.command_long_send(self.sysid, self.compid,
                                            self.mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                            msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)

    def _read(self):
        asked = -math.inf
        while not self._stop.is_set():
            msg, now = self.conn.recv_match(blocking=True, timeout=0.5), self.clock()
            # Other devices on the link (gimbal, ground station) have a heartbeat too, with their own mode.
            if msg is not None and (msg.get_srcSystem(), msg.get_srcComponent()) == (self.sysid, self.compid):
                self._take(msg, now)
            if now - asked >= ASK_EVERY_S and now - self._seen.get("HEARTBEAT", -math.inf) <= HEARTBEAT_OLD_S:
                asked = now
                for msg_id, hz in list(self.rates.items()):
                    self.request_message_interval(msg_id, hz)

    def _take(self, msg, now):
        ml, t, s = self.mavutil.mavlink, msg.get_type(), self._t
        with self._lock:
            self._seen[t] = s.t_rx = now
            if t == "HEARTBEAT":
                s.armed = bool(msg.base_mode & ml.MAV_MODE_FLAG_SAFETY_ARMED)
                s.mode = self.mavutil.mode_string_v10(msg)
                s.rc_override = s.armed and s.mode != "GUIDED"
            elif t == "ATTITUDE":
                s.yaw = msg.yaw
            elif t == "GLOBAL_POSITION_INT":
                s.rel_alt_m = msg.relative_alt / 1000.0
            elif t == "LOCAL_POSITION_NED":
                s.vn, s.ve, s.vd = msg.vx, msg.vy, msg.vz
            elif t == "SYS_STATUS":                      # -1: the Pixhawk does not measure it
                s.battery_pct = float(msg.battery_remaining) if msg.battery_remaining >= 0 else None
            elif t == "GPS_RAW_INT":
                s.nav_ok = msg.fix_type >= 3  # heuristic; refine with EKF status on your firmware

    def telemetry(self):
        """What the Pixhawk said last. What it stopped sending is unknown, not unchanged."""
        with self._lock:
            now, t, seen = self.clock(), Telemetry(**self._t.__dict__), dict(self._seen)
        old = lambda name: now - seen.get(name, -math.inf) > DATA_OLD_S
        if now - seen.get("HEARTBEAT", -math.inf) > HEARTBEAT_OLD_S:
            t.t_rx = seen.get("HEARTBEAT", 0.0)          # other data alone does not show the mode
        if old("GLOBAL_POSITION_INT"):
            t.rel_alt_m = None
        if old("SYS_STATUS"):
            t.battery_pct = None
        if old("GPS_RAW_INT"):
            t.nav_ok = False
        return t

    def send(self, req):
        if not self.can_move:
            return
        if self.clock() - req.t_issue > req.expiry_s:
            return  # never send an expired request
        with self._tx:
            self.conn.mav.set_position_target_local_ned_send(
                0, self.sysid, self.compid, self.mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
                TYPE_MASK_VEL_YAWRATE, 0, 0, 0, req.vx, req.vy, req.vz, 0, 0, 0, 0, req.yaw_rate)

    def close(self):
        self._stop.set()
        self._reader.join(timeout=2)
        self.conn.close()
