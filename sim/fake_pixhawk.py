"""Stands in for the Pixhawk's end of the link, to try the app without one. It does not fly. It answers the way ArduPilot
does: a heartbeat comes by itself, everything else only after it was asked for.

    python -m sim.fake_pixhawk --port 5760        # then start the app with mavlink.device tcp:127.0.0.1:5760
"""
import argparse
import threading
import time

from pymavlink import mavutil

ml = mavutil.mavlink


class FakePixhawk:
    def __init__(self, port, armed=True, guided=True, alt_m=8.0, battery=80, fix=3, gimbal=False):
        # TCP, as in ArduPilot's simulator: pymavlink cannot have both ends of a UDP link on one Windows machine
        self.conn = mavutil.mavlink_connection("tcpin:127.0.0.1:%d" % port, source_system=1, source_component=1)
        self.gimbal = ml.MAVLink(self.conn, srcSystem=1, srcComponent=ml.MAV_COMP_ID_GIMBAL) if gimbal else None
        self.armed, self.guided, self.alt_m, self.battery, self.fix = armed, guided, alt_m, battery, fix
        self.rates = {}          # message id -> Hz, as the app asked for it
        self.asked_by = None     # (system, component) of the app
        self.velocity = []       # the velocity commands that arrived
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _send(self, msg_id):
        m, ms = self.conn.mav, int(time.monotonic() * 1000) & 0xFFFFFFFF
        if msg_id == ml.MAVLINK_MSG_ID_HEARTBEAT:
            mode = ml.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (ml.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0)
            m.heartbeat_send(ml.MAV_TYPE_QUADROTOR, ml.MAV_AUTOPILOT_ARDUPILOTMEGA, mode, 4 if self.guided else 5, 0)
            if self.gimbal:                    # it has a heartbeat as well, never armed and in no flight mode
                self.gimbal.heartbeat_send(ml.MAV_TYPE_GIMBAL, ml.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        elif msg_id == ml.MAVLINK_MSG_ID_ATTITUDE:
            m.attitude_send(ms, 0, 0, 0.5, 0, 0, 0)
        elif msg_id == ml.MAVLINK_MSG_ID_GLOBAL_POSITION_INT:
            m.global_position_int_send(ms, 0, 0, 0, int(self.alt_m * 1000), 0, 0, 0, 0)
        elif msg_id == ml.MAVLINK_MSG_ID_GPS_RAW_INT:
            m.gps_raw_int_send(ms, self.fix, 0, 0, 0, 0, 0, 0, 0, 12)
        elif msg_id == ml.MAVLINK_MSG_ID_SYS_STATUS:
            m.sys_status_send(0, 0, 0, 0, 11800, -1, self.battery, 0, 0, 0, 0, 0, 0)

    def _run(self):
        due = {}
        while not self._stop.is_set():
            msg = self.conn.recv_match(blocking=False)
            if msg is not None and msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_SET_MESSAGE_INTERVAL:
                self.rates[int(msg.param1)] = 1e6 / msg.param2
                self.asked_by = msg.get_srcSystem(), msg.get_srcComponent()
            elif msg is not None and msg.get_type() == "SET_POSITION_TARGET_LOCAL_NED":
                self.velocity.append(msg)
            now = time.monotonic()
            for msg_id, hz in {ml.MAVLINK_MSG_ID_HEARTBEAT: 1.0, **self.rates}.items():
                if now >= due.get(msg_id, 0):
                    due[msg_id] = now + 1 / hz
                    self._send(msg_id)
            if msg is None:
                time.sleep(0.005)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5760)
    ap.add_argument("--seconds", type=float, default=600)
    a = ap.parse_args()
    fc = FakePixhawk(a.port)
    time.sleep(a.seconds)
    fc.close()
