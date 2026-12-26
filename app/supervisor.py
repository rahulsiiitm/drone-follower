"""Authority and state machine. The supervisor decides WHETHER motion may happen; the controller
decides what it would be. Follow is an explicit request; loss never resumes by itself."""
import collections
import enum
import math


class State(str, enum.Enum):
    PREVIEW = "preview"
    TRACKING = "tracking"
    READY = "ready"
    FOLLOWING = "following"
    HOLD = "hold"
    MANUAL = "manual"
    FAULT = "fault"


class Supervisor:
    STOP_S = 1.0        # when following ends without Hold, tell the drone to stop for so long (one message can get lost)

    def __init__(self, cfg, recorder, clock):
        s = cfg["supervisor"]
        self.cfg, self.s, self.rec, self.clock = cfg, s, recorder, clock
        self.require_fc = cfg["mode"] == "flight"
        self.state = State.PREVIEW
        self.reason = "start"
        self.session_id = None
        self.target_id = None
        self.valid_streak = 0
        self.last_client_t = clock()
        self._acks = collections.OrderedDict()
        self._told = State.PREVIEW          # the state in which the last command was given
        self._stop_until = -math.inf

    # ---- transitions ----
    def _go(self, new, reason):
        if new != self.state or reason != self.reason:
            self.rec.log("transition", frm=self.state.value, to=new.value, reason=reason)
        self.state, self.reason = new, reason

    def _remember(self, request_id, ack):
        self._acks[request_id] = ack
        while len(self._acks) > self.s["request_cache"]:
            self._acks.popitem(last=False)
        self.rec.log("command_ack", request_id=request_id, **ack)
        return ack

    # ---- inputs ----
    def client_heartbeat(self):
        self.last_client_t = self.clock()

    def on_target_selected(self, session_id, target_id):
        self.session_id, self.target_id, self.valid_streak = session_id, target_id, 0
        self._go(State.TRACKING, "target_selected")

    def on_new_selection(self):
        """The operator wants another target. Do not go on following this one until the lock on the new one is ready."""
        if self.state == State.FOLLOWING:
            self._go(State.HOLD, "new_target_chosen")

    def on_target_cleared(self):
        self.session_id = self.target_id = None
        self._go(State.PREVIEW, "target_cleared")

    def return_to_interface(self):
        if self.state == State.MANUAL:
            self.on_target_cleared()

    def preflight(self, telem):
        """Why Follow may NOT start right now (None = OK). Flow: pilot takes off manually, climbs, then
        flips the RC switch to GUIDED; only then can Follow be accepted."""
        return self.flight_check(telem) if self.require_fc else None

    def flight_check(self, telem):
        """The same check in any mode: on the bench it only shows what would stop Follow in flight."""
        if telem is None or self.clock() - telem.t_rx > self.s["telemetry_stale_s"]:
            return "no_telemetry"
        if not telem.armed:
            return "not_armed"
        if telem.mode != "GUIDED":
            return "switch_to_GUIDED_after_takeoff"
        if telem.rel_alt_m is None:
            return "altitude_unknown"
        if telem.rel_alt_m < self.s["engage_min_alt_m"]:
            return "below_min_altitude"
        if not telem.nav_ok:
            return "no_gps_fix"
        if telem.battery_pct is None:
            return "battery_unknown"
        if telem.battery_pct < self.s["min_battery_pct"]:
            return "battery_low"
        return None

    def request_follow(self, request_id, session_id, target_id, telem=None):
        if request_id in self._acks:
            return self._acks[request_id]
        if self.state == State.FOLLOWING and session_id == self.session_id and target_id == self.target_id:
            return self._remember(request_id, {"ok": True, "state": self.state.value, "note": "already_following"})
        if session_id != self.session_id or target_id != self.target_id:
            return self._remember(request_id, {"ok": False, "state": self.state.value, "error": "stale_session_or_target"})
        if self.state != State.READY:
            return self._remember(request_id, {"ok": False, "state": self.state.value, "error": "not_ready:" + self.reason})
        why = self.preflight(telem)
        if why:
            return self._remember(request_id, {"ok": False, "state": self.state.value, "error": "preflight:" + why})
        self.last_client_t = self.clock()
        self._go(State.FOLLOWING, "follow_requested")
        return self._remember(request_id, {"ok": True, "state": self.state.value,
                                           "movement_enabled": bool(self.cfg["movement_enabled"])})

    def request_stop(self, request_id):
        """Stop is never rejected for session mismatch: a safety command must always work."""
        if request_id in self._acks:
            return self._acks[request_id]
        if self.state == State.FOLLOWING:
            self._go(State.HOLD, "stop_requested")
        return self._remember(request_id, {"ok": True, "state": self.state.value})

    # ---- periodic ----
    def update(self, est, track_lost, telem):
        """Returns (state, action) with action in {'none','hold','follow'}."""
        state, action = self._decide(est, track_lost, telem)
        now = self.clock()
        # Stop, or the operator cleared the target or chose another one. Without a word the drone keeps its last speed
        # until its own timeout. Hold alone does not do it: with the target in view it is over by the next tick.
        if self._told == State.FOLLOWING and state not in (State.FOLLOWING, State.MANUAL):
            self._stop_until = now + self.STOP_S
        self._told = state
        if action == "none" and state != State.MANUAL and now < self._stop_until:
            action = "hold"
        return state, action

    def _decide(self, est, track_lost, telem):
        now = self.clock()
        st = self.state
        # Independent authority checks (flight mode). They only change state while FOLLOWING: before that,
        # the pilot is simply flying and the software is idle.
        if self.require_fc and st == State.FOLLOWING:
            if telem is None or now - telem.t_rx > self.s["telemetry_stale_s"]:
                self._go(State.FAULT, "telemetry_stale"); return self.state, "hold"
            if telem.rc_override or not telem.armed or telem.mode != "GUIDED":
                self._go(State.MANUAL, "pilot_takeover_or_disarmed"); return self.state, "none"   # never fight the pilot
            if not telem.nav_ok or telem.battery_pct is None or telem.battery_pct < self.s["min_battery_pct"]:
                self._go(State.HOLD, "nav_or_battery"); return self.state, "hold"
        if st == State.MANUAL:
            return st, "none"  # never fight the pilot; leave only via return_to_interface()
        if st == State.PREVIEW:
            return st, "none"
        if st == State.FAULT:
            return st, "hold"

        fresh = est is not None and est.valid and (now - est.t_last_obs) <= self.s["stale_s"]
        self.valid_streak = self.valid_streak + 1 if fresh else 0

        if st == State.FOLLOWING:
            if not fresh:
                self._go(State.HOLD, "target_lost_or_stale" if not track_lost else "target_lost"); return self.state, "hold"
            if self.s["client_loss_policy"] == "hold" and now - self.last_client_t > self.s["client_timeout_s"]:
                self._go(State.HOLD, "client_lost"); return self.state, "hold"
            return st, "follow"
        if st == State.TRACKING:
            if self.valid_streak >= self.s["ready_frames"]:
                self._go(State.READY, "track_valid")
            return self.state, "none"
        if st == State.READY:
            if not fresh:
                self._go(State.TRACKING, "track_degraded")
            return self.state, "none"
        if st == State.HOLD:
            if self.valid_streak >= self.s["ready_frames"]:
                self._go(State.TRACKING, "reacquired_follow_again_required")
                return self.state, "none"
            return st, "hold"
        return st, "none"
