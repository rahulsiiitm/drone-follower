import pytest

from sim.closed_loop import run


@pytest.mark.slow
def test_no_select_never_moves():
    r = run("no_select", duration=6.0)
    assert r["max_follower_speed_mps"] == 0.0 and r["final_state"] == "preview"


@pytest.mark.slow
def test_straight_follow_keeps_standoff():
    r = run("straight", duration=30.0)
    assert r["followed"] and r["min_dist_m"] >= 1.9    # never inside the minimum stand-off
