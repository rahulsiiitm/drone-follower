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


@pytest.mark.slow
@pytest.mark.parametrize("miss,seed", [(0.2, 2), (0.5, 3)])
def test_standoff_holds_when_the_leader_stops_and_the_detector_leads(miss, seed):
    """The detector is late and misses looks; the leader brakes. The follower used to come within 0.4 m."""
    r = run("stop_go", 20.0, seed=seed, detector={"miss": miss})
    assert r["followed"] and r["min_dist_m"] >= 2.0
