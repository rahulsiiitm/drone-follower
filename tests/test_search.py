import cv2
import numpy as np
import pytest

from app.search import DroneSearch

W, H, DT = 640, 360, 0.1
WORLD = cv2.resize(np.random.default_rng(3).integers(0, 255, (150, 250, 3), np.uint8), (1500, 900), interpolation=cv2.INTER_CUBIC)


def picture(i, pan=6):
    """The camera pans over a textured ground: everything on the ground moves by -pan px per look."""
    x = 100 + pan * i
    return WORLD[200:200 + H, x:x + W].copy()


def on_ground(i, x=400, pan=6, conf=0.45):
    return (x - pan * i, 150.0, 50.0, 25.0, conf)


def flying(i, x=200, step=3, conf=0.45):
    return (x + step * i, 120.0, 50.0, 25.0, conf)


def run(dets, n=20, search=None, pan=6):
    s = search or DroneSearch()
    for i in range(n):
        s.look(picture(i, pan), dets(i), i * DT)
    return s


def test_clear_drone_is_confirmed_within_half_a_second_even_when_it_hovers():
    s = run(lambda i: [on_ground(i, conf=0.75)], n=5)
    assert [k.why for k in s.confirmed] == ["clear"]


def test_hovering_drone_that_is_not_very_clear_is_confirmed_after_two_seconds():
    """In front of the forest the model is only half sure of it, but every time. A patch of ground stays below that."""
    see = lambda conf: lambda i: [on_ground(i, pan=2, conf=conf)]
    assert not run(see(0.53), n=18, pan=2).confirmed
    assert [k.why for k in run(see(0.53), n=24, pan=2).confirmed] == ["steady"]
    assert not run(see(0.46), n=60, pan=2).confirmed


def test_one_or_two_looks_never_confirm():
    s = run(lambda i: [flying(i, conf=0.95)] if i in (3, 4) else [], n=6)
    assert s.candidates and not s.confirmed


def test_drone_like_ground_patch_stays_possible():
    s = run(lambda i: [on_ground(i)], n=30)
    assert len(s.candidates) == 1 and not s.confirmed and not s.candidates[0].moving


def test_weak_drone_is_confirmed_because_it_moves_against_the_ground():
    s = run(lambda i: [flying(i)])
    assert [k.why for k in s.confirmed] == ["moves"]


def test_only_the_drone_is_confirmed_next_to_a_ground_patch():
    s = run(lambda i: [flying(i), on_ground(i, x=520, conf=0.5)])
    assert len(s.candidates) == 2 and len(s.confirmed) == 1
    assert s.confirmed[0].box[:2] == flying(19)[:2]


def test_jittering_box_on_the_ground_is_not_movement():
    rng = np.random.default_rng(0)
    s = run(lambda i: [tuple(np.array(on_ground(i, x=450)) + [*rng.normal(0, 3, 2), *rng.normal(0, 3, 2), 0])], n=30)
    assert not s.confirmed


def test_plain_sky_gives_no_movement_evidence_but_a_clear_drone_is_still_confirmed():
    sky, weak, clear = np.full((H, W, 3), 200, np.uint8), DroneSearch(), DroneSearch()
    for i in range(15):
        weak.look(sky, [flying(i)], i * DT)
        clear.look(sky, [flying(i, conf=0.8)], i * DT)
    assert not weak.confirmed and len(clear.confirmed) == 1


def test_short_miss_keeps_the_same_target_and_a_long_one_drops_it():
    s = run(lambda i: [] if i in (12, 13) else [flying(i, conf=0.8)])
    assert len(s.confirmed) == 1 and s.confirmed[0].id == 1
    for i in range(20, 32):
        s.look(picture(i), [], i * DT)
    assert not s.candidates


def test_two_drones_are_two_targets():
    s = run(lambda i: [flying(i, conf=0.8), flying(i, x=420, step=-2, conf=0.8)], n=12)
    assert len(s.confirmed) == 2


def test_second_box_on_the_same_drone_is_not_a_second_target():
    s = run(lambda i: [flying(i, conf=0.8), (*flying(i)[:2], 30.0, 20.0, 0.3)], n=12)
    assert len(s.candidates) == 1


def test_late_or_repeated_look_adds_no_evidence():
    s = DroneSearch()
    for _ in range(10):
        s.look(picture(0), [flying(0, conf=0.95)], 1.0)
    assert not s.confirmed


def test_unknown_setting_is_refused():
    with pytest.raises(ValueError):
        DroneSearch({"search": {"cleer": 0.5}})


def test_ids_are_never_used_again():
    s = run(lambda i: [flying(i, conf=0.8)], n=6)
    first = s.confirmed[0].id
    s.reset()
    assert run(lambda i: [flying(i, conf=0.8)], n=6, search=s).confirmed[0].id > first


def test_a_jump_or_a_close_neighbour_makes_the_identity_unsure():
    steady = run(lambda i: [flying(i, conf=0.8)], n=12).confirmed[0]
    assert steady.t_sure == 0.0
    jumped = run(lambda i: [flying(i, x=200 if i < 8 else 238, conf=0.8)], n=12).candidates[0]
    assert jumped.t_sure == pytest.approx(0.8)
    crossing = run(lambda i: [flying(i, x=200, step=8, conf=0.8), flying(i, x=360, step=-4, conf=0.8)], n=9)
    assert all(k.t_sure > 0.5 for k in crossing.candidates)
