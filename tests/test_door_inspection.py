import time
from types import SimpleNamespace
from unittest.mock import Mock

from corridor_runtime import Runtime
from runtime_core import Frame, Detection


DOOR = (.9, (240, 50, 400, 450), 'door')


def make_runtime(openings):
    rt = Runtime(Mock(), {}, SimpleNamespace(max_age=1., door_scan_seconds=.015))
    rt.check = Mock()
    rt.log = Mock()
    rt.stop.wait = Mock(return_value=False)
    choices = iter(openings)
    seq = 0

    def observe(**kw):
        nonlocal seq
        seq += 1
        now = time.monotonic()
        return [Detection(Frame(seq, now, None), now, 1., (), next(choices, None))]

    rt.observe = Mock(side_effect=observe)
    return rt


def test_door_appearing_after_first_three_frames_is_found():
    rt = make_runtime([None] * 5 + [DOOR, None, DOOR])
    assert rt.inspect_right() == DOOR
    assert rt.observe.call_count == 8


def test_single_detection_does_not_confirm():
    rt = make_runtime([DOOR])
    assert rt.inspect_right() is None


def test_same_frame_cannot_vote_twice():
    rt = make_runtime([DOOR])
    result = rt.observe()
    rt.observe.side_effect = None
    rt.observe.return_value = result
    assert rt.inspect_right() is None


def test_different_doors_do_not_confirm_each_other():
    other = (.9, (0, 0, 100, 100), 'door')
    rt = make_runtime([DOOR, other])
    assert rt.inspect_right() is None
