import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runtime_core import Detection, Frame, door_matches_after_shift, same_box
from corridor_runtime import Runtime


OLD = (.8, (80, 50, 240, 450), 'door')
NEW = (.8, (240, 50, 400, 450), 'door')


def make_runtime(candidates):
    rt = Runtime(Mock(), {}, SimpleNamespace(max_age=1., room_entry_cm=20))
    rt.check = Mock()
    rt.log = Mock()
    rt.stop.wait = Mock(return_value=False)
    sequence = 0
    def observe(**kwargs):
        nonlocal sequence
        sequence += 1
        now = time.monotonic()
        frame = Frame(sequence, now, SimpleNamespace(shape=(480, 640, 3)))
        return [Detection(frame, now, 1., (), candidates[0] if candidates else None, openings=candidates)]
    rt.observe = Mock(side_effect=observe)
    return rt


def test_left_translation_can_match_nonoverlapping_door_to_right():
    assert not same_box(OLD[1], NEW[1])
    assert door_matches_after_shift(OLD, NEW, 640, 480, -1)
    rt = make_runtime((NEW,))
    assert rt.reacquire_door(OLD, lateral_direction=-1).opening == NEW


def test_right_translation_can_match_nonoverlapping_door_to_left():
    assert door_matches_after_shift(NEW, OLD, 640, 480, 1)


def test_current_door_does_not_require_overlap_with_old_target():
    rt = make_runtime((NEW,))
    assert rt.reacquire_door(OLD, timeout=.1).opening == NEW


@pytest.mark.parametrize('candidate', [
    (.8, (0, 50, 160, 450), 'door'),  # moves in wrong image direction
    (.8, (240, 200, 400, 470), 'door'),  # vertical shift
    (.8, (240, 50, 300, 200), 'door'),  # implausible scale
    (.8, (240, 50, 400, 450), 'window'),
    (.8, (450, 50, 610, 450), 'door'),  # excessive horizontal displacement
])
def test_implausible_shift_is_rejected(candidate):
    assert not door_matches_after_shift(OLD, candidate, 640, 480, -1)


def test_two_plausible_doors_are_not_disambiguated_by_confidence():
    other = (.99, (230, 50, 410, 450), 'door')  # same center as NEW
    rt = make_runtime((other, NEW))
    with pytest.raises(RuntimeError, match='not reacquired'):
        rt.reacquire_door(OLD, lateral_direction=-1, timeout=.01)
    rt.drone.move_forward_cm.assert_not_called()


def test_center_proximity_wins_over_confidence():
    other = (.99, (300, 50, 460, 450), 'door')
    rt = make_runtime((other, NEW))
    assert rt.reacquire_door(OLD).opening == NEW


def test_large_width_change_does_not_reject_current_door():
    old = (.9, (0, 2, 245, 720), 'open doorway')
    current = (.9, (10, 0, 630, 480), 'open doorway')
    rt = make_runtime((current,))
    assert rt.reacquire_door(old, lateral_direction=-1, alignment_check=True).opening == current


def test_lower_confidence_matching_candidate_can_be_selected():
    unrelated = (.99, (0, 50, 50, 450), 'door')
    rt = make_runtime((unrelated, NEW))
    assert rt.reacquire_door(OLD, lateral_direction=-1).opening == NEW


def test_room_passes_completed_alignment_direction_to_reacquisition():
    rt = make_runtime(())
    def result(door):
        now = time.monotonic()
        return Detection(Frame(1, now, SimpleNamespace(shape=(480, 640, 3))), now, 1., (), door)
    rt.reacquire_door = Mock(side_effect=[result(OLD), result(NEW)])
    rt.forward = Mock()
    rt.yaw = Mock()
    rt.replay_to = Mock()
    rt.room(OLD)
    assert rt.reacquire_door.call_args_list[1].kwargs['lateral_direction'] == -1
    rt.forward.assert_any_call(20, required_opening=NEW, entry_aligned=True)
