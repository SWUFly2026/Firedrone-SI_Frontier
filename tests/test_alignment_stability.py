import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from corridor_runtime import Runtime
from runtime_core import Detection, Frame, door_alignment


@pytest.mark.parametrize('box,expected', [
    ((216, 1, 960, 631), 'clipped'),  # actual failed flight: center x=588
    ((0, 2, 391, 720), 'left'),
    ((0, 2, 173, 716), 'left'),  # latest flight: clearly left, not centered
    ((600, 0, 960, 720), 'right'),
    ((0, 0, 960, 720), 'clipped'),
    ((0, 0, 550, 720), 'left'),  # partial aperture may cross image center
    ((2, 1, 607, 608), 'left'),  # latest flight previously timed out
    ((0, 0, 672, 720), 'left'),
    ((0, 0, 673, 720), 'clipped'),
    ((288, 0, 960, 720), 'right'),
    ((287, 0, 960, 720), 'clipped'),
    ((300, 0, 660, 720), 'centered'),  # vertical clipping alone is not horizontal error
    ((408, 10, 768, 700), 'small_error'),  # same center 588, but unclipped
    ((80, 10, 360, 700), 'left'),
    ((600, 10, 900, 700), 'right'),
])
def test_alignment_decisions(box, expected):
    assert door_alignment(box, 960) == expected


def runtime(box, repeated=False):
    rt = Runtime(Mock(), {}, SimpleNamespace(max_age=1., room_entry_cm=20))
    rt.check = Mock()
    rt.log = Mock()
    rt.stop.wait = Mock()
    seq = 0
    door = (.9, box, 'open doorway')
    def observe(**kwargs):
        nonlocal seq
        seq += 1
        now = time.monotonic()
        return [Detection(Frame(1 if repeated else seq, now,
                                SimpleNamespace(shape=(720, 960, 3))), now, 1., (), door)]
    rt.observe = Mock(side_effect=observe)
    return rt, door


def test_three_distinct_frames_required_for_alignment():
    rt, door = runtime((300, 0, 660, 720))
    assert rt.reacquire_door(door, alignment_check=True).opening == door
    assert rt.observe.call_count == 3


def test_partial_left_door_can_confirm_direction_after_three_frames():
    rt, door = runtime((0, 2, 173, 716))
    result = rt.reacquire_door(door, alignment_check=True)
    assert door_alignment(result.opening[1], 960) == 'left'
    assert rt.observe.call_count == 3


def test_partial_door_never_authorizes_direct_entry():
    rt, door = runtime((0, 2, 173, 716))
    with pytest.raises(RuntimeError, match='off-center'):
        rt.forward(20, required_opening=door)
    rt.drone.move_forward_cm.assert_not_called()


def test_partial_door_alignment_then_centered_entry():
    rt, left = runtime((0, 2, 173, 716))
    sample = rt.observe()[0]
    middle = (.9, (300, 0, 660, 720), 'open doorway')
    rt.reacquire_door = Mock(side_effect=[sample, Detection(sample.frame, 0., 0., (), middle)])
    rt.yaw = Mock()
    rt.forward = Mock()
    rt.replay_to = Mock()
    assert rt.room(left) is False
    assert [call.args[0] for call in rt.yaw.call_args_list[:2]] == [-90, 90]
    assert rt.forward.call_args_list[0].kwargs == {'lateral_alignment': True}
    rt.forward.assert_any_call(20, required_opening=middle, entry_aligned=True)


@pytest.mark.parametrize('box,repeated', [
    ((216, 1, 960, 631), False),
    ((408, 10, 768, 700), False),
    ((300, 0, 660, 720), True),
])
def test_uncertain_or_repeated_frames_never_authorize_alignment(box, repeated):
    rt, door = runtime(box, repeated)
    with pytest.raises(RuntimeError, match='alignment uncertain'):
        rt.reacquire_door(door, timeout=.02, alignment_check=True)
    rt.drone.move_forward_cm.assert_not_called()


def test_direction_reversal_stops_before_turning_back():
    rt, left = runtime((80, 10, 360, 700))
    right = (.9, (600, 10, 900, 700), 'open doorway')
    sample = rt.observe()[0]
    rt.reacquire_door = Mock(side_effect=[sample, Detection(sample.frame, 0., 0., (), right)])
    rt.yaw = Mock()
    rt.forward = Mock()
    with pytest.raises(RuntimeError, match='reverse direction'):
        rt.room(left)
    assert [call.args[0] for call in rt.yaw.call_args_list] == [-90, 90]
    rt.forward.assert_called_once_with(20, lateral_alignment=True)
