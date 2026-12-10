import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from corridor_runtime import Runtime
from runtime_core import Detection, Frame


DOOR = (.9, (240, 50, 400, 450), 'open doorway')
OTHER = (.8, (230, 50, 410, 450), 'open doorway')  # same center, unresolved tie


def make_runtime(kinds):
    rt = Runtime(Mock(), {}, SimpleNamespace(max_age=1., visual_clearance=True))
    rt.state = 'ROOM_ENTRY'
    rt.check = Mock()
    rt.log = Mock()
    rt.snapshot = Mock()
    rt.barrier = Mock()
    rt.approval = Mock(return_value=True)
    rt.stop.wait = Mock(return_value=False)
    rt.drone.read_tof_cm.return_value = None
    rt.drone.tello.send_read_command.return_value = 'tof 8191'
    choices = iter(kinds)
    seq = 0
    def observe(**kwargs):
        nonlocal seq
        seq += 1
        kind = next(choices, 'unique')
        now = time.monotonic()
        frame = Frame(seq, now, SimpleNamespace(shape=(480, 640, 3)))
        doors = () if kind == 'lost' else (DOOR, OTHER) if kind == 'ambiguous' else (DOOR,)
        people = ((0, 0, 10, 10),) if kind == 'person' else ()
        return [Detection(frame, now, 1., people, doors[0] if doors else None, openings=doors)]
    rt.observe = Mock(side_effect=observe)
    rt.reacquire_door = Mock(return_value=Detection(
        Frame(0, time.monotonic(), SimpleNamespace(shape=(480, 640, 3))),
        time.monotonic(), 1., (), DOOR, openings=(DOOR,)))
    return rt


@pytest.mark.parametrize('prefix', [[], ['unique'] * 3])
def test_ambiguity_before_or_after_approval_requires_three_unique_frames(prefix):
    rt = make_runtime(prefix + ['ambiguous', 'unique', 'unique', 'unique'])
    rt.forward(50, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_called_once_with(50)
    rt.approval.assert_called_once()
    resolved = [c for c in rt.log.call_args_list if c.args[0] == 'door_ambiguity_resolved']
    assert len(resolved) == 1
    assert resolved[0].kwargs['consecutive'] == 3
    assert rt.state == 'ROOM_ENTRY'


def test_ambiguity_resets_consecutive_confirmation():
    rt = make_runtime(['ambiguous', 'unique', 'unique', 'ambiguous',
                       'unique', 'unique', 'unique'])
    rt.forward(50, required_opening=DOOR)
    resolved = next(c for c in rt.log.call_args_list if c.args[0] == 'door_ambiguity_resolved')
    assert resolved.kwargs['frame_sequence'] == 7


def test_ambiguity_deadline_is_not_extended_by_fluctuating_candidates(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    rt = make_runtime(['ambiguous', 'unique'] * 100)
    rt.after = 99.
    rt.stop.wait.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    with pytest.raises(RuntimeError, match='10s'):
        rt.forward(50, required_opening=DOOR)
    assert clock[0] < 110.2
    rt.approval.assert_not_called()
    rt.drone.move_forward_cm.assert_not_called()
    assert any(c.args[0] == 'door_ambiguity_timeout' for c in rt.snapshot.call_args_list)


@pytest.mark.parametrize('kind,reason', [('person', 'person_detected'), ('lost', 'approved_door_lost')])
def test_new_hazard_during_wait_blocks_without_moving(kind, reason):
    rt = make_runtime(['ambiguous', kind])
    with pytest.raises(RuntimeError, match=reason):
        rt.forward(50, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()
    rt.approval.assert_not_called()


def test_finite_range_during_wait_cannot_be_overridden():
    rt = make_runtime(['ambiguous', 'unique'])
    rt.drone.tello.send_read_command.side_effect = ['tof 8191', 'tof 200']
    with pytest.raises(RuntimeError, match='ToF changed'):
        rt.forward(50, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_repeated_unique_frame_cannot_resolve_ambiguity(monkeypatch):
    from dataclasses import replace
    clock = [100.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    rt = make_runtime(['ambiguous'] + ['unique'] * 200)
    rt.after = 99.
    original = rt.observe.side_effect
    def observe(**kwargs):
        result = original(**kwargs)[0]
        return [replace(result, frame=replace(result.frame, sequence=min(2, result.frame.sequence)))]
    rt.observe.side_effect = observe
    rt.stop.wait.side_effect = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    with pytest.raises(RuntimeError, match='10s'):
        rt.forward(50, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()
