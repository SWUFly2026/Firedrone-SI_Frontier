import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from corridor_runtime import Runtime
from runtime_core import Detection, Frame


def runtime(raw='tof 8191', approved=True):
    drone = Mock()
    drone.read_tof_cm.return_value = None
    drone.tello.get_battery.return_value = 80
    drone.tello.send_read_command.return_value = raw
    rt = Runtime(drone, {}, SimpleNamespace(max_age=1., visual_clearance=True))
    rt.state = 'CORRIDOR'
    sequence = 0

    def observe():
        nonlocal sequence
        sequence += 1
        now = time.monotonic()
        frame = Frame(sequence, now, None)
        rt.frames.put(frame)
        return [Detection(frame, now, 1., (), None)]

    rt.observe = Mock(side_effect=observe)
    observe()
    rt.approval = Mock(return_value=approved)
    rt.stop.wait = Mock(return_value=False)
    return rt


@pytest.mark.parametrize('raw', ['tof 8190', 'tof 8191', 'tof 8192'])
def test_approved_unknown_range_step_is_capped_and_recorded(raw):
    rt = runtime(raw)
    rt.forward(80)
    rt.drone.move_forward_cm.assert_called_once_with(40)
    assert rt.route == [('forward', 40)]
    assert rt.pose == [0., 40., 0.]
    rt.approval.assert_called_once_with('Verify clear corridor for 40cm (ToF UNKNOWN)')
    assert rt.drone.tello.send_read_command.call_count == 4


@pytest.mark.parametrize('raw', ['tof 600', 'tof 0', 'tof 9000', 'error', 'tof bad'])
def test_invalid_or_finite_sample_blocks_override(raw):
    rt = runtime(raw)
    with pytest.raises(RuntimeError):
        rt.forward(40)
    rt.drone.move_forward_cm.assert_not_called()


def test_declined_approval_blocks_movement():
    rt = runtime(approved=False)
    with pytest.raises(RuntimeError, match='not approved'):
        rt.forward(40)
    rt.drone.move_forward_cm.assert_not_called()


def test_new_obstacle_after_approval_blocks_movement():
    rt = runtime()
    rt.drone.tello.send_read_command.side_effect = ['tof 8191'] * 3 + ['tof 200']
    with pytest.raises(RuntimeError):
        rt.forward(40)
    rt.drone.move_forward_cm.assert_not_called()


@pytest.mark.parametrize('kind, reason', [
    ('person', 'person_detected'),
    ('opening', 'doorway_candidate_detected'),
    ('stale', 'stale_or_unsettled_video'),
])
def test_visual_conflict_blocks_movement(kind, reason, capsys):
    rt = runtime()
    rt.state = 'RETURN_COMMAND_ROUTE'
    frame = Frame(10, time.monotonic() - (2 if kind == 'stale' else 0), None)
    result = Detection(frame, time.monotonic(), 1.,
                       ((0, 0, 10, 10),) if kind == 'person' else (),
                       (.9, (0, 0, 10, 10), 'door') if kind == 'opening' else None)
    rt.observe.side_effect = None
    rt.observe.return_value = [result]
    with pytest.raises(RuntimeError, match=reason):
        rt.visual_clearance(40)
    output = capsys.readouterr().out
    assert 'visual_clearance_blocked' in output
    assert reason in output
    assert 'frame_age_ms' in output
    assert 'tof_raw_mm' in output
    rt.drone.move_forward_cm.assert_not_called()


def test_repeated_frame_blocks_movement():
    rt = runtime()
    rt.args.max_age = 3.   # the retry window must end before the frame goes stale, however slow the machine
    result = rt.observe()
    rt.observe.side_effect = None
    rt.observe.return_value = result
    with pytest.raises(RuntimeError, match='repeated'):
        rt.forward(40)
    rt.drone.move_forward_cm.assert_not_called()


@pytest.mark.parametrize('state', ['ROOM_ENTRY', 'PERSON_ALIGN'])
def test_unknown_range_cannot_override_room_or_person_clearance(state):
    rt = runtime()
    rt.state = state
    with pytest.raises(RuntimeError, match='clearance'):
        rt.forward(20)
    rt.drone.move_forward_cm.assert_not_called()


@pytest.mark.parametrize('distance', [20, 40])
def test_return_step_keeps_recorded_distance(distance):
    rt = runtime()
    rt.state = 'RETURN_COMMAND_ROUTE'
    rt.forward(distance, record=False)
    rt.drone.move_forward_cm.assert_called_once_with(distance)
    rt.approval.assert_called_once_with(f'Verify clear corridor for {distance}cm (ToF UNKNOWN)')
    assert rt.route == []


def test_return_step_cannot_be_shortened():
    rt = runtime()
    rt.state = 'RETURN_COMMAND_ROUTE'
    with pytest.raises(RuntimeError):
        rt.forward(80, record=False)
    rt.drone.move_forward_cm.assert_not_called()


def test_corridor_door_does_not_interrupt_approved_forward_step():
    rt = runtime()
    original_observe = rt.observe.side_effect
    def observe():
        result = original_observe()[0]
        return [Detection(result.frame, result.finished_at, result.inference_ms, (),
                          (.9, (800, 0, 959, 670), 'door'))]
    rt.observe.side_effect = observe
    rt.forward(40)
    rt.drone.move_forward_cm.assert_called_once_with(40)
    rt.approval.assert_called_once()


def test_corridor_door_with_person_still_blocks_forward():
    rt = runtime()
    frame = Frame(10, time.monotonic(), None)
    rt.observe.side_effect = None
    rt.observe.return_value = [Detection(frame, time.monotonic(), 1.,
        ((0, 0, 10, 10),), (.9, (800, 0, 959, 670), 'door'))]
    with pytest.raises(RuntimeError, match='person'):
        rt.forward(40)
    rt.drone.move_forward_cm.assert_not_called()


def test_slow_detector_that_repeats_a_frame_between_samples_is_still_accepted():
    rt = runtime()
    calls = 0
    current = {}

    def observe():
        nonlocal calls
        calls += 1
        # a new frame only every third look, but never one decoded before the barrier (as the real observe)
        if not current or current['frame'].decoded_at <= rt.after or calls % 3 == 1:
            now = time.monotonic()
            current['frame'] = Frame(calls, now, None)
            rt.frames.put(current['frame'])
        return [Detection(current['frame'], time.monotonic(), 1., (), None)]

    rt.observe = Mock(side_effect=observe)
    observe()
    rt.forward(40)
    rt.drone.move_forward_cm.assert_called_once_with(40)
