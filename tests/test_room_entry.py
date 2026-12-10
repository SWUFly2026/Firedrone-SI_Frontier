import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from corridor_runtime import Runtime
from runtime_core import Frame, Detection


DOOR = (.9, (240, 50, 400, 450), 'doorway')
OTHER = (.9, (0, 50, 100, 450), 'doorway')


def make_runtime(openings):
    drone = Mock()
    drone.read_tof_cm.return_value = 100
    rt = Runtime(drone, {}, SimpleNamespace(max_age=1., visual_clearance=True, room_entry_cm=20))
    rt.check = Mock()
    rt.log = Mock()
    choices = iter(openings)
    seq = 0

    def observe(**kwargs):
        nonlocal seq
        seq += 1
        opening = next(choices, None)
        frame = Frame(seq, time.monotonic(), SimpleNamespace(shape=(480, 640, 3)))
        return [Detection(frame, time.monotonic(), 1., (), opening)]

    rt.observe = Mock(side_effect=observe)
    rt.stop.wait = Mock(return_value=False)
    return rt


def test_transient_loss_after_approval_enters_room():
    rt = make_runtime([None, DOOR, None, DOOR, None] + [DOOR] * 10)
    rt.yaw = Mock()
    rt.replay_to = Mock()
    assert rt.room(DOOR) is False  # No person in the room survey.
    rt.drone.move_forward_cm.assert_called_once_with(20)
    rt.log.assert_any_call('room_entry_step_completed', commanded_cm=20,
                           completed_commanded_cm=20, target_cm=20)
    assert rt.yaw.call_count == 8
    rt.replay_to.assert_called_once_with(0)


@pytest.mark.parametrize('opening', [None])
def test_missing_door_does_not_authorize_motion(opening):
    rt = make_runtime([opening] * 1000)
    with pytest.raises(RuntimeError, match='not reacquired'):
        rt.reacquire_door(DOOR, timeout=.01)
    rt.drone.move_forward_cm.assert_not_called()


def test_different_off_center_door_still_blocks_entry():
    rt = make_runtime([OTHER] * 10)
    with pytest.raises(RuntimeError, match='off-center'):
        rt.forward(50, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_repeated_frame_cannot_confirm_door():
    rt = make_runtime([DOOR])
    result = rt.observe()
    rt.observe.side_effect = None
    rt.observe.return_value = result
    with pytest.raises(RuntimeError, match='not reacquired'):
        rt.reacquire_door(DOOR, timeout=.01)


def test_unknown_tof_without_visual_option_still_blocks_room_entry():
    rt = make_runtime([DOOR] * 8)
    rt.args.visual_clearance = False
    rt.drone.read_tof_cm.return_value = None
    with pytest.raises(RuntimeError, match='clearance'):
        rt.room(DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def entry_runtime():
    rt = make_runtime([DOOR] * 20)
    rt.drone.read_tof_cm.return_value = None
    rt.drone.tello.send_read_command.return_value = 'tof 8191'
    rt.approval = Mock(return_value=True)
    return rt


def test_aligned_range_limit_entry_requires_separate_path_approval():
    rt = entry_runtime()
    rt.yaw = Mock()
    rt.replay_to = Mock()
    rt.room(DOOR)
    rt.drone.move_forward_cm.assert_called_once_with(20)
    rt.approval.assert_called_once_with(
        'Alignment complete: verify clear entry for 20cm (ToF UNKNOWN)')
    assert rt.drone.tello.send_read_command.call_count == 4


def test_range_limit_side_alignment_requires_its_own_approval():
    rt = make_runtime([None] * 10)
    rt.state = 'ROOM_ALIGNMENT'
    rt.drone.read_tof_cm.return_value = None
    rt.drone.tello.send_read_command.return_value = 'tof 8190'
    rt.approval = Mock(return_value=True)
    rt.forward(20, lateral_alignment=True)
    rt.drone.move_forward_cm.assert_called_once_with(20)
    rt.approval.assert_called_once_with(
        'Verify clear SIDE alignment path for 20cm (ToF UNKNOWN)')


@pytest.mark.parametrize('raw', ['error', 'tof bad', 'tof 600'])
def test_bad_response_or_close_obstacle_blocks_room_entry(raw):
    rt = entry_runtime()
    rt.drone.tello.send_read_command.return_value = raw
    with pytest.raises(RuntimeError):
        rt.forward(20, required_opening=DOOR)
    rt.approval.assert_not_called()
    rt.drone.move_forward_cm.assert_not_called()


def test_close_finite_tof_cannot_be_overridden():
    rt = entry_runtime()
    rt.drone.read_tof_cm.return_value = 60
    with pytest.raises(RuntimeError, match='clearance'):
        rt.forward(20, required_opening=DOOR)
    rt.approval.assert_not_called()
    rt.drone.move_forward_cm.assert_not_called()


@pytest.mark.parametrize('opening', [None, OTHER, (.9, (180, 50, 320, 450), 'doorway')])
def test_door_disappearing_or_shifting_after_approval_blocks_entry(opening):
    rt = entry_runtime()

    def approve(reason):
        frame = Frame(99, time.monotonic() + .001, SimpleNamespace(shape=(480, 640, 3)))
        # Use fresh timestamps at observation time, after the approval barrier.
        rt.observe.side_effect = lambda **kw: [Detection(
            Frame(99, time.monotonic(), frame.image), time.monotonic(), 1., (), opening)]
        return True

    rt.approval.side_effect = approve
    with pytest.raises(RuntimeError, match='approved_door'):
        rt.forward(20, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_person_appearing_after_entry_approval_blocks_motion():
    rt = entry_runtime()

    def approve(reason):
        rt.observe.side_effect = lambda **kw: [Detection(
            Frame(99, time.monotonic(), SimpleNamespace(shape=(480, 640, 3))),
            time.monotonic(), 1., ((0, 0, 10, 10),), DOOR)]
        return True

    rt.approval.side_effect = approve
    with pytest.raises(RuntimeError, match='person_detected'):
        rt.forward(20, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_declined_entry_does_not_move():
    rt = entry_runtime()
    rt.approval.return_value = False
    with pytest.raises(RuntimeError, match='not approved'):
        rt.forward(20, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_sensor_timeout_does_not_authorize_entry():
    rt = entry_runtime()
    rt.drone.tello.send_read_command.side_effect = TimeoutError('no reply')
    with pytest.raises(TimeoutError):
        rt.forward(20, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_stop_interrupts_door_reacquisition():
    rt = make_runtime([DOOR])
    rt.check.side_effect = RuntimeError('stop requested')
    with pytest.raises(RuntimeError, match='stop requested'):
        rt.reacquire_door(DOOR)
    rt.drone.move_forward_cm.assert_not_called()


def test_full_entry_distance_before_panorama():
    rt = make_runtime([DOOR] * 100)
    rt.args.room_entry_cm = 150
    rt.drone.read_tof_cm.return_value = 220
    rt.yaw = Mock(side_effect=lambda degrees: (
        sum(c.args[0] for c in rt.drone.move_forward_cm.call_args_list) == 150
        or pytest.fail('panorama started before all entry travel completed')))
    rt.replay_to = Mock()
    rt.barrier = Mock()
    rt.room(DOOR)
    assert [c.args[0] for c in rt.drone.move_forward_cm.call_args_list] == [150]
    assert rt.yaw.call_count == 8
    assert rt.route == [('forward', 150)]
    rt.log.assert_any_call('room_entry_travel_completed', commanded_cm=150,
                          physical_crossing_verified=False)


def test_blocked_single_entry_never_starts_panorama():
    rt = make_runtime([DOOR] * 100)
    rt.args.room_entry_cm = 150
    rt.drone.read_tof_cm.return_value = 120
    rt.barrier = Mock()
    rt.yaw = Mock()
    with pytest.raises(RuntimeError, match='clearance'):
        rt.room(DOOR)
    rt.drone.move_forward_cm.assert_not_called()
    rt.yaw.assert_not_called()


def test_unknown_range_requires_one_approval_for_full_entry():
    rt = make_runtime([DOOR] * 100)
    rt.args.room_entry_cm = 150
    rt.drone.read_tof_cm.return_value = None
    rt.drone.tello.send_read_command.return_value = 'tof 8191'
    rt.approval = Mock(return_value=True)
    rt.barrier = Mock()
    rt.advance_into_room(DOOR)
    assert rt.approval.call_count == 1
    assert rt.drone.tello.send_read_command.call_count == 4
    rt.drone.move_forward_cm.assert_called_once_with(150)
    rt.approval.assert_called_with(
        'Alignment complete: verify clear entry for 150cm (ToF UNKNOWN)')


def test_fifty_cm_entry_needs_one_hundred_ten_cm_finite_clearance():
    rt = entry_runtime()
    rt.drone.read_tof_cm.return_value = 105
    with pytest.raises(RuntimeError, match='clearance'):
        rt.forward(50, required_opening=DOOR)
    rt.drone.move_forward_cm.assert_not_called()
    rt.approval.assert_not_called()


@pytest.mark.parametrize('tof', [None, 220])
def test_aligned_entry_does_not_require_any_new_door_detection(tof):
    rt = make_runtime([None] * 30)
    rt.args.room_entry_cm = 150
    rt.drone.read_tof_cm.return_value = tof
    rt.drone.tello.send_read_command.return_value = 'tof 8191'
    rt.approval = Mock(return_value=True)
    rt.reacquire_door = Mock(side_effect=AssertionError('must not reacquire after alignment'))
    rt.advance_into_room(DOOR)
    rt.drone.move_forward_cm.assert_called_once_with(150)
    rt.reacquire_door.assert_not_called()


def test_aligned_entry_still_blocks_person_after_path_approval():
    rt = make_runtime([None] * 30)
    rt.args.room_entry_cm = 150
    rt.drone.read_tof_cm.return_value = None
    rt.drone.tello.send_read_command.return_value = 'tof 8191'
    def approve(reason):
        rt.observe.side_effect = lambda **kw: [Detection(
            Frame(99, time.monotonic(), SimpleNamespace(shape=(480, 640, 3))),
            time.monotonic(), 1., ((0, 0, 10, 10),), None)]
        return True
    rt.approval = Mock(side_effect=approve)
    with pytest.raises(RuntimeError, match='person_detected'):
        rt.advance_into_room(DOOR)
    rt.drone.move_forward_cm.assert_not_called()
