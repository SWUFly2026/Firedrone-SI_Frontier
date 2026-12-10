from types import SimpleNamespace
from unittest.mock import Mock, call
import pytest

from corridor_runtime import Runtime


def make_runtime(steps):
    rt = Runtime(Mock(), {}, SimpleNamespace(arm=True, steps=steps))
    rt.check = Mock()
    rt.approval = Mock(return_value=True)
    rt.forward = Mock()
    rt.yaw = Mock()
    rt.replay_to = Mock()
    rt.guide = Mock()
    rt.inspect_right = Mock(return_value=None)
    rt.set_takeoff_height = Mock()
    rt.observe = Mock(side_effect=lambda count=1: [
        SimpleNamespace(people=(), opening=None) for _ in range(count)
    ])
    return rt


def test_continuous_search_passes_three_cycles_and_lands_on_stop():
    rt = make_runtime(0)

    def check():
        if rt.forward.call_count == 5:
            raise RuntimeError('stop requested')

    rt.check.side_effect = check
    rt.mission()
    assert rt.forward.call_count == 5
    assert rt.forward.call_args_list == [call(40)] * 5
    assert rt.yaw.call_count == 10
    rt.replay_to.assert_not_called()
    rt.drone.land.assert_called_once()
    assert rt.done.is_set()
    rt.set_takeoff_height.assert_called_once_with(150)


def test_explicit_three_cycles_still_returns():
    rt = make_runtime(3)
    rt.mission()
    assert rt.forward.call_count == 3
    rt.replay_to.assert_called_once_with(0)
    rt.drone.land.assert_called_once()


def test_continuous_search_still_guides_person_and_finishes():
    rt = make_runtime(0)

    def observe(count=1):
        people = ((0, 0, 20, 20),) if rt.forward.call_count >= 4 else ()
        return [SimpleNamespace(people=people, opening=None) for _ in range(count)]

    rt.observe.side_effect = observe
    rt.mission()
    assert rt.forward.call_count == 4
    rt.guide.assert_called_once()
    rt.drone.land.assert_called_once()
    assert rt.done.is_set()


def test_height_argument_is_used():
    rt = make_runtime(1)
    rt.args.takeoff_height_cm = 100
    rt.mission()
    rt.set_takeoff_height.assert_called_once_with(100)


def test_failed_rise_lands_without_forward_motion():
    rt = make_runtime(1)
    rt.set_takeoff_height.side_effect = RuntimeError('height adjustment failed')
    rt.mission()
    rt.forward.assert_not_called()
    rt.drone.land.assert_called_once()


@pytest.mark.parametrize('door_found', [False, True])
def test_no_door_or_skipped_door_continues_forward_then_right_scan(door_found):
    rt = make_runtime(3)
    door = (.9, (240, 50, 400, 450), 'door')
    rt.inspect_right.return_value = door if door_found else None
    rt.observe.side_effect = lambda **kw: [SimpleNamespace(people=(), opening=door)]
    rt.approval.side_effect = lambda reason: reason.startswith('TAKEOFF')
    rt.room = Mock()
    order = Mock()
    order.attach_mock(rt.forward, 'forward')
    order.attach_mock(rt.yaw, 'yaw')
    order.attach_mock(rt.inspect_right, 'inspect')
    rt.mission()
    assert order.mock_calls == [call.forward(40), call.yaw(90), call.inspect(), call.yaw(-90)] * 3
    rt.room.assert_not_called()
    assert rt.error is None


def test_entry_selection_calls_room_before_restoring_corridor_heading():
    rt = make_runtime(2)
    door = (.9, (240, 50, 400, 450), 'door')
    rt.inspect_right.side_effect = [door, None]
    rt.room = Mock(return_value=False)
    order = Mock()
    for name in ['forward', 'yaw', 'inspect_right', 'room']:
        order.attach_mock(getattr(rt, name), name)
    rt.mission()
    assert order.mock_calls == [
        call.forward(40), call.yaw(90), call.inspect_right(), call.room(door), call.yaw(-90),
        call.forward(40), call.yaw(90), call.inspect_right(), call.yaw(-90)]
    assert rt.error is None
