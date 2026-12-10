from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from corridor_runtime import Runtime


def runtime(heights):
    rt = Runtime(Mock(), {}, SimpleNamespace())
    rt.drone.tello.get_distance_tof.side_effect = heights
    rt.observe = Mock()
    rt.check = Mock()
    rt.log = Mock()
    rt.barrier = Mock()
    rt.stop.wait = Mock(return_value=False)
    return rt


def test_already_at_eighty_does_not_add_twenty():
    rt = runtime([80]*3)
    rt.set_takeoff_height(80)
    rt.drone.move_up_cm.assert_not_called()
    rt.drone.tello.move_down.assert_not_called()


def test_target_150_from_logged_takeoff_height_87():
    rt = runtime([87]*3 + [127]*3 + [150]*3)
    rt.set_takeoff_height(150)
    assert rt.drone.move_up_cm.call_args_list == [call(40), call(23)]
    rt.drone.tello.move_down.assert_not_called()
    rt.log.assert_any_call('takeoff_height_ready', target_cm=150,
                           measured_cm=150, tolerance_cm=10)


@pytest.mark.parametrize('start, direction', [(60, 'up'), (100, 'down')])
def test_height_correction_is_relative_to_sensor(start, direction):
    rt = runtime([start]*3 + [80]*3)
    rt.set_takeoff_height(80)
    if direction == 'up':
        rt.drone.move_up_cm.assert_called_once_with(20)
        rt.drone.tello.move_down.assert_not_called()
    else:
        rt.drone.tello.move_down.assert_called_once_with(20)
        rt.drone.move_up_cm.assert_not_called()


@pytest.mark.parametrize('height', [None, 0, 8190, float('nan'), float('inf')])
def test_invalid_height_never_commands_vertical_motion(height):
    rt = runtime([height]*3)
    with pytest.raises(RuntimeError, match='invalid downward'):
        rt.set_takeoff_height(80)
    rt.drone.move_up_cm.assert_not_called()
    rt.drone.tello.move_down.assert_not_called()


def test_unstable_height_is_rejected():
    rt = runtime([60, 90, 80])
    with pytest.raises(RuntimeError, match='unstable'):
        rt.set_takeoff_height(80)
    rt.drone.move_up_cm.assert_not_called()


def test_sensor_not_changing_cannot_cause_unbounded_climb():
    rt = runtime([60]*12)
    with pytest.raises(RuntimeError, match='not reached'):
        rt.set_takeoff_height(80)
    assert rt.drone.move_up_cm.call_count == 3


def test_stop_prevents_height_command():
    rt = runtime([60]*3)
    rt.check.side_effect = RuntimeError('stop requested')
    with pytest.raises(RuntimeError, match='stop requested'):
        rt.set_takeoff_height(80)
    rt.drone.move_up_cm.assert_not_called()
