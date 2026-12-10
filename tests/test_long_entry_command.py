from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from drone.controller import DroneController
from corridor_runtime import Runtime


@pytest.mark.parametrize('response', ['ok', 'Aborting command: no response', 'error'])
def test_200cm_command_sent_once_even_when_response_missing(response):
    drone = object.__new__(DroneController)
    drone.tello = Mock()
    drone.tello.send_command_with_return.return_value = response
    if response == 'ok':
        drone.move_forward_cm(200)
    else:
        with pytest.raises(RuntimeError, match='movement uncertain'):
            drone.move_forward_cm(200)
    drone.tello.send_command_with_return.assert_called_once_with('forward 200', timeout=30)
    drone.tello.move_forward.assert_not_called()


def test_default_entry_is_one_200cm_move():
    rt = Runtime(Mock(), {}, SimpleNamespace())
    rt.forward = Mock()
    rt.log = Mock()
    door = (.9, (300, 0, 660, 720), 'open doorway')
    rt.advance_into_room(door)
    rt.forward.assert_called_once_with(200, required_opening=door, entry_aligned=True)
