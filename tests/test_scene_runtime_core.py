import math
import time
from types import SimpleNamespace
import pytest
from scene_runtime import Runtime
from runtime_core import Frame, Detection, Latest, inverse_route, clearance_ok, centered, verified_path


def test_pre_rotation_and_expired_frames_rejected():
    d = Detection(Frame(1, 10., None), 10.2, 200, (), None)
    assert d.usable(10.3, 9., 1.)
    assert not d.usable(10.3, 10., 1.)
    assert not d.usable(12., 9., 1.)


def test_latest_slot_does_not_queue():
    slot = Latest()
    for i in range(100):
        slot.put(i)
    assert slot.get() == 99


def test_unknown_range_blocks_movement():
    for value in (None, float('nan'), float('inf'), 0, 99):
        assert not clearance_ok(value, 40, 60)
    assert clearance_ok(100, 40, 60)


def test_route_restores_position_and_heading_after_turns():
    route = [('forward',40),('yaw',90),('forward',20),('yaw',-10),('forward',20)]
    x, y, yaw = 0., 0., 0.
    for kind, value in route + inverse_route(route):
        if kind == 'yaw':
            yaw += value
        else:
            x += value*math.sin(math.radians(yaw))
            y += value*math.cos(math.radians(yaw))
    assert abs(x) < 1e-8 and abs(y) < 1e-8 and abs(yaw) < 1e-8


def test_unmapped_detour_is_not_invented():
    graph = {'room':['door'], 'door':['room','exit'], 'exit':['door']}
    assert verified_path(graph, 'room', 'exit') == ['room','door','exit']
    assert verified_path(graph, 'room', 'exit', [('door','exit')]) is None


def test_box_presence_is_not_alignment_success():
    assert not centered((0,0,20,100), 100)
    assert centered((40,0,60,100), 100)


class FakeDrone:
    def __init__(self, tof):
        self.tof, self.moves = tof, []
        self.tello = SimpleNamespace(get_battery=lambda: 80)
    def read_tof_cm(self):
        return self.tof
    def move_forward_cm(self, cm):
        self.moves.append(cm)


def runtime(tof):
    drone = FakeDrone(tof)
    rt = Runtime(drone, {}, SimpleNamespace(max_age=1.0))
    frame = Frame(1, time.monotonic(), None)
    rt.frames.put(frame)
    rt.after = frame.decoded_at - .1
    rt.results.put(Detection(frame, time.monotonic(), 1., (), None))
    return rt


def test_live_forward_never_sends_command_for_unknown_tof():
    rt = runtime(None)
    with pytest.raises(RuntimeError, match='clearance'):
        rt.forward(40)
    assert rt.drone.moves == [] and rt.route == []


def test_live_completed_command_is_recorded():
    rt = runtime(120)
    rt.forward(40)
    assert rt.drone.moves == [40]
    assert rt.route == [('forward', 40)]


def test_failed_command_is_not_recorded_as_completed():
    rt = runtime(120)
    def fail(cm):
        raise RuntimeError('uncertain partial motion')
    rt.drone.move_forward_cm = fail
    with pytest.raises(RuntimeError):
        rt.forward(40)
    assert rt.route == []


@pytest.mark.parametrize('ascent_fails', [False, True])
def test_ascent_precedes_corridor_and_failure_prevents_forward(ascent_fails):
    rt = runtime(120)
    rt.args.arm, rt.args.steps = True, 1
    rt.args.corridor_mode = 'step-scan'
    calls = []
    rt.approval = lambda reason: True
    rt.check = lambda: None
    rt.observe = lambda **kwargs: [SimpleNamespace(people=())]
    rt.drone.takeoff = lambda: calls.append('takeoff')
    rt.drone.tello.set_speed = lambda speed: calls.append(('speed', speed))
    def up(cm):
        calls.append(('up', cm))
        if ascent_fails:
            raise RuntimeError('ascent failed')
    def forward(cm):
        calls.append(('forward', cm))
        raise RuntimeError('end test before scan')
    rt.drone.move_up_cm = up
    rt.forward = forward
    rt.drone.land = lambda: calls.append('land')
    rt.mission()
    expected = ['takeoff', ('speed', 10), ('up', 45)]
    if not ascent_fails:
        expected.append(('forward', 40))
    assert calls == expected + ['land']
