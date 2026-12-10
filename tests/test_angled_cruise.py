import math
from types import SimpleNamespace
import pytest
from angled_cruise import AngledCruise, VelocityMeter, body_command, distance_budget
from runtime_core import inverse_route


class Clock:
    def __init__(self):
        self.now = 0.
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


def test_body_mix_moves_along_corridor_not_right_wall():
    right, forward = body_command(-45)
    assert right < 0 < forward
    angle = math.radians(45)
    assert abs(right*math.cos(angle)+forward*math.sin(angle)) < 1e-6


def test_yaw_error_changes_velocity_mix_to_preserve_world_bearing():
    # Nose drifted 5 degrees further right, so travel is -50 from nose.
    r, f = body_command(-50)
    assert r < f*-1


def test_unknown_range_never_authorizes_one_meter():
    for distance in (None, 99, float('nan')):
        with pytest.raises(RuntimeError):
            distance_budget(distance)
    assert distance_budget(120) == 60
    assert distance_budget(200) == 100


def test_stale_state_dict_blocks_motion():
    clock = Clock()
    tello = SimpleNamespace(get_current_state=lambda: state)
    state = dict(yaw=45, vgx=1, vgy=-1)
    meter = VelocityMeter(tello, clock)
    with pytest.raises(RuntimeError, match='stalled'):
        meter.sample()
    state = dict(state)  # actual packet replacement, not merely reading again
    assert meter.sample()[1] == pytest.approx(10*math.sqrt(2))
    clock.sleep(.4)
    with pytest.raises(RuntimeError, match='stalled'):
        meter.sample()


def run_case(guard=lambda: None, sample=lambda:(45,10), distance=20, tof=100):
    clock, sent = Clock(), []
    cruise = AngledCruise(lambda *rc: sent.append(rc), sample, guard,
                          lambda: tof, clock, clock.sleep)
    return cruise, sent


def test_distance_is_integrated_not_derived_from_rc_setting():
    cruise, sent = run_case()
    assert cruise.run(20,45) == 'distance_limit'
    assert 15 <= cruise.travelled <= 16
    assert any(rc[0] < 0 < rc[1] for rc in sent)
    assert sent[-1] == (0,0,0,0)


@pytest.mark.parametrize('reason', ['door', 'person', 'object'])
def test_detection_stops_before_new_rc(reason):
    cruise, sent = run_case(guard=lambda: reason)
    assert cruise.run(20,45) == reason
    assert sent == [(0,0,0,0)]


def test_guard_failure_always_sends_zero():
    def guard():
        raise RuntimeError('stale vision')
    cruise, sent = run_case(guard=guard)
    with pytest.raises(RuntimeError, match='stale vision'):
        cruise.run(20,45)
    assert sent[-1] == (0,0,0,0)


def test_range_query_only_occurs_with_zero_rc():
    cruise, sent = run_case()
    def query():
        assert sent[-1] == (0,0,0,0)
        return 100
    cruise.distance_query = query
    cruise.run(20,45)


def test_yaw_drift_aborts_before_motion():
    cruise, sent = run_case(sample=lambda:(80,10))
    with pytest.raises(RuntimeError, match='heading drift'):
        cruise.run(20,45)
    assert all(rc == (0,0,0,0) for rc in sent)


def test_inverse_angled_route_returns_estimated_position():
    route = [('yaw',45), ('rc',(-45,50)), ('yaw',10), ('forward',20)]
    x, y, yaw = 0.,0.,0.
    for kind, value in route + inverse_route(route):
        if kind == 'yaw':
            yaw += value
        else:
            bearing, distance = value if kind == 'rc' else (0,value)
            x += distance*math.sin(math.radians(yaw+bearing))
            y += distance*math.cos(math.radians(yaw+bearing))
    assert abs(x) < 1e-8 and abs(y) < 1e-8 and abs(yaw) < 1e-8


def test_runtime_door_stop_never_steers_into_bbox(monkeypatch):
    from scene_runtime import Runtime
    import scene_runtime as live
    drone = SimpleNamespace(tello=object(), read_tof_cm=lambda:120)
    rt = Runtime(drone, {}, SimpleNamespace(max_age=1))
    rt.corridor_heading = 0
    front = SimpleNamespace(people=(), obstacles=())
    door = SimpleNamespace(opening=(.9,(40,0,60,100),'door'),
                           frame=SimpleNamespace(image=SimpleNamespace(shape=(100,100,3))))
    rt.observe = lambda count=1: [door]*count if count==3 else [front]
    monkeypatch.setattr(live, 'VelocityMeter', lambda t: SimpleNamespace(prime=lambda:(0,0)))
    calls = []
    rt.yaw = lambda a: calls.append(('yaw',a))
    rt.rc_translation = lambda *args, **kwargs: 'door'
    rt.approval = lambda reason: True
    rt.room = lambda: calls.append(('stationary_aperture_check',)) or False
    with pytest.raises(RuntimeError, match='entry unverified'):
        rt.angled_segment()
    assert calls == [('yaw',45), ('stationary_aperture_check',)]
