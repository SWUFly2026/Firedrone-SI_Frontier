from types import SimpleNamespace as NS
import pytest
import classroom_fusion_runtime as module
from classroom_fusion_runtime import FusionRuntime
from fusion_route import Motion
from person_fusion import RangeSample
from test_fusion_mission import runtime, ClockStop


def test_final_approach_inserted_with_own_approval(monkeypatch):
    rt, calls = runtime()
    rt.args.final_standoff_cm = 30
    tracker = NS(latest=True, start=lambda: tracker, close=lambda: calls.append('tracker_close'))
    monkeypatch.setattr(module, 'RouteTracker', lambda *a: tracker)
    rt.approach_fused = lambda: calls.append('approach')
    rt.approach_final = lambda: calls.append('final')
    rt.verify_signal = lambda: calls.append('recheck')
    rt.signal = lambda: calls.append('EXIT')
    rt.return_fused = lambda: calls.append('return')
    rt.mission()
    assert calls == ['person', 'approval', 'person', 'preflight', 'takeoff', 'approval', 'approach',
                     'approval', 'final', 'recheck', 'EXIT', 'approval', 'return', 'tracker_close',
                     'hover', 'land']


def test_declined_final_approach_lands_without_exit(monkeypatch):
    rt, calls = runtime()
    rt.args.final_standoff_cm = 30
    answers = iter([True, True, False])
    rt.approval = lambda reason: next(answers)
    tracker = NS(latest=True, start=lambda: tracker, close=lambda: None)
    monkeypatch.setattr(module, 'RouteTracker', lambda *a: tracker)
    rt.approach_fused = lambda: calls.append('approach')
    rt.approach_final = lambda: calls.append('final')
    rt.signal = lambda: calls.append('EXIT')
    rt.mission()
    assert 'final' not in calls and 'EXIT' not in calls and calls[-2:] == ['hover', 'land']


def final_setup(monkeypatch, ranges):
    rt, calls = runtime()
    rt.args.final_standoff_cm = 30
    clock = ClockStop()
    rt.stop = clock
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock.t)
    seq = [0]

    def latest():
        seq[0] += 1
        cm = ranges[min(seq[0]//4, len(ranges)-1)]
        return RangeSample(seq[0]//4+1, clock.t-.05, clock.t, cm)
    poller = NS(error=None, start=lambda: poller, close=lambda: calls.append('poller_close'),
                latest=NS(get=latest))
    monkeypatch.setattr(module, 'ToFPoller', lambda *a: poller)
    lease = NS(error=None, start=lambda: lease, close=lambda: calls.append('lease_close'),
               update=lambda command, until: calls.append(('rc', command)))
    monkeypatch.setattr(module, 'RcLease', lambda *a: lease)
    rt.drone.tello.send_rc_control = lambda *a: None
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 0, 0, 0), (0, 0), 10), add_straight=lambda *a: calls.append(('added', a)))
    return rt, calls


def test_final_creep_reaches_standoff_and_zeroes_rc_before_joining(monkeypatch):
    rt, calls = final_setup(monkeypatch, [80, 72, 64, 56, 48, 40, 34, 31, 30, 30, 30, 30])
    rt.approach_final()
    rcs = [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'rc']
    assert any(c[1] > 0 for c in rcs) and rcs[-1] == (0, 0, 0, 0)
    assert calls[-2:] == ['lease_close', 'poller_close']


def test_final_creep_aborts_on_breach(monkeypatch):
    rt, calls = final_setup(monkeypatch, [60, 50, 40, 30, 19])
    with pytest.raises(RuntimeError, match='breach'):
        rt.approach_final()
    assert calls[-2:] == ['lease_close', 'poller_close']


def test_verify_signal_uses_fresh_tof_in_final_mode():
    rt, _ = runtime()
    rt.args.final_standoff_cm = 30
    rt.drone.read_tof_cm = lambda: 32.0
    rt.verify_signal()
    rt.drone.read_tof_cm = lambda: 60.0
    with pytest.raises(RuntimeError, match='moved'):
        rt.verify_signal()


def test_final_creep_tolerates_samples_up_to_half_a_second_old(monkeypatch):
    rt, calls = runtime()
    rt.args.final_standoff_cm = 30
    clock = ClockStop()
    rt.stop = clock
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock.t)
    rt.drone.tello.send_rc_control = lambda *a: None
    seq = [0]

    def latest():
        seq[0] += 1
        cm = max(30, 100-seq[0]//3)
        return RangeSample(seq[0]//3+1, clock.t-.45, clock.t-.3, cm)     # always ~0.45s old
    poller = NS(error=None, start=lambda: poller, close=lambda: calls.append('poller_close'),
                latest=NS(get=latest))
    monkeypatch.setattr(module, 'ToFPoller', lambda *a: poller)
    lease = NS(error=None, start=lambda: lease, close=lambda: calls.append('lease_close'),
               update=lambda command, until: calls.append(('rc', command)))
    monkeypatch.setattr(module, 'RcLease', lambda *a: lease)
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 0, 0, 0), (0, 0), 10), add_straight=lambda *a: calls.append(('added', a)))
    rt.approach_final()
    assert any(c[1][1] > 0 for c in calls if isinstance(c, tuple) and c[0] == 'rc')


def test_final_creep_stops_after_one_and_a_half_seconds_of_stale_tof(monkeypatch):
    rt, calls = final_setup(monkeypatch, [60])
    rt.stop = ClockStop()
    clock = rt.stop
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock.t)
    stale = RangeSample(1, clock.t-5, clock.t-4.9, 60)
    rt.approach_final.__func__  # keep reference
    poller = NS(error=None, start=lambda: poller, close=lambda: calls.append('poller_close'),
                latest=NS(get=lambda: stale))
    monkeypatch.setattr(module, 'ToFPoller', lambda *a: poller)
    with pytest.raises(RuntimeError, match='stale'):
        rt.approach_final()
    assert calls[-2:] == ['lease_close', 'poller_close']


def test_final_creep_survives_a_brief_out_of_range_reading(monkeypatch):
    inf = float('inf')
    rt, calls = final_setup(monkeypatch, [80, 76, 72, inf, 68, 64, 60, 56, 52, 48, 44, 40, 36, 33, 32, 31, 30, 30, 30, 30, 30, 30])
    rt.approach_final()                      # 0.2s of 'inf' must not abort
    assert [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'rc'][-1] == (0, 0, 0, 0)


def test_final_creep_stops_when_out_of_range_persists(monkeypatch):
    inf = float('inf')
    rt, calls = final_setup(monkeypatch, [62] + [inf]*40)
    with pytest.raises(RuntimeError, match='invalid'):
        rt.approach_final()
    assert calls[-2:] == ['lease_close', 'poller_close']


def test_final_arrival_adds_untracked_creep_distance_to_route(monkeypatch):
    rt, calls = final_setup(monkeypatch, [90, 84, 78, 72, 66, 60, 54, 48, 42, 36, 33, 31, 30, 30, 30, 30, 30, 30])
    rt.approach_final()
    added = [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'added']
    assert added and 55 < added[0][0] < 65


def test_vision_correction_may_turn_more_than_15_degrees_without_abort(monkeypatch):
    """Flight log aborted with 'heading outside envelope' while correctly turning to the person."""
    from runtime_core import Frame, Detection
    rt, calls = final_setup(monkeypatch, [90, 84, 78, 72, 66, 60, 54, 48, 42, 36, 33, 31, 30, 30, 30, 30, 30, 30])
    clock = rt.stop
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 25, 0, 0), (0, 0), 10),
                    add_straight=lambda *a: calls.append(('added', a)))
    rt.results = NS(get=lambda: Detection(Frame(1, clock.t-.1, NS(shape=(720, 960, 3))), clock.t, 100,
                                          ((430, 100, 530, 600),), None))          # centred person
    rt.approach_final()                                                             # no RuntimeError
    assert [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'rc'][-1] == (0, 0, 0, 0)


def test_heading_hold_follows_the_last_seen_orientation_not_the_start_heading(monkeypatch):
    from runtime_core import Frame, Detection
    rt, calls = final_setup(monkeypatch, [90, 84, 78, 72, 66, 60, 54, 48, 42, 36, 33, 31, 30, 30, 30, 30, 30, 30])
    clock = rt.stop
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 30, 0, 0), (0, 0), 10),
                    add_straight=lambda *a: None)
    n = [0]

    def results():                                    # person seen on alternate frames only
        n[0] += 1
        people = ((430, 100, 530, 600),) if n[0] % 2 else ()
        return Detection(Frame(n[0], clock.t-.1, NS(shape=(720, 960, 3))), clock.t, 100, people, None)
    rt.results = NS(get=results)
    rt.approach_final()
    yaws = [c[1][3] for c in calls if isinstance(c, tuple) and c[0] == 'rc']
    # heading-hold must NOT pull back toward the start heading (0): that would be a steady -4/-5
    assert not any(y <= -4 for y in yaws)
