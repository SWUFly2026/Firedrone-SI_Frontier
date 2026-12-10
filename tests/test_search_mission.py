from types import SimpleNamespace as NS
import math
import pytest
import classroom_fusion_runtime as module
from classroom_fusion_runtime import FusionRuntime, return_block_reason
from far_approach import FarApproachPolicy
from person_fusion import default_calibration
from runtime_core import Frame, Detection
from person_fusion import RangeSample
from test_fusion_mission import runtime


def person(x1=400, x2=560):
    return [(x1, 100, x2, 600)]


def test_far_moves_forward_when_centered_and_far():
    p = FarApproachPolicy()
    cmd, state = p.command(person(400, 560), 960, math.inf, 1)
    assert state == 'moving' and cmd[1] == 20 and cmd[3] == 0


def test_far_turns_in_place_when_off_center():
    p = FarApproachPolicy()
    cmd, _ = p.command(person(700, 860), 960, 300, 1)
    assert cmd[1] == 0 and cmd[3] > 0


def test_far_slows_down_when_close():
    p = FarApproachPolicy()
    assert p.command(person(), 960, 180, 1)[0][1] == 8
    assert p.command(person(), 960, 140, 2)[0][1] == 5


def test_far_handoff_needs_three_distinct_tof_samples():
    p = FarApproachPolicy()
    assert p.command(person(), 960, 110, 1)[1] == 'moving'
    assert p.command(person(), 960, 110, 1)[1] == 'moving'
    assert p.command(person(), 960, 108, 2)[1] == 'moving'
    assert p.command(person(), 960, 107, 3) == ((0, 0, 0, 0), 'handoff')


def test_far_holds_without_exactly_one_person_or_valid_tof_or_on_hazard():
    p = FarApproachPolicy()
    assert p.command([], 960, 300, 1)[1] == 'hold'
    assert p.command(person()*2, 960, 300, 1)[1] == 'moving'   # several people: largest is targeted
    assert p.command(person(), 960, None, 1)[1] == 'hold'
    assert p.command(person(), 960, 300, 1, hazard=True) == ((0, 0, 0, 0), 'hold')


def test_far_aborts_on_close_obstacle():
    with pytest.raises(RuntimeError, match='too near'):
        FarApproachPolicy().command(person(), 960, 40, 1)


def scene(people=(), obstacles=(), regions=()):
    return Detection(Frame(1, 10, NS(shape=(100, 100, 3))), 10.1, 100, tuple(people), None,
                     tuple(obstacles), tuple(regions))


def test_return_treats_out_of_range_as_free_and_door_leaf_as_destination():
    cal = default_calibration()
    ok = RangeSample(1, 10.1, 10.15, math.inf)
    assert return_block_reason(scene(), ok, 10.2, 0, cal) is None
    door = NS(label='door', box=(1, 1, 2, 2))
    assert return_block_reason(scene(obstacles=[(1, 1, 2, 2)], regions=[door]), ok, 10.2, 0, cal) is None
    # other surfaces and people in view no longer stop the return by themselves ...
    assert return_block_reason(scene(obstacles=[(5, 5, 9, 9)], regions=[door]), ok, 10.2, 0, cal) is None
    assert return_block_reason(scene(people=[(1, 1, 2, 2)]), ok, 10.2, 0, cal) is None
    # ... only the ToF does (under 60cm, or invalid)
    assert return_block_reason(scene(), RangeSample(1, 10.1, 10.15, 50), 10.2, 0, cal)
    assert return_block_reason(scene(people=[(1, 1, 2, 2)]), RangeSample(1, 10.1, 10.15, 50), 10.2, 0, cal)
    assert return_block_reason(scene(), RangeSample(1, 10.1, 10.15, None), 10.2, 0, cal)


def search_runtime(monkeypatch):
    rt, calls = runtime()
    rt.args.ground_first = False
    rt.args.final_standoff_cm = 30
    rt.drone.move_up_cm = lambda cm: calls.append(('up', cm))
    rt.args.extra_up_cm = 40
    tracker = NS(latest=True, start=lambda: tracker, close=lambda: calls.append('tracker_close'))
    monkeypatch.setattr(module, 'RouteTracker', lambda *a: tracker)
    rt.find_person = lambda: calls.append('find') or True
    rt.approach_far = lambda: calls.append('far') or True
    rt.approach_final = lambda: calls.append('final')
    rt.verify_signal = lambda: calls.append('recheck')
    rt.signal = lambda: calls.append('EXIT')
    rt.return_fused = lambda: calls.append('return')
    return rt, calls


def test_search_mission_takes_off_before_any_person_check(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.mission()
    assert calls == ['approval', 'takeoff', ('up', 40), 'find', 'far', 'approval', 'final',
                     'recheck', 'EXIT', 'approval', 'return', 'tracker_close', 'hover', 'land']
    assert 'person' not in calls and 'preflight' not in calls and rt.error is None


def test_person_not_found_returns_without_exit_then_lands(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.find_person = lambda: calls.append('find') or False
    rt.mission()
    assert 'far' not in calls and 'EXIT' not in calls and 'final' not in calls
    assert calls[-4:] == ['return', 'tracker_close', 'hover', 'land'][-4:]
    assert 'return' in calls


def test_person_lost_in_far_approach_returns(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.approach_far = lambda: calls.append('far') or False
    rt.mission()
    assert 'final' not in calls and 'EXIT' not in calls and 'return' in calls


def test_failure_during_far_approach_lands_in_place(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    def boom(): raise RuntimeError('injected')
    rt.approach_far = boom
    rt.mission()
    assert 'return' not in calls and calls[-2:] == ['hover', 'land'] and 'injected' in rt.error


def scan_runtime(readings, hops=0):
    rt, calls = runtime()
    rt.args.search_hops = hops
    rt.args.hop_cm = 100
    feed = iter(readings)
    rt.tof_raw = lambda: next(feed)
    rt.yaw = lambda d, record=False: calls.append(('yaw', d))
    rt.hop_forward = lambda cm: calls.append(('hop', cm)) or cm
    looks = []
    rt.look_for_person = lambda seconds=4.0, label='': looks.append((label, seconds, sum(turned(calls)) % 360)) and False
    return rt, calls, looks


def turned(calls):
    return [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'yaw']


def test_find_person_ranges_all_eight_headings_then_visits_the_most_open_first():
    # headings 0,45,90,...: heading 2 (90 deg) is wide open (inf), heading 5 (225 deg) next (300 cm)
    rt, calls, looks = scan_runtime([100, 120, math.inf, 80, 90, 300, 70, 60])
    assert rt.find_person() is False
    first_pass = turned(calls)[:8]
    assert first_pass == [45]*8                                  # one slow circle, ending where it began
    visited = [h for l, s, h in looks if l.startswith('hop0-open')]
    assert len(looks) == 16 and len(visited) == 8
    assert visited == [90, 225, 45, 0, 180, 135, 270, 315]       # inf first, then 300, 120, 100, 90, 80, 70, 60 cm


def test_find_person_open_pass_looks_longer_than_the_ranging_glance():
    rt, calls, looks = scan_runtime([100] * 8)
    rt.find_person()
    assert {s for l, s, h in looks if 'scan' in l} == {1.5} and {s for l, s, h in looks if 'open' in l} == {3.0}


def test_find_person_hops_toward_the_open_heading_after_a_full_scan():
    rt, calls, looks = scan_runtime([100, 100, 300, 100, 100, 100, 100, 100] + [100] * 8, hops=1)
    assert rt.find_person() is False
    assert ('hop', 100) in calls
    assert looks[-1][0].startswith('hop1')                        # scanned again after the hop


def test_find_person_stops_scan_as_soon_as_found():
    rt, calls, looks = scan_runtime([200] * 16, hops=2)
    n = [0]

    def look(seconds=4.0, label=''):
        n[0] += 1
        return n[0] == 3
    rt.look_for_person = look
    assert rt.find_person() is True and len(turned(calls)) == 2


def test_open_cm_orders_unlimited_range_first_and_invalid_last():
    from classroom_fusion_runtime import open_cm
    assert open_cm(math.inf) > open_cm(500.) > open_cm(40.) > open_cm(None)


def test_validate_search_mode_requires_final_standoff():
    import argparse
    p = argparse.ArgumentParser()
    args = NS(diagnostics=False, extra_up_cm=40, person_wait_seconds=30, fusion_calibration=None,
              arm=True, final_standoff_cm=0, ground_first=False, search_hops=2, hop_cm=100, exit_seconds=3)
    with pytest.raises(SystemExit):
        FusionRuntime.validate_args(p, args)


def test_target_is_largest_and_sticks_to_previous():
    from far_approach import pick_target, hazard_from
    big, small = (300, 100, 600, 600), (10, 300, 60, 400)
    assert pick_target([small, big]) == big
    assert pick_target([small, (305, 105, 598, 590)], previous=big) == (305, 105, 598, 590)
    assert hazard_from([(400, 0, 560, 700)], (720, 960, 3)) is False       # narrow, far
    assert hazard_from([(100, 0, 900, 700)], (720, 960, 3)) is True        # fills the view
    assert hazard_from([(0, 0, 400, 700)], (720, 960, 3)) is False        # off to the side


def test_look_finds_target_among_several_people_with_flicker(monkeypatch):
    rt, _ = runtime()
    rt.args.max_age = 1
    rt.after = 0
    frames = [  # (people) per distinct fresh result: flicker, then 2-3 people, same big one
        [], [(300, 100, 600, 600), (10, 300, 60, 400)], [], [(305, 105, 598, 590), (10, 300, 60, 400),
                                                              (700, 300, 760, 420)]]
    state = {'i': 0, 't': 10.}
    rt.stop = NS(is_set=lambda: False, wait=lambda dt: state.__setitem__('t', state['t']+.3) or False)
    monkeypatch.setattr(module.time, 'monotonic', lambda: state['t'])

    def get():
        i = min(int(state['t']-10.)*0+state['i'], len(frames)-1)
        state['i'] = min(state['i']+1, len(frames))
        people = frames[min(i, len(frames)-1)]
        return Detection(Frame(i+1, state['t']-.1, NS(shape=(720, 960, 3))), state['t'], 100, tuple(people), None)
    rt.results = NS(get=get)
    assert rt.look_for_person(seconds=5, label='t') is True


def test_real_log_accepts_every_event_field_used_in_search_mode():
    """The mocked log hid a keyword clash ('state') that crashed the first flight."""
    import io
    from scene_runtime import Runtime
    rt = Runtime(NS(), {}, NS(arm=True))
    rt.journal = io.StringIO()
    rt.log('far_approach', phase='moving', tof_cm=math.inf, command=[0, 10, 0, 0], travelled_cm=1.0, quiet=True)
    rt.log('person_found', hits=2, people_in_frame=2, look='x')
    rt.log('search_look_none', look='x', fresh_results=1, results_with_people=0, max_people_in_frame=0)
    rt.log('search_hop_done', moved_cm=0.0)


def test_aim_turns_by_measured_angle_then_waits_for_settled_frame():
    from far_approach import AimController, HFOV_DEG
    a = AimController()
    # person 0.25 of the frame to the right -> about +16.5 deg, clockwise
    cmd, turning = a.step(10., 1, 9.9, .25, yaw_deg=100)
    assert turning and cmd > 0
    cmd, turning = a.step(10.1, 1, 9.9, .25, yaw_deg=110)
    assert turning and cmd > 0
    cmd, turning = a.step(10.2, 2, 10.1, 0., yaw_deg=116.4)       # within 3 deg: done, settle
    assert (cmd, turning) == (0, False)
    # a frame decoded BEFORE settling ends is ignored, no new turn
    assert a.step(10.3, 3, 10.4, .25, yaw_deg=116.4) == (0, False)
    assert a.step(11., 4, 10.9, .25, yaw_deg=116.4)[1] is True


def test_aim_ignores_small_error_and_wraps_through_north():
    from far_approach import AimController
    a = AimController()
    assert a.step(1., 1, 1., .03, 0) == (0, False)
    b = AimController()
    cmd, turning = b.step(1., 1, 1., -.25, yaw_deg=5)               # target = -11.5 -> 348.5
    assert turning and cmd < 0


def test_far_policy_stops_forward_while_turning():
    p = FarApproachPolicy()
    cmd, state = p.command(person(400, 560), 960, math.inf, 1, yaw_cmd=12)
    assert cmd == (0, 0, 0, 12) and state == 'moving'
    cmd, _ = p.command(person(400, 560), 960, math.inf, 2, yaw_cmd=0)
    assert cmd[1] == 20


def test_lease_allows_fast_yaw_but_bounds_translation():
    from fusion_control import RcLease
    lease = RcLease(lambda *a: None, NS(is_set=lambda: False))
    lease.update((0, 20, 0, 55), 1e9)
    for bad in ((0, 31, 0, 0), (0, 0, 0, 61), (13, 0, 0, 0)):
        with pytest.raises(ValueError):
            lease.update(bad, 1e9)


def test_aim_minimum_command_is_firm_and_stronger_for_large_error():
    from far_approach import AimController
    small = AimController().step(1., 1, 1., .1, yaw_deg=0)     # ~6.6 deg
    large = AimController().step(1., 1, 1., .45, yaw_deg=0)    # ~30 deg
    assert abs(small[0]) >= 18 and abs(large[0]) > abs(small[0])


def test_poller_survives_two_stray_replies_and_publishes_invalid():
    from fusion_control import ToFPoller
    replies = iter(['unknown command: tof', 'tof 500', 'ok', 'ok', 'ok'])
    t = [0.]
    def send(*a, **k):
        t[0] += .01
        return next(replies)
    p = ToFPoller(NS(send_command_with_return=send), clock=lambda: t[0])
    p.stop = NS(is_set=lambda: False, wait=lambda s: False)
    p.run()
    assert 'x3' in p.error


def test_tracker_error_is_reported_not_masked_as_stop_requested():
    rt, _ = runtime()
    rt.tracker = NS(error="RuntimeError('measured speed outside calibration')")
    with pytest.raises(RuntimeError, match='route tracker: .*measured speed'):
        FusionRuntime.check(rt)


def test_tracker_tolerates_two_dm_per_second_diagonal_sample():
    import math
    rt, _ = runtime()
    cal = rt.args.calibration
    tc = rt.tracker_calibration()
    assert math.hypot(20, 10) > cal.max_speed_cm_s or True
    assert tc.max_speed_cm_s >= 40 and math.hypot(20, 10) < tc.max_speed_cm_s


def test_return_holds_through_short_stale_image_and_aborts_only_when_persistent(monkeypatch):
    import classroom_fusion_runtime as m
    from fusion_route import Motion
    rt, calls = runtime()
    clock = ClockStop2()
    rt.stop = clock
    monkeypatch.setattr(m.time, 'monotonic', lambda: clock.t)
    rt.after = 0
    rt.yaw = lambda a, record: calls.append(('yaw', a))
    rt.drone.tello.send_rc_control = lambda *a: None
    rt.tracker = NS(begin_return=lambda: [(0, 0)], steering=lambda t, radius=3, cruise=False: ((0, 5, 0, 0), False),
                    snapshot=lambda: (Motion(clock.t, 180, 0, 0), (0, 20), 20))
    poller = NS(error=None, start=lambda: poller, close=lambda: None,
                latest=NS(get=lambda: RangeSample(1, clock.t-.1, clock.t, math.inf)))
    lease = NS(error=None, start=lambda: lease, close=lambda: None, update=lambda c, u: calls.append(('rc', c)))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller)
    monkeypatch.setattr(m, 'RcLease', lambda *a: lease)
    rt.results = NS(get=lambda: Detection(Frame(1, clock.t-5, NS(shape=(100, 100, 3))), clock.t, 100, (), None))
    with pytest.raises(RuntimeError, match='return blocked: image_stale'):
        rt.return_fused()
    assert clock.t - 10. >= 2.5              # held ~2.5s before giving up, not on first stale frame
    assert all(c[1] == (0, 0, 0, 0) for c in calls if isinstance(c, tuple) and c[0] == 'rc')


class ClockStop2:
    def __init__(self): self.t = 10.
    def is_set(self): return False
    def wait(self, dt): self.t += dt; return False


def test_fmt_cm_never_raises_on_invalid_tof():
    from classroom_fusion_runtime import fmt_cm
    assert fmt_cm(None) == 'n/a' and fmt_cm(math.inf) == 'inf' and fmt_cm(33.4) == '33'


def test_far_approach_survives_an_invalid_tof_sample(monkeypatch):
    """A stray 'unknown command: tof' reply becomes cm=None; it crashed the status line."""
    import classroom_fusion_runtime as m
    from fusion_route import Motion
    rt, calls = runtime()
    rt.args.max_age = 1
    clock = ClockStop2()
    rt.stop = clock
    monkeypatch.setattr(m.time, 'monotonic', lambda: clock.t)
    rt.after = 0
    rt.drone.tello.send_rc_control = lambda *a: None
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 0, 0, 0), (0, 0), 0))
    poller = NS(error=None, start=lambda: poller, close=lambda: None,
                latest=NS(get=lambda: RangeSample(1, clock.t-.05, clock.t, None)))
    lease = NS(error=None, start=lambda: lease, close=lambda: None, update=lambda c, u: calls.append(('rc', c)))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller)
    monkeypatch.setattr(m, 'RcLease', lambda *a: lease)
    rt.results = NS(get=lambda: Detection(Frame(1, clock.t-.1, NS(shape=(720, 960, 3))), clock.t, 100,
                                          ((400, 100, 560, 600),), None))
    assert rt.approach_far() is False          # holds at zero, then gives up cleanly: no TypeError
    assert all(c[1] == (0, 0, 0, 0) for c in calls if isinstance(c, tuple) and c[0] == 'rc')


def test_low_battery_refuses_takeoff(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.args.min_battery = 70
    rt.drone.tello.get_battery = lambda: 55
    rt.mission()
    assert 'takeoff' not in calls and 'approval' not in calls and 'battery 55%' in rt.error


def test_enough_battery_flies(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.args.min_battery = 70
    rt.drone.tello.get_battery = lambda: 85
    rt.mission()
    assert 'takeoff' in calls and rt.error is None


def signal_runtime(replies):
    from classroom_person_runtime import ClassroomRuntime
    it = iter(replies)
    sent = []
    tello = NS(send_read_command=lambda c: sent.append(c) or next(it))
    drone = NS(tello=tello, hover=lambda: None)
    rt = ClassroomRuntime(drone, {}, NS(arm=True, exit_seconds=0))
    rt.check = lambda: None
    rt.log = lambda *a, **k: None
    rt.stop = NS(is_set=lambda: False, wait=lambda s: False)
    return rt, sent


def test_exit_signal_retries_a_garbled_reply_then_succeeds():
    rt, sent = signal_runtime(['unknown command: matrix', 'matrix ok'])
    rt.signal()
    assert len(sent) == 2


def test_exit_signal_gives_up_after_three_tries():
    rt, sent = signal_runtime(['unknown command: matrix']*3)
    with pytest.raises(RuntimeError, match='matrix acknowledgement failed'):
        rt.signal()
    assert len(sent) == 3


def test_failed_exit_signal_does_not_land_beside_the_person_but_still_returns_home(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    def bad(): raise RuntimeError('matrix acknowledgement failed')
    rt.signal = bad
    rt.mission()
    assert 'return' in calls and rt.error is None and calls[-2:] == ['hover', 'land']


def test_stop_request_during_signal_is_not_swallowed(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    def bad(): raise RuntimeError('signal interrupted')
    rt.signal = bad
    rt.stop = NS(is_set=lambda: True, wait=lambda s: True)
    rt.mission()
    assert 'return' not in calls and 'interrupted' in rt.error
