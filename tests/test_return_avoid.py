from types import SimpleNamespace as NS
import math
import pytest
import classroom_fusion_runtime as m
from classroom_fusion_runtime import (doorway_boxes, near_obstacle, ReturnBlocked, fmt_cm)
from fusion_route import Motion
from person_fusion import RangeSample
from runtime_core import Frame, Detection
from test_fusion_mission import runtime
from test_search_mission import ClockStop2, search_runtime


def region(label, conf, box):
    return NS(label=label, confidence=conf, box=box, polygon=())


def det(t, regions=(), people=(), obstacles=(), shape=(720, 960, 3), seq=1, age=.1):
    return Detection(Frame(seq, t-age, NS(shape=shape)), t, 100, tuple(people), None,
                     tuple(obstacles), tuple(regions))


def test_helpers():
    r = det(10., regions=[region('doorway', .9, (0, 0, 100, 100)), region('doorway', .4, (0, 0, 500, 500)),
                          region('door', .95, (0, 0, 800, 800)), region('doorway', .8, (0, 0, 300, 300))])
    assert [b for _, b in doorway_boxes(r)] == [(0, 0, 300, 300), (0, 0, 100, 100)]   # opening only, big first
    assert near_obstacle(NS(cm=43.)) and not near_obstacle(NS(cm=math.inf))
    assert not near_obstacle(NS(cm=None)) and not near_obstacle(None) and not near_obstacle(NS(cm=80.))
    assert fmt_cm(None) == 'n/a'


def test_turn_safe_splits_and_skips():
    rt, calls = runtime()
    rt.yaw = lambda a, record=False: calls.append(a)
    rt.turn_safe(5); rt.turn_safe(-7)
    assert calls == []
    rt.turn_safe(95)
    assert calls in ([48, 48], [47, 48])
    calls.clear(); rt.turn_safe(-30)
    assert calls == [-30]


def avoid_runtime(scan, up=None):
    """scan: 7 front-ToF readings at -60,-40,-20,0,20,40,60 deg."""
    rt, calls = runtime()
    rt.stop = NS(wait=lambda s: False, is_set=lambda: False)
    readings = iter(list(scan) + ([up] if up is not None else []))
    rt.tof_raw = lambda: next(readings)
    rt.yaw = lambda a, record=False: calls.append(('yaw', a))
    rt.hop_forward = lambda cm, min_clear=150, speed=10: calls.append(('hop', cm, min_clear, speed)) or cm
    rt.drone.move_up_cm = lambda cm: calls.append(('up', cm))
    return rt, calls


INF = math.inf


def test_sweep_ranges_every_20_degrees_from_minus_to_plus_60():
    rt, calls = avoid_runtime([50, 60, 70, 43, 80, 90, 100])
    out = rt.sweep_ranges()
    assert [a for a, _ in out] == [-60, -40, -20, 0, 20, 40, 60]
    assert [c for c in calls if c[0] == 'yaw'] == [('yaw', -60)] + [('yaw', 20)]*6      # ends facing +60


def test_widest_gap_picks_the_middle_of_the_biggest_free_run():
    rt, _ = avoid_runtime([])
    scan = lambda *v: list(zip([-60, -40, -20, 0, 20, 40, 60], v))
    # free run at -60..-20 (3 wide) beats the run at 40..60 (2 wide)
    assert rt.widest_gap(scan(150, 120, 110, 43, 80, 130, 140)) == -40
    # equal widths: the one nearer straight ahead wins
    assert rt.widest_gap(scan(150, 120, 50, 43, 50, 130, 140)) in (-50, 50)
    assert rt.widest_gap(scan(150, 120, 50, 43, 50, 60, 140)) == -50
    # a single free reading is a slit: ignored unless wide open
    assert rt.widest_gap(scan(50, 120, 50, 43, 50, 60, 50)) is None
    assert rt.widest_gap(scan(50, INF, 50, 43, 50, 60, 50)) == -40
    assert rt.widest_gap(scan(50, 60, 70, 43, 80, 90, 99)) is None
    assert rt.widest_gap(scan(None, None, 70, 43, None, 90, 99)) is None                # invalid != free


def test_avoid_turns_to_the_gap_centre_then_hops():
    rt, calls = avoid_runtime([50, 60, 70, 43, 130, 140, 150])           # free at +20..+60 -> centre +40
    rt.avoid_obstacle()
    yaws = [c[1] for c in calls if c[0] == 'yaw']
    assert sum(yaws) == 40 - 0 or sum(yaws) == 40                            # net heading change = +40
    assert calls[-1] == ('hop', 50, 70, 12)
    rt, calls = avoid_runtime([140, 130, 120, 43, 50, 60, 70])           # free at -60..-20 -> centre -40
    rt.avoid_obstacle()
    assert sum(c[1] for c in calls if c[0] == 'yaw') == -40 and calls[-1] == ('hop', 50, 70, 12)


def test_hop_brief_sensor_delay_after_four_seconds_does_not_abort(monkeypatch):
    rt, calls = runtime()
    clock = ClockStop2()
    rt.stop = clock
    rt.after = 0
    monkeypatch.setattr(m.time, 'monotonic', lambda: clock.t)
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 0, 0, 0), (0, 0),
                                      min(46., (clock.t-10.)*8.)))
    rt.drone.tello.send_rc_control = lambda *a: None
    poller = NS(error=None, start=lambda: poller, close=lambda: None,
                latest=NS(get=lambda: RangeSample(1, clock.t-1. if 14.2<clock.t<14.4
                                                 else clock.t-.05, clock.t, 200.)))
    lease = NS(error=None, start=lambda: lease, close=lambda: None,
               update=lambda command, until: calls.append(('rc', command)))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller)
    monkeypatch.setattr(m, 'RcLease', lambda *a: lease)
    rt.results = NS(get=lambda: det(clock.t))

    assert rt.hop_forward(50, min_clear=70, speed=12) >= 45
    assert ('rc', (0, 0, 0, 0)) in calls
    assert ('rc', (0, 12, 0, 0)) in calls


def test_hop_stops_after_four_seconds_of_continuously_stale_sensors(monkeypatch):
    rt, calls = runtime()
    clock = ClockStop2()
    rt.stop = clock
    rt.after = 0
    monkeypatch.setattr(m.time, 'monotonic', lambda: clock.t)
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 0, 0, 0), (0, 0), 0.))
    rt.drone.tello.send_rc_control = lambda *a: None
    poller = NS(error=None, start=lambda: poller, close=lambda: None,
                latest=NS(get=lambda: RangeSample(1, clock.t-1., clock.t, 200.)))
    lease = NS(error=None, start=lambda: lease, close=lambda: None,
               update=lambda command, until: calls.append(command))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller)
    monkeypatch.setattr(m, 'RcLease', lambda *a: lease)
    rt.results = NS(get=lambda: det(clock.t))

    with pytest.raises(RuntimeError, match='hop sensors stale'):
        rt.hop_forward(50, min_clear=70, speed=12)
    assert calls and all(command == (0, 0, 0, 0) for command in calls)


def test_avoid_climbs_once_when_no_gap_then_gives_up():
    rt, calls = avoid_runtime([50, 60, 70, 43, 80, 90, 99], up=130.)
    rt.avoid_obstacle()
    assert ('up', 30) in calls and not any(c[0] == 'hop' for c in calls)
    assert sum(c[1] for c in calls if c[0] == 'yaw') == 0                    # back facing the original way
    rt2, calls2 = avoid_runtime([50, 60, 70, 43, 80, 90, 99], up=50.)
    with pytest.raises(RuntimeError, match='no clear way'):
        rt2.avoid_obstacle()
    readings = iter([50, 60, 70, 43, 80, 90, 99])
    rt2.tof_raw = lambda: next(readings)
    with pytest.raises(RuntimeError, match='no clear way'):                    # second time: no more climbs
        rt2.avoid_obstacle()
    assert [c for c in calls2 if c == ('up', 30)] == [('up', 30)]


def return_rig(monkeypatch, tof_after_avoid=math.inf, at=(0, 100)):
    rt, calls = runtime()
    rt.args.avoid_obstacles = True
    rt.args.max_age = 1
    clock = ClockStop2()
    rt.stop = clock
    monkeypatch.setattr(m.time, 'monotonic', lambda: clock.t)
    rt.after = 0
    avoided = []
    rt.avoid_obstacle = lambda reason='': avoided.append(reason) or calls.append('avoid')
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 180, 0, 0), at, 20),
                    begin_return=lambda: [(0, 0)],
                    steering=lambda t, radius=3, cruise=False: (((0, 0, 0, 0), True) if avoided else ((0, 12, 0, 0), False)))
    cm = lambda: 43. if not avoided else tof_after_avoid
    poller = NS(error=None, start=lambda: poller, close=lambda: None,
                latest=NS(get=lambda: RangeSample(1, clock.t-.1, clock.t, cm())))
    lease = NS(error=None, start=lambda: lease, close=lambda: None, update=lambda c, u: calls.append(('rc', c)))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller)
    monkeypatch.setattr(m, 'RcLease', lambda *a: lease)
    rt.results = NS(get=lambda: det(clock.t))
    rt.yaw = lambda a, record=False: calls.append(('yaw', a))
    rt.drone.tello.send_rc_control = lambda *a: None
    return rt, calls, clock, avoided


def test_blocked_return_goes_around_then_finishes(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch)
    rt.return_fused()
    assert avoided == ['clearance_unknown_or_short']                  # detoured instead of landing
    assert all(c[1] == (0, 0, 0, 0) for c in calls if isinstance(c, tuple) and c[0] == 'rc')


def test_without_avoid_option_the_return_still_aborts(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch)
    rt.args.avoid_obstacles = False
    with pytest.raises(RuntimeError, match='return blocked: clearance_unknown_or_short'):
        rt.return_fused()
    assert not avoided


def test_detours_are_limited(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch, tof_after_avoid=43.)
    # the obstacle never goes away: avoidance must not loop forever
    count = []
    rt.avoid_obstacle = lambda reason='': count.append(reason)
    rt.tracker.steering = lambda t, radius=3, cruise=False: ((0, 12, 0, 0), False)
    poller_cm = {'v': 43.}
    with pytest.raises(RuntimeError, match='gave up after 3 detours'):
        rt.return_fused()
    assert len(count) == 3


def test_return_progress_log_says_what_was_in_front(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch)
    logs = []
    rt.log = lambda event, **k: logs.append((event, k))
    rt.results = NS(get=lambda: det(clock.t, regions=[region('window', .7, (1, 1, 5, 5))], people=[(1, 1, 2, 2)]))
    rt.return_fused()          # ToF 43cm -> detour -> done
    progress = [k for e, k in logs if e == 'fusion_return_progress']
    assert progress and progress[0]['labels'] == ['window'] and progress[0]['people'] == 1
    assert 'tof_cm' in progress[0]


def test_the_recorded_path_comes_first_and_the_doorway_camera_is_only_an_aid(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.args.door_return = True
    rt.return_fused = lambda initial_turn=True: calls.append(('return', initial_turn))
    rt.door_assist = lambda: calls.append('door') or True
    rt.mission()
    assert ('return', True) in calls and 'door' in calls
    assert calls.index(('return', True)) < calls.index('door')        # path first, with the 180 turn
    rt, calls = search_runtime(monkeypatch)
    rt.args.door_return = False                                        # --no-door-return: no aid at all
    rt.door_assist = lambda: calls.append('door') or True
    rt.mission()
    assert 'door' not in calls and 'return' in calls


def test_a_failing_door_aid_never_ends_the_flight(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    rt.args.door_return = True

    def failing():
        calls.append('door')
        raise RuntimeError('door approach deadline')
    rt.door_assist = failing
    rt.mission()
    assert 'return' in calls and 'door' in calls and rt.error is None and calls[-2:] == ['hover', 'land']


def test_door_assist_aims_at_the_planned_doorway_and_falls_back_to_the_old_bearing(monkeypatch):
    rt, calls = search_runtime(monkeypatch)
    seen = []
    rt.door_return = lambda bearing=None, deadline=None: seen.append(bearing) or True
    rt.tracker = NS(snapshot=lambda: (Motion(1., 0, 0, 0), (0., 0.), 0.))
    rt.corridor_plan = dict(door_front=(-100., 0.), start=(-100., -150.), entry_heading=90, entry_cm=200)
    assert rt.door_assist() is True and seen == [pytest.approx(-90.)]  # the door lies due west of the entry point
    rt.corridor_plan = None
    rt.door_assist()
    assert seen[-1] is None                                            # no plan: the original bearing to the start


def door_rig(monkeypatch, regions_at):
    rt, calls = runtime()
    rt.args.avoid_obstacles = True
    rt.args.max_age = 1
    clock = ClockStop2()
    rt.stop = clock
    monkeypatch.setattr(m.time, 'monotonic', lambda: clock.t)
    rt.after = 0
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 180, 0, 0), (0, 150), 20),
                    add_straight=lambda *a: None)
    poller = NS(error=None, start=lambda: poller, close=lambda: None,
                latest=NS(get=lambda: RangeSample(1, clock.t-.1, clock.t, math.inf)))
    lease = NS(error=None, start=lambda: lease, close=lambda: None, update=lambda c, u: calls.append(('rc', c)))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller)
    monkeypatch.setattr(m, 'RcLease', lambda *a: lease)
    rt.results = NS(get=lambda: det(clock.t, regions=regions_at(clock.t), seq=int(clock.t*10)))
    rt.yaw = lambda a, record=False: calls.append(('yaw', a))
    rt.drone.tello.send_rc_control = lambda *a: None
    return rt, calls, clock


def test_approach_door_drives_forward_then_stops_when_the_doorway_fills_the_view(monkeypatch):
    def regions(t):
        width = 160 + int(max(0, t-10.)*80)                       # doorway grows as we approach
        return [region('doorway', .9, (480-width//2, 50, 480+width//2, 650))]
    rt, calls, clock = door_rig(monkeypatch, regions)
    assert rt.approach_door() is True
    rcs = [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'rc']
    assert any(c[1] > 0 for c in rcs) and rcs[-1] == (0, 0, 0, 0)


def test_approach_door_steers_toward_an_off_center_doorway_before_advancing(monkeypatch):
    rt, calls, clock = door_rig(monkeypatch, lambda t: [region('doorway', .9, (700, 50, 860, 650))])
    with pytest.raises(RuntimeError, match='deadline'):
        rt.approach_door()
    rcs = [c[1] for c in calls if isinstance(c, tuple) and c[0] == 'rc' and c[1] != (0, 0, 0, 0)]
    assert rcs and all(c[1] == 0 and c[3] > 0 for c in rcs)       # only turns right, never forward


def test_approach_door_gives_up_cleanly_when_the_doorway_disappears(monkeypatch):
    rt, calls, clock = door_rig(monkeypatch, lambda t: [])
    assert rt.approach_door() is False


def test_door_return_accepts_a_doorway_in_the_expected_direction_and_rejects_the_opposite(monkeypatch):
    rt, calls, clock = door_rig(monkeypatch, lambda t: [])
    rt.tracker = NS(snapshot=lambda: (Motion(clock.t, 0, 0, 0), (0, -150), 20))     # home is straight behind y
    rt.turn_safe = lambda d: None
    rt.seek_doorway = lambda seconds=3.0: ((400, 50, 560, 650), 960)                 # centred, facing 0 deg
    rt.approach_door = lambda: True
    # home bearing from (0,-150) to (0,0) is 0 deg and we face 0 deg: consistent
    assert rt.door_return() is True
    rt2, calls2, clock2 = door_rig(monkeypatch, lambda t: [])
    rt2.tracker = NS(snapshot=lambda: (Motion(clock2.t, 180, 0, 0), (0, -150), 20))  # facing 180, home is 0
    rt2.turn_safe = lambda d: None                                                    # turning stubbed
    rt2.seek_doorway = lambda seconds=3.0: ((400, 50, 560, 650), 960)
    rt2.approach_door = lambda: True
    assert rt2.door_return() is False                                                 # contradicts the prior


def test_wall_right_behind_the_goal_ends_the_return_instead_of_a_detour(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch, at=(0, 20))        # 20cm from the goal, wall at 43cm
    logs = []
    rt.log = lambda event, **k: logs.append((event, k))
    rt.return_fused()
    assert avoided == []
    done = [k for e, k in logs if e == 'fusion_return_complete']
    assert done and done[0]['wall_ahead_cm'] == 43.


def test_wall_ahead_while_still_far_from_the_goal_still_detours(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch, at=(0, 31))       # just outside the 30cm zone
    rt.return_fused()
    assert avoided == ['clearance_unknown_or_short']


def test_people_and_windows_in_view_alone_do_not_stop_the_return(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch, at=(0, 100))
    rt.avoid_obstacle = lambda reason='': avoided.append(reason)
    rt.tracker.steering = lambda t, radius=3, cruise=False: (((0, 12, 0, 0), False) if clock.t < 12 else ((0, 0, 0, 0), True))
    rt.args.avoid_obstacles = True
    rt.results = NS(get=lambda: det(clock.t, regions=[region('window', .9, (0, 0, 900, 700))], people=[(1, 1, 400, 600)],
                                    obstacles=[(0, 0, 900, 700)]))
    poller_clear = NS(error=None, start=lambda: poller_clear, close=lambda: None,
                      latest=NS(get=lambda: RangeSample(1, clock.t-.1, clock.t, math.inf)))
    monkeypatch.setattr(m, 'ToFPoller', lambda *a: poller_clear)
    rt.return_fused()
    assert avoided == [] and any(c[0] == 'rc' and c[1][1] == 12 for c in calls if isinstance(c, tuple) and c[0] == 'rc')


def test_with_a_known_goal_direction_the_scan_reaches_sideways_and_picks_the_free_run_nearest_the_goal():
    """Real log: facing the corridor wall, +-60 deg saw only 55-84 cm; the way along the corridor was at ~90 deg."""
    rt, calls = avoid_runtime([INF, 200, 80, 60, 55, 55, 58, 62, 70, 150, INF])        # -100 .. +100
    rt.avoid_toward = 90.
    rt.avoid_obstacle()
    yaws = [c[1] for c in calls if c[0] == 'yaw']
    # turn_safe splits -100 into two 50 degree turns; then ten 20 degree steps; then 90 - 100 = -10 to the gap
    assert yaws == [-50, -50] + [20]*10 + [-10]
    assert sum(yaws) == 90                                                               # facing the run beside the goal
    assert calls[-1] == ('hop', 50, 70, 12)
    assert rt.avoid_toward is None                                                       # consumed


def test_widest_gap_prefers_the_run_nearest_the_goal_when_it_is_known():
    rt, _ = avoid_runtime([])
    scan = [(-100, 200.), (-80, 210.), (-60, 60.), (-40, 55.), (-20, 55.), (0, 55.), (20, 60.), (40, 70.),
            (60, 80.), (80, 150.), (100, 160.)]
    assert rt.widest_gap(scan) == -90                       # without a goal: the first of the equally wide runs
    assert rt.widest_gap(scan, toward=90) == 90             # with the goal at +90: the run beside it
    assert rt.widest_gap(scan, toward=-80) == -90


def test_return_blocked_carries_the_goal_direction_and_run_with_avoidance_hands_it_on(monkeypatch):
    rt, calls, clock, avoided = return_rig(monkeypatch, at=(0, 100))
    seen = []
    rt.avoid_obstacle = lambda reason='': seen.append(getattr(rt, 'avoid_toward', None)) or avoided.append(reason)
    rt.return_fused()
    assert avoided and seen and seen[0] is not None          # the goal direction reached the avoidance step
    assert ReturnBlocked('x').toward is None and ReturnBlocked('x', 45.).toward == 45.
