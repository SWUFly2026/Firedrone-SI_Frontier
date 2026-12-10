import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import rescue_mission as pm
from classroom_fusion_runtime import FusionRuntime
from runtime_core import Detection, Frame


def test_defaults_use_the_finetuned_model_and_old_ones_stay_in_backup():
    args = pm.parse_args([])
    assert args.model == 'models/best_scene_door_state.pt'
    assert args.imgsz == 416 and args.search_height_cm == 0 and args.corridor_return is True
    assert args.door_labels == ['open doorway'] and args.diagnostics is False
    assert args.auto_approve is False
    assert pm.parse_args(['--auto-approve']).auto_approve is True
    assert pm.parse_args(['--arm']).calibration is not None  # fusion envelope exists when armed


@pytest.mark.parametrize('bad', [['--ground-first'], ['--room-entry-cm', '205'], ['--search-height-cm', '30'],
                                 ['--takeoff-height-cm', '200'], ['--imgsz', '400']])
def test_bad_arguments_are_rejected(bad):
    with pytest.raises(SystemExit):
        pm.parse_args(bad)


def drone_stub():
    calls = []
    drone = NS(tello=NS(retry_count=3, set_speed=lambda v: None), hover=lambda: calls.append('hover'), land=lambda: calls.append('land'),
               takeoff=lambda: calls.append('takeoff'))
    return drone, calls


class FakeScene:
    names = {0: 'doorway', 1: 'door', 2: 'people'}

    def __init__(self, classes, confidences, states):
        self.args = (classes, confidences, states)

    def __call__(self, image, imgsz=416, **options):
        classes, confs, states = self.args
        boxes = [NS(conf=[c], cls=[k], xyxy=[[100+i, 50, 300+i, 400]]) for i, (k, c) in enumerate(zip(classes, confs))]
        return [NS(boxes=boxes, names=self.names, door_states=states)]


def detect(scene, **extra):
    args = NS(imgsz=416, door_labels=['open doorway'], **extra)
    rt = pm.CorridorRuntime(drone_stub()[0], {'scene': scene}, args)
    rt.log = lambda *a, **k: None
    rt.frames.put(Frame(1, time.monotonic(), NS(shape=(720, 960, 3))))
    worker = threading.Thread(target=rt.inference, daemon=True)
    worker.start()
    deadline = time.monotonic() + 3
    while rt.results.get() is None and time.monotonic() < deadline:
        time.sleep(.01)
    rt.stop.set()
    worker.join(2)
    return rt.results.get()


def test_open_doorway_is_an_entry_candidate():
    result = detect(FakeScene([0], [.8], {0: ('open_doorway', .99)}))
    assert result.opening[2] == 'open doorway' and len(result.openings) == 1 and not result.people


def test_doorway_the_head_calls_closed_is_not_an_opening():
    result = detect(FakeScene([0], [.8], {0: ('closed_door', .95)}))
    assert result.opening is None and result.openings == ()
    assert result.door_diagnostics  # still shown for the operator


def test_head_below_veto_confidence_does_not_block_and_low_detector_confidence_never_qualifies():
    assert detect(FakeScene([0], [.8], {0: ('closed_door', .5)})).opening is not None
    assert detect(FakeScene([0], [.2], {0: ('open_doorway', .99)})).opening is None     # too weak even with the head
    assert detect(FakeScene([0], [.4], {})).opening is None                            # no head: 0.5 rule
    assert detect(FakeScene([0], [.4], {0: ('open_doorway', .99)})).opening is not None  # head sure: 0.25 rule


def test_people_and_closed_doors_are_reported_separately():
    result = detect(FakeScene([2, 1], [.9, .9], {}), person_block_fraction=0)
    assert len(result.people) == 1 and result.opening is None
    assert [label for _, _, label in result.door_diagnostics] == ['closed door']


def corridor_runtime(room):
    drone, calls = drone_stub()
    args = NS(arm=True, takeoff_height_cm=150, steps=1, search_height_cm=100, room_entry_cm=200, max_age=1)
    rt = pm.CorridorRuntime(drone, {}, args)
    rt.observe = Mock(return_value=[Detection(Frame(1, time.monotonic(), None), 0, 0, (), None)])
    rt.approval = Mock(return_value=True)
    for name in ('check', 'barrier', 'set_takeoff_height', 'forward', 'yaw', 'log'):
        setattr(rt, name, Mock())
    rt.inspect_right = Mock(return_value=(.9, (1, 2, 3, 4), 'open doorway'))
    rt.room = room(rt)
    return rt, calls


def test_handoff_keeps_the_drone_airborne_for_stage_two():
    rt, calls = corridor_runtime(lambda rt: lambda door: setattr(rt, 'handoff', True) or True)
    rt.mission()
    assert 'takeoff' in calls and 'land' not in calls and rt.done.is_set() and rt.error is None


def test_failure_before_handoff_still_lands():
    def failing(rt):
        def room(door):
            raise RuntimeError('alignment uncertain')
        return room
    rt, calls = corridor_runtime(failing)
    rt.mission()
    assert 'land' in calls and 'alignment uncertain' in rt.error


def test_survey_room_hands_off_at_the_search_height():
    rt = pm.CorridorRuntime(drone_stub()[0], {}, NS(search_height_cm=100, room_entry_cm=200))
    rt.pose = [200., 40., 90.]
    rt.set_takeoff_height, rt.log = Mock(), Mock()
    assert rt.survey_room(0) is True and rt.handoff is True
    rt.set_takeoff_height.assert_called_once_with(100)
    keep = pm.CorridorRuntime(drone_stub()[0], {}, NS(search_height_cm=0))
    keep.set_takeoff_height, keep.log = Mock(), Mock()
    keep.survey_room(0)
    keep.set_takeoff_height.assert_not_called()


def fusion(search):
    drone, calls = drone_stub()
    rt = FusionRuntime(drone, {}, NS(arm=True))
    rt.search_and_return = search
    rt.log = lambda *a, **k: None
    return rt, calls


def test_stage_two_lands_after_a_normal_finish():
    rt, calls = fusion(lambda: None)
    rt.mission_from_entry()
    assert calls == ['hover', 'land'] and rt.error is None and rt.done.is_set()


def test_stage_two_lands_after_an_abort_and_closes_the_tracker():
    closed = []

    def search():
        rt.tracker = NS(close=lambda: closed.append(1))
        raise RuntimeError('person lost')
    rt, calls = fusion(search)
    rt.mission_from_entry()
    assert closed == [1] and calls[-1] == 'land' and 'person lost' in rt.error


def test_window_keys_drive_each_stages_approval():
    one = NS(stop=threading.Event(), approve=threading.Event(), skip=False)
    pm.answer(one, 1, ord('n'))
    assert one.approve.is_set() and one.skip is True
    one.approve.clear()
    pm.answer(one, 1, 13)
    assert one.approve.is_set() and one.skip is False
    submitted = []
    two = NS(stop=threading.Event(), approvals=NS(current=lambda: 7, submit=lambda t, a: submitted.append((t, a))))
    pm.answer(two, 2, 13)
    pm.answer(two, 2, ord('n'))
    assert submitted == [(7, True), (7, False)]
    pm.answer(two, 2, ord('l'))
    assert two.stop.is_set()


def test_handoff_plan_places_the_door_front_and_the_takeoff_point():
    # Took off at the origin facing the corridor (yaw 0), 40 cm along it, turned right, flew 200 cm in.
    rt = pm.CorridorRuntime(drone_stub()[0], {}, NS(search_height_cm=0, room_entry_cm=200))
    rt.pose = [200., 40., 90.]
    rt.log = Mock()
    rt.survey_room(0)
    assert rt.plan['start'] == pytest.approx((-200, -40))
    assert rt.plan['door_front'] == pytest.approx((-200, 0), abs=1e-6)
    assert rt.plan['entry_heading'] == 90 and rt.plan['entry_cm'] == 200


def corridor_return(position, vision_centered=True, approve=True):
    drone, calls = drone_stub()
    rt = FusionRuntime(drone, {}, NS(arm=True))
    rt.corridor_plan = dict(start=(-200, -40), door_front=(-200, 0), entry_heading=90, entry_cm=200)
    anchored, loops = [], []
    rt.tracker = NS(snapshot=lambda: (None, position, 1500.), reanchor=lambda x, y: anchored.append((x, y)))
    rt.approval = Mock(return_value=approve)
    rt.log = lambda *a, **k: None
    rt._return_loop = lambda goals, progress, began, limit, deadline: loops.append((goals, limit, deadline))
    rt.return_to_corridor_start(vision_centered)
    return rt, anchored, loops


def test_corridor_return_flies_door_front_then_takeoff_point_with_a_sideways_fix():
    rt, anchored, loops = corridor_return((-100., 25.))
    assert anchored == [pytest.approx((-100, 0))]  # snapped onto the entry axis
    (goals, limit, deadline), = loops
    assert goals == [(-200, 0), (-200, -40)]
    assert limit > 1500 and deadline > 40
    assert rt.approval.call_args[0][0].startswith('CORRIDOR RETURN: doorway-centred')


def test_corridor_return_without_a_doorway_fix_keeps_the_estimate_and_says_so():
    rt, anchored, loops = corridor_return((-100., 25.), vision_centered=False)
    assert anchored == [] and len(loops) == 1
    assert 'NO doorway fix' in rt.approval.call_args[0][0]


def test_declined_corridor_return_does_not_fly():
    _, _, loops = corridor_return((-100., 0.), approve=False)
    assert loops == []


def test_implausible_corridor_distance_is_refused():
    with pytest.raises(RuntimeError, match='implausible'):
        corridor_return((900., 0.))


def search_runtime(plan, flag, arrived):
    drone, calls = drone_stub()
    args = NS(arm=True, door_return=True, corridor_return=flag, final_standoff_cm=30, calibration=None)
    rt = FusionRuntime(drone, {}, args)
    rt.corridor_plan = plan
    rt.tracker_calibration = lambda: None
    rt.check = rt.log = lambda *a, **k: None
    rt.approval = Mock(return_value=True)
    rt.find_person = lambda: False
    rt.door_assist = lambda: setattr(rt, 'door_arrival', arrived) or True
    rt.align_exit_door = Mock(return_value=True)
    rt.return_to_corridor_start = Mock()
    rt.return_fused = Mock()
    return rt


PLAN = dict(start=(-200, -40), door_front=(-200, 0), entry_heading=90, entry_cm=200)


@pytest.mark.parametrize('plan,flag,arrived,expect', [
    (PLAN, True, True, [True]), (PLAN, True, False, [True]),
    (None, True, True, None), (PLAN, False, True, None)])
def test_search_flow_only_goes_on_to_the_corridor_when_planned_and_enabled(monkeypatch, plan, flag, arrived, expect):
    import classroom_fusion_runtime as module
    monkeypatch.setattr(module, 'RouteTracker', lambda *a: NS(start=lambda: NS(latest=NS(yaw=90.))))
    rt = search_runtime(dict(plan) if plan else plan, flag, arrived)
    rt.search_and_return()
    if plan:
        assert rt.corridor_plan['yaw_offset'] == 0  # tracker reads 90 = commanded entry heading
    if expect is None:
        rt.return_to_corridor_start.assert_not_called()
    else:
        rt.return_to_corridor_start.assert_called_once_with(expect[0])
        rt.align_exit_door.assert_called_once_with()


def test_tracker_position_can_be_reanchored_without_counting_travel():
    from fusion_route import RouteEstimate
    route = RouteEstimate()
    route.x, route.y, route.distance = 10., 20., 55.
    route.reanchor(-5., 7.)
    assert (route.x, route.y, route.distance) == (-5., 7., 55.)


def test_plan_is_turned_into_telemetry_frame_when_yaw_references_differ():
    # Telemetry reads 90 deg more than the corridor stage's count (offset +90): the entry axis
    # (commanded heading 90) is telemetry heading 180, and the corridor points rotate with it.
    drone, calls = drone_stub()
    rt = FusionRuntime(drone, {}, NS(arm=True))
    rt.corridor_plan = dict(start=(-200, -40), door_front=(-200, 0), entry_heading=90, entry_cm=200,
                            yaw_offset=90)
    goals = []
    rt.tracker = NS(snapshot=lambda: (None, (0., -100.), 1500.), reanchor=lambda x, y: None)
    rt.approval, rt.log = Mock(return_value=True), (lambda *a, **k: None)
    rt._return_loop = lambda g, *a: goals.extend(g)
    rt.return_to_corridor_start(False)
    assert goals[0] == pytest.approx((0, 200), abs=1e-6)     # (-200,0) turned clockwise by 90 deg
    assert goals[1] == pytest.approx((-40, 200), abs=1e-6)   # (-200,-40) -> (-40, 200)


def approving_runtime():
    rt = pm.CorridorRuntime(drone_stub()[0], {}, NS(arm=True, max_age=1))
    rt.check, rt.log = Mock(), Mock()
    return rt


def after(seconds, action):
    threading.Timer(seconds, action).start()


def test_stage_one_approval_prints_a_terminal_prompt_and_takes_terminal_enter(capsys):
    rt = approving_runtime()
    after(.2, lambda: rt.approvals.submit(rt.approvals.current(), True))     # what TerminalControls does
    assert rt.approval('TAKEOFF test') is True
    out = capsys.readouterr().out
    assert '[APPROVAL] TAKEOFF test' in out and 'ENTER' in out


@pytest.mark.parametrize('runtime_type', [pm.CorridorRuntime, FusionRuntime])
def test_auto_approval_advances_both_stages_without_pending_input(runtime_type, capsys):
    drone, calls = drone_stub()
    rt = runtime_type(drone, {}, NS(arm=True, auto_approve=True, max_age=1))
    rt.check, rt.log = Mock(), Mock()

    assert rt.approval('next stage') is True
    assert calls == ['hover']
    rt.check.assert_called_once_with()
    rt.log.assert_called_once_with('approval_automatic', reason='next stage')
    assert rt.approvals.current() is None
    assert '[AUTO APPROVAL] next stage' in capsys.readouterr().out


@pytest.mark.parametrize('runtime_type', [pm.CorridorRuntime, FusionRuntime])
def test_auto_approval_does_not_advance_after_runtime_check_fails(runtime_type):
    rt = runtime_type(drone_stub()[0], {}, NS(arm=True, auto_approve=True, max_age=1))
    rt.check = Mock(side_effect=RuntimeError('stop requested'))
    rt.log = Mock()

    with pytest.raises(RuntimeError, match='stop requested'):
        rt.approval('next stage')
    rt.log.assert_not_called()
    assert rt.approvals.current() is None


def test_stage_one_terminal_skip_and_window_keys_work(capsys):
    rt = approving_runtime()
    after(.2, lambda: rt.approvals.submit(rt.approvals.current(), False))
    assert rt.approval('skip me') is False
    rt = approving_runtime()
    after(.2, lambda: (setattr(rt, 'skip', False), rt.approve.set()))
    assert rt.approval('window enter') is True
    rt = approving_runtime()
    after(.2, lambda: (setattr(rt, 'skip', True), rt.approve.set()))
    assert rt.approval('window n') is False
    assert rt.approvals.current() is None      # nothing left pending afterwards




class Tall(FakeScene):
    """Person boxes are 690 px of a 720 px frame (96%): standing right at the camera."""
    def __call__(self, image, imgsz=416, **options):
        (result,) = super().__call__(image, imgsz, **options)
        for box in result.boxes:
            if box.cls == [2]:
                box.xyxy = [[box.xyxy[0][0], 10, box.xyxy[0][2], 700]]
        return [result]


def test_a_person_with_no_doorway_around_them_is_a_corridor_person():
    result = detect(FakeScene([2], [.9], {}))
    assert len(result.people) == 1                       # triggers the rescue handoff


def test_a_person_seen_through_an_open_doorway_is_not_an_obstacle():
    # FakeScene puts the person box inside the doorway box (the casualty inside the room).
    result = detect(FakeScene([0, 2], [.8, .9], {0: ('open_doorway', .99)}))
    assert result.people == () and result.opening is not None


def test_a_person_filling_the_view_in_the_doorway_still_counts():
    result = detect(Tall([0, 2], [.8, .9], {0: ('open_doorway', .99)}))
    assert len(result.people) == 1
    assert detect(FakeScene([0, 2], [.8, .9], {0: ('open_doorway', .99)}), person_block_fraction=.4).people != ()


def test_inside_box_share():
    assert pm.inside_box((10, 10, 20, 20), (0, 0, 100, 100))
    assert not pm.inside_box((10, 10, 20, 20), (50, 50, 100, 100))
    assert pm.inside_box((0, 0, 20, 20), (10, 0, 100, 100)) is True       # half inside is enough
    assert pm.parse_args(['--person-block-fraction', '0']).person_block_fraction == 0
    with pytest.raises(SystemExit):
        pm.parse_args(['--person-block-fraction', '1.5'])


def person_runtime(confirmed=True):
    drone, calls = drone_stub()
    args = NS(arm=True, takeoff_height_cm=150, steps=1, search_height_cm=100, room_entry_cm=200, max_age=1)
    rt = pm.CorridorRuntime(drone, {}, args)
    seen = Detection(Frame(1, time.monotonic(), None), 0, 0, ((100, 50, 300, 400),), None)
    empty = Detection(Frame(2, time.monotonic(), None), 0, 0, (), None)
    rt.observe = Mock(side_effect=lambda count=1, **k: [seen]*count if confirmed else [empty]*count)
    for name in ('check', 'barrier', 'set_takeoff_height', 'forward', 'yaw', 'log'):
        setattr(rt, name, Mock())
    rt.approval = Mock(return_value=True)
    rt.pose = [0., 80., 0.]
    return rt, calls


def test_a_confirmed_corridor_person_starts_the_rescue_handoff():
    rt, calls = person_runtime()
    rt.mission()
    assert rt.handoff is True and 'land' not in calls and rt.error is None
    assert rt.plan['door_front'] is None and rt.plan['start'] == pytest.approx((0, -80))
    rt.set_takeoff_height.assert_any_call(100)
    rt.forward.assert_not_called()                      # no further patrol once someone was found


def test_an_unconfirmed_sighting_does_not_end_the_patrol():
    rt, calls = person_runtime(confirmed=False)
    first = Detection(Frame(1, time.monotonic(), None), 0, 0, ((100, 50, 300, 400),), None)
    assert rt.guide(first) is False and not getattr(rt, 'handoff', False)


def test_corridor_return_without_a_door_goes_straight_to_the_takeoff_point():
    drone, calls = drone_stub()
    rt = FusionRuntime(drone, {}, NS(arm=True))
    rt.corridor_plan = dict(start=(0, -80), door_front=None, entry_heading=0, entry_cm=0)
    loops, anchored = [], []
    rt.tracker = NS(snapshot=lambda: (None, (0., 0.), 900.), reanchor=lambda x, y: anchored.append((x, y)))
    rt.approval, rt.log = Mock(return_value=True), (lambda *a, **k: None)
    rt._return_loop = lambda goals, *a: loops.append(goals)
    rt.return_to_corridor_start(True)
    assert loops == [[(0, -80)]] and anchored == []
    assert 'along the corridor' in rt.approval.call_args[0][0]


def test_corridor_rescue_skips_the_door_return_and_turns_around_first(monkeypatch):
    import classroom_fusion_runtime as module
    monkeypatch.setattr(module, 'RouteTracker', lambda *a: NS(start=lambda: NS(latest=NS(yaw=0.))))
    plan = dict(start=(0, -80), door_front=None, entry_heading=0, entry_cm=0)
    rt = search_runtime(plan, True, False)
    rt.door_assist = Mock()
    rt.search_and_return()
    rt.door_assist.assert_not_called()
    rt.return_fused.assert_called_once_with()              # default: includes the 180-degree turn
    rt.return_to_corridor_start.assert_called_once_with(False)


def test_the_detector_flipping_between_doorway_and_door_does_not_hide_an_opening_the_head_is_sure_of():
    # Real log: the same box read door 0.42 / doorway 0.26 while the head said open_doorway 1.00.
    class Flip(FakeScene):
        def __call__(self, image, imgsz=416, **options):
            (result,) = super().__call__(image, imgsz, **options)
            for box in result.boxes:
                box.xyxy = [[100, 50, 580, 700]]
            return [result]

    result = detect(Flip([1, 0], [.42, .26], {0: ('open_doorway', 1.), 1: ('open_doorway', 1.)}))
    assert len(result.openings) == 1                      # one merged candidate, not two near-ties
    assert result.opening[0] == .42 and result.opening[2] == 'open doorway'


def test_a_closed_door_the_head_agrees_is_closed_never_becomes_an_opening():
    result = detect(FakeScene([1], [.9], {0: ('closed_door', .99)}))
    assert result.opening is None


def test_candidate_helper_keeps_two_separate_openings_apart():
    from door_state import open_doorway_candidates
    open_ = ('open_doorway', 1.)
    items = [('doorway', .6, (0, 0, 100, 200), open_), ('door', .4, (10, 0, 100, 200), open_),
             ('doorway', .55, (500, 0, 600, 200), open_), ('doorway', .9, (300, 0, 400, 200), ('closed_door', .95)),
             ('door', .8, (700, 0, 800, 200), ('closed_door', .99))]
    found = open_doorway_candidates(items)
    assert [c for c, _ in found] == [.6, .55] and len(found) == 2


def test_stage_two_also_keeps_a_head_confirmed_opening_the_detector_half_believes():
    from single_scene_model import infer_scene
    scene = FakeScene([1, 0], [.42, .26], {0: ('open_doorway', 1.), 1: ('open_doorway', 1.)})
    frame = Frame(1, time.monotonic(), NS(shape=(720, 960, 3)))
    result = infer_scene(scene, frame, 416)
    assert [r.label for r in result.regions].count('doorway') == 1 and result.opening is not None


def tof_runtime(replies):
    drone, calls = drone_stub()
    feed = iter(replies)
    drone.tello.send_read_command = lambda command: next(feed, replies[-1])
    rt = pm.CorridorRuntime(drone, {}, NS(arm=True, max_age=1))
    rt.check, rt.log = Mock(), Mock()
    rt.stop.wait = Mock(return_value=False)
    return rt, calls


def test_a_one_off_short_tof_reading_clears_when_nothing_in_range_again():
    rt, calls = tof_runtime(['tof 292', 'tof 8190', 'tof 8191', 'tof 8190'])
    assert rt.front_cleared(40, seconds=5) == 'limit' and 'hover' in calls


def test_a_person_walking_away_gives_a_real_reading_with_room():
    rt, _ = tof_runtime(['tof 292', 'tof 310', 'tof 1500'])
    assert rt.front_cleared(40, seconds=5) == 'finite'


def test_a_persistent_obstacle_is_still_reported_as_blocked():
    rt, _ = tof_runtime(['tof 292'])
    assert rt.front_cleared(40, seconds=.05) is None
    rt.log.assert_called()
    bad, _ = tof_runtime(['tof bad', 'error'])
    assert bad.front_cleared(40, seconds=.05) is None          # invalid replies never count as clear


def test_tof_change_after_approval_retries_instead_of_landing(monkeypatch):
    rt, _ = tof_runtime(['tof 292', 'tof 8190', 'tof 8190', 'tof 8190'])
    attempts = []

    def base(self, distance, **options):
        attempts.append(distance)
        if len(attempts) == 1:
            raise RuntimeError('ToF changed (292); visual step blocked')
        return 'result'
    monkeypatch.setattr(pm.Runtime, 'visual_clearance', base)
    assert rt.visual_clearance(40) == 'result' and attempts == [40, 40]


def test_tof_change_after_approval_with_room_continues_without_a_new_approval(monkeypatch):
    rt, _ = tof_runtime(['tof 1500'])
    rt.observe = Mock(return_value=['fresh'])
    monkeypatch.setattr(pm.Runtime, 'visual_clearance',
                        lambda self, distance, **o: (_ for _ in ()).throw(RuntimeError('ToF changed (292); visual step blocked')))
    assert rt.visual_clearance(40) == 'fresh'


def test_persistent_obstacle_after_approval_still_stops_the_step(monkeypatch):
    monkeypatch.setattr(pm, 'TOF_RECHECK_SECONDS', .05)
    rt, _ = tof_runtime(['tof 292'])
    monkeypatch.setattr(pm.Runtime, 'visual_clearance',
                        lambda self, distance, **o: (_ for _ in ()).throw(RuntimeError('ToF changed (292); visual step blocked')))
    with pytest.raises(RuntimeError, match='front blocked'):
        rt.visual_clearance(40)


def test_other_clearance_errors_are_not_retried(monkeypatch):
    rt, _ = tof_runtime(['tof 8190'])
    monkeypatch.setattr(pm.Runtime, 'visual_clearance',
                        lambda self, distance, **o: (_ for _ in ()).throw(RuntimeError('visual step blocked: person_detected')))
    with pytest.raises(RuntimeError, match='person_detected'):
        rt.visual_clearance(40)


def altitude_runtime(state, limit=200):
    drone, calls = drone_stub()
    drone.tello.get_current_state = lambda: state
    rt = FusionRuntime(drone, {}, NS(arm=True, max_height_cm=limit))
    logs = []
    rt.log = lambda event, **k: logs.append((event, k))
    return rt, logs


def test_altitude_is_logged_about_once_a_second_with_the_downward_tof():
    rt, logs = altitude_runtime({'h': 110, 'tof': 95, 'baro': 12.3, 'vgz': 0})
    rt.altitude_guard()
    rt.altitude_guard()                       # within the same second: not logged again
    entries = [k for e, k in logs if e == 'altitude']
    assert len(entries) == 1 and entries[0]['height_cm'] == 110 and entries[0]['tof_down_cm'] == 95


def test_a_height_above_the_limit_stops_the_flight():
    rt, _ = altitude_runtime({'h': 201, 'tof': 120})
    with pytest.raises(RuntimeError, match='above the 200cm limit'):
        rt.altitude_guard()
    ok, _ = altitude_runtime({'h': 200, 'tof': 120})
    ok.altitude_guard()                       # the limit itself is still fine
    free, _ = altitude_runtime({'h': 900}, limit=0)
    free.altitude_guard()                     # 0 disables the limit, logging stays on


def test_missing_or_odd_telemetry_never_breaks_the_flight():
    for state in ({}, {'h': None}, {'h': 'x'}, None):
        rt, _ = altitude_runtime(state)
        rt.altitude_guard()
    drone, _ = drone_stub()                   # no get_current_state at all
    FusionRuntime(drone, {}, NS(arm=True, max_height_cm=200)).altitude_guard()


def test_max_height_option_defaults_and_validates():
    assert pm.parse_args([]).max_height_cm == 200
    assert pm.parse_args(['--max-height-cm', '0']).max_height_cm == 0
    for bad in (['--max-height-cm', '50'], ['--max-height-cm', '400']):
        with pytest.raises(SystemExit):
            pm.parse_args(bad)


def approach_runtime(finds, approaches, retries=2):
    drone, calls = drone_stub()
    rt = FusionRuntime(drone, {}, NS(arm=True, person_retries=retries))
    rt.log = Mock()
    find, approach = iter(finds), iter(approaches)
    rt.find_person = Mock(side_effect=lambda: next(find))
    rt.approach_far = Mock(side_effect=lambda: next(approach))
    return rt


def test_losing_the_person_on_the_way_scans_again_instead_of_going_home():
    rt = approach_runtime([True, True], [False, True])
    assert rt.find_and_approach() is True
    assert rt.find_person.call_count == 2 and rt.approach_far.call_count == 2
    rt.log.assert_any_call('person_lost_searching_again', attempt=1)


def test_it_gives_up_only_after_the_allowed_number_of_re_scans():
    rt = approach_runtime([True] * 3, [False] * 3)
    assert rt.find_and_approach() is False
    assert rt.approach_far.call_count == 3                  # first try + 2 re-scans
    assert approach_runtime([True], [False], retries=0).find_and_approach() is False


def test_if_the_re_scan_finds_nobody_it_returns_without_another_approach():
    rt = approach_runtime([True, False], [False])
    assert rt.find_and_approach() is False
    assert rt.approach_far.call_count == 1


def test_nobody_found_at_all_does_not_try_to_approach():
    rt = approach_runtime([False], [])
    assert rt.find_and_approach() is False
    rt.approach_far.assert_not_called()


def test_person_retries_option():
    assert pm.parse_args([]).person_retries == 2
    assert pm.parse_args(['--person-retries', '0']).person_retries == 0
    with pytest.raises(SystemExit):
        pm.parse_args(['--person-retries', '9'])


class FakeCv2:
    def __init__(self):
        self.windows, self.rects, self.texts = [], [], []

    def imshow(self, name, image):
        self.windows.append(name)

    def waitKey(self, ms):
        return -1

    def rectangle(self, *a, **k):
        self.rects.append(a)

    def putText(self, *a, **k):
        self.texts.append(a[1])


def run_stage_once(args_extra, monkeypatch):
    import scene_runtime
    monkeypatch.setattr(scene_runtime, 'ai_result_view', lambda *a: 'ai-image')
    cv2 = FakeCv2()
    frame = Frame(1, time.monotonic(), NS(copy=lambda: NS(shape=(720, 960, 3)), shape=(720, 960, 3)))
    region = NS(label='people', confidence=.9, box=(10, 10, 50, 90))
    result = Detection(frame, time.monotonic(), 5., (), None, regions=(region,))
    rt = NS(done=threading.Event(), stop=threading.Event(), after=0., state='x', threads=[],
            frames=NS(get=lambda: frame), results=NS(get=lambda: result),
            approvals=NS(current=lambda: None, submit=lambda *a: None))
    rt.spawn = lambda target: threading.Timer(.15, rt.done.set).start()
    args = NS(max_age=100., **args_extra)
    pm.run_stage(cv2, rt, 2, None, args, threading.Event(), [])
    return cv2


def test_the_classroom_stage_opens_one_window_by_default(monkeypatch):
    cv2 = run_stage_once({}, monkeypatch)
    assert set(cv2.windows) == {'TT premain - latest decoded video'}
    assert cv2.rects and any('people' in text for text in cv2.texts)       # boxes are drawn on the live video


def test_the_separate_ai_window_is_opt_in(monkeypatch):
    cv2 = run_stage_once({'ai_window': True}, monkeypatch)
    assert set(cv2.windows) == {'TT premain - latest decoded video', 'TT premain - AI source frame (delayed)'}
    assert pm.parse_args([]).ai_window is False and pm.parse_args(['--ai-window']).ai_window is True


def test_the_height_is_kept_by_default_and_lowering_is_still_possible():
    assert pm.parse_args([]).search_height_cm == 0
    assert pm.parse_args(['--search-height-cm', '110']).search_height_cm == 110
    with pytest.raises(SystemExit):
        pm.parse_args(['--search-height-cm', '30'])


def test_an_unconfirmed_corridor_person_leaves_the_state_as_it_was():
    """Real log: guide() left the state at 'PERSON IN CORRIDOR', so the next 40 cm step failed its CORRIDOR
    check ('clearance unavailable/blocked') and the drone landed."""
    rt, _ = person_runtime(confirmed=False)
    rt.state = 'CORRIDOR'
    first = Detection(Frame(1, time.monotonic(), None), 0, 0, ((100, 50, 300, 400),), None)
    assert rt.guide(first) is False
    assert rt.state == 'CORRIDOR'


def test_a_confirmed_corridor_person_still_hands_off():
    rt, _ = person_runtime()
    rt.state = 'CORRIDOR'
    first = Detection(Frame(1, time.monotonic(), None), 0, 0, ((100, 50, 300, 400),), None)
    assert rt.guide(first) is True and rt.handoff is True


def test_a_person_stays_inside_the_room_when_the_doorway_box_flickers_off_for_a_frame():
    """Real log: the same person was 'through the doorway' in one frame and a corridor person in the next."""
    with_door = FakeScene([0, 2], [.8, .9], {0: ('open_doorway', .99)})
    person_only = FakeScene([2], [.9], {})
    scenes = iter([with_door, person_only])
    current = {}

    class Alternating:
        names = FakeScene.names

        def __call__(self, image, imgsz=416, **options):
            return current['scene'](image, imgsz, **options)

    args = NS(imgsz=416, door_labels=['open doorway'], door_conf=.5)
    rt = pm.CorridorRuntime(drone_stub()[0], {'scene': Alternating()}, args)
    rt.log = lambda *a, **k: None
    worker = threading.Thread(target=rt.inference, daemon=True)
    worker.start()
    results = []
    for seq in (1, 2):
        current['scene'] = next(scenes)
        rt.frames.put(Frame(seq, time.monotonic(), NS(shape=(720, 960, 3))))
        deadline = time.monotonic() + 3
        while (rt.results.get() is None or rt.results.get().frame.sequence != seq) and time.monotonic() < deadline:
            time.sleep(.01)
        results.append(rt.results.get())
    rt.stop.set()
    worker.join(2)
    assert results[0].people == () and results[1].people == ()       # the second frame has no doorway box at all


def test_the_door_memory_expires():
    only_person = detect(FakeScene([2], [.9], {}))
    assert len(only_person.people) == 1                                # no doorway was ever seen: a corridor person
    assert pm.DOOR_MEMORY_SECONDS == 2.0


def heading_runtime(state_yaw, yaw0=10., pose_yaw=90.):
    drone, calls = drone_stub()
    drone.tello.get_current_state = lambda: {'yaw': state_yaw}
    drone.tello.rotate_clockwise = lambda d: calls.append(('cw', d))
    drone.tello.rotate_counter_clockwise = lambda d: calls.append(('ccw', d))
    rt = pm.CorridorRuntime(drone, {}, NS(arm=True, max_age=1))
    rt.log, rt.barrier = Mock(), Mock()
    rt.yaw0, rt.pose = yaw0, [0., 0., pose_yaw]
    return rt, calls


def test_the_imu_heading_is_pulled_back_to_the_commanded_one():
    rt, calls = heading_runtime(state_yaw=85)             # should read 10 + 90 = 100: 15 degrees short
    assert rt.heading_fix() == 15 and calls == [('cw', 15)]
    rt, calls = heading_runtime(state_yaw=118)
    rt.heading_fix()
    assert calls == [('ccw', 18)]


def test_healthy_video_never_starts_recovery():
    drone, calls = drone_stub()
    drone.tello.get_battery = lambda: 80
    rt = pm.CorridorRuntime(drone, {}, NS(arm=True, max_age=1))
    rt.log = Mock()
    frame = Frame(1, time.monotonic(), NS(shape=(720, 960, 3)))
    rt.frames.put(frame)
    rt.results.put(Detection(frame, time.monotonic(), 10, (), None))

    rt.check()
    assert calls == [] and rt._video_recovery_attempts == 0
    rt.log.assert_not_called()


def test_video_stall_waits_for_new_video_and_ai_result():
    drone, calls = drone_stub()
    drone.tello.get_battery = lambda: 80
    rt = pm.CorridorRuntime(drone, {}, NS(arm=True, max_age=1))
    rt.log = Mock()
    rt.after = time.monotonic() - .01
    old = Frame(1, rt.after - 2, NS(shape=(720, 960, 3)))
    rt.frames.put(old)
    rt.results.put(Detection(old, old.decoded_at, 10, (), None))

    def recover(_):
        frame = Frame(2, time.monotonic(), NS(shape=(720, 960, 3)))
        rt.frames.put(frame)
        rt.results.put(Detection(frame, time.monotonic(), 10, (), None))
        return False

    rt.stop.wait = recover
    rt.check()
    assert calls == ['hover']
    assert rt._video_recovery_generation == 1
    assert rt.log.call_args_list[0].args == ('video_recovery_started',)
    assert rt.log.call_args_list[-1].args == ('video_recovered',)


def test_video_recovery_timeout_never_accepts_old_ai_with_new_video():
    drone, calls = drone_stub()
    drone.tello.get_battery = lambda: 80
    rt = pm.CorridorRuntime(drone, {}, NS(arm=True, max_age=1))
    rt.log = Mock()
    rt.after = time.monotonic()
    old = Frame(1, rt.after - .01, NS(shape=(720, 960, 3)))
    rt.frames.put(Frame(2, time.monotonic(), NS(shape=(720, 960, 3))))
    rt.results.put(Detection(old, old.decoded_at, 10, (), None))
    rt.stop.wait = Mock(return_value=False)

    with pytest.raises(RuntimeError, match='did not recover'):
        rt.wait_for_video_recovery(timeout=.02)
    assert calls == ['hover']
    assert rt.log.call_args_list[0].args == ('video_recovery_started',)


def test_entry_rechecks_door_after_heading_correction(monkeypatch):
    rt, _ = heading_runtime(state_yaw=100)
    rt.heading_fix = Mock(return_value=-6)
    rt.args.align_mode = 'strafe'
    opening = (.8, (300, 0, 660, 719), 'open doorway')
    frame = Frame(9, time.monotonic(), NS(shape=(720, 960, 3)))
    rt.reacquire_door = Mock(return_value=Detection(frame, time.monotonic(), 10, (), opening))
    forwarded = Mock(return_value='moved')
    monkeypatch.setattr(pm.Runtime, 'forward', forwarded)

    assert rt.forward(200, required_opening=opening, entry_aligned=True) == 'moved'
    rt.reacquire_door.assert_called_once_with(opening, alignment_check=True)
    assert forwarded.call_args.kwargs['required_opening'] == opening
    rt.log.assert_any_call('entry_heading_reconfirmed', decision='centered', frame_sequence=9)


def test_forward_rechecks_sensors_after_video_recovery():
    drone, _ = drone_stub()
    drone.read_tof_cm = Mock(return_value=200)
    drone.move_forward_cm = Mock()
    rt = pm.CorridorRuntime(drone, {}, NS(arm=True, max_age=1))
    rt.state = 'CORRIDOR'
    rt.heading_fix = Mock(return_value=0)
    rt.log, rt.barrier = Mock(), Mock()
    frame = Frame(1, time.monotonic(), NS(shape=(720, 960, 3)))
    result = Detection(frame, time.monotonic(), 10, (), None)
    rt.observe = Mock(return_value=[result])
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 2:  # The final guard recovers video before the move command.
            rt._video_recovery_generation += 1

    rt.check = check
    assert rt.forward(40) == result
    assert rt.observe.call_count == 2
    assert drone.read_tof_cm.call_count == 2
    drone.move_forward_cm.assert_called_once_with(40)


def test_small_heading_errors_are_left_alone_and_the_wrap_around_is_handled():
    rt, calls = heading_runtime(state_yaw=98)
    assert rt.heading_fix() == 0 and calls == []
    rt, calls = heading_runtime(state_yaw=175, yaw0=170., pose_yaw=20.)    # wanted 190 = -170: 15 clockwise
    rt.heading_fix()
    assert calls == [('cw', 15)]


def test_no_imu_reading_or_no_takeoff_reference_means_no_correction():
    rt, calls = heading_runtime(state_yaw=None)
    assert rt.heading_fix() == 0 and calls == []
    rt, calls = heading_runtime(state_yaw=50)
    rt.yaw0 = None
    assert rt.heading_fix() == 0 and calls == []
    plain = pm.CorridorRuntime(drone_stub()[0], {}, NS(arm=True, max_age=1))
    assert plain.heading_fix() == 0                       # the stub has no get_current_state at all


def test_the_takeoff_heading_is_recorded_once_and_a_turn_is_followed_by_a_check(monkeypatch):
    rt, calls = heading_runtime(state_yaw=40)
    rt.yaw0 = None
    monkeypatch.setattr(pm.Runtime, 'set_takeoff_height', lambda self, target: 'done')
    assert rt.set_takeoff_height(150) == 'done' and rt.yaw0 == 40.
    rt.drone.tello.get_current_state = lambda: {'yaw': 99}
    rt.set_takeoff_height(150)
    assert rt.yaw0 == 40.                                  # not overwritten
    fixes = []
    rt.heading_fix = lambda *a: fixes.append(1)
    monkeypatch.setattr(pm.Runtime, 'yaw', lambda self, degrees, record=True: None)
    rt.yaw(90)
    assert fixes == [1]


def forward_runtime(monkeypatch, errors, state='CORRIDOR', cleared='limit'):
    rt, _ = heading_runtime(state_yaw=100)
    rt.state = state
    rt.heading_fix = Mock()
    rt.front_cleared = Mock(return_value=cleared)
    outcomes = iter(errors)

    def base(self, distance, *a, **k):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(pm.Runtime, 'forward', base)
    return rt


def test_a_short_corridor_reading_is_looked_at_again_before_giving_up(monkeypatch):
    """Real log: tof 292 at the same spot twice; the drone had turned toward the wall."""
    blocked = RuntimeError('clearance unavailable/blocked: tof=29.2, step=40')
    rt = forward_runtime(monkeypatch, [blocked, 'moved'])
    assert rt.forward(40) == 'moved'
    rt.front_cleared.assert_called_once_with(40)
    assert rt.heading_fix.call_count == 2                  # before the first try and again before the second


def test_it_still_stops_when_the_front_stays_blocked_or_the_error_is_something_else(monkeypatch):
    blocked = RuntimeError('clearance unavailable/blocked: tof=29.2, step=40')
    with pytest.raises(RuntimeError, match='clearance'):
        forward_runtime(monkeypatch, [blocked], cleared=None).forward(40)
    with pytest.raises(RuntimeError, match='tof=None'):
        forward_runtime(monkeypatch, [RuntimeError('clearance unavailable/blocked: tof=None, step=40')]).forward(40)
    with pytest.raises(RuntimeError, match='clearance'):
        forward_runtime(monkeypatch, [blocked], state='ROOM_ENTRY').forward(40)
    with pytest.raises(RuntimeError, match='person'):
        forward_runtime(monkeypatch, [RuntimeError('person in movement view; hold and land')]).forward(40)


def test_a_low_battery_refuses_takeoff_but_not_a_preview():
    p = pm.build_parser()
    args = pm.parse_args(['--arm'])
    with pytest.raises(SystemExit):
        pm.check_battery(p, args, 55)
    pm.check_battery(p, args, 80)                              # enough
    pm.check_battery(p, args, None)                            # unreadable: the flight's own 30% abort remains
    pm.check_battery(p, pm.parse_args([]), 10)                 # no --arm: nothing takes off


def test_the_door_aid_is_skipped_on_a_low_battery_and_otherwise_gets_a_time_limit():
    drone, calls = drone_stub()
    drone.tello.get_battery = lambda: 35
    rt = FusionRuntime(drone, {}, NS(arm=True, door_assist_seconds=20))
    rt.log = Mock()
    rt.door_return = Mock(return_value=True)
    rt.corridor_plan = None
    assert rt.door_assist() is False
    rt.door_return.assert_not_called()
    drone.tello.get_battery = lambda: 80
    assert rt.door_assist() is True
    (_, kwargs) = rt.door_return.call_args
    assert time.monotonic() < kwargs['deadline'] <= time.monotonic() + 20.5


def test_door_assist_seconds_option():
    assert pm.parse_args([]).door_assist_seconds == 20
    assert pm.parse_args(['--door-assist-seconds', '8']).door_assist_seconds == 8
    with pytest.raises(SystemExit):
        pm.parse_args(['--door-assist-seconds', '2'])


def video_runtime(age, battery=80):
    drone, calls = drone_stub()
    drone.tello.get_battery = lambda: battery
    rt = FusionRuntime(drone, {}, NS(arm=True, max_age=1.))
    rt.log = Mock()
    if age is not None:
        rt.frames.put(Frame(1, time.monotonic() - age, None))
    return rt


def test_a_short_video_stall_does_not_land_the_return_but_a_long_one_does():
    """Real log: 'video missing or stale' ended a return that was following its path correctly."""
    video_runtime(.2).check()                                  # fresh
    rt = video_runtime(2.5)
    rt.check()                                                 # stalled past --max-age, still within the limit
    rt.log.assert_any_call('video_stall', quiet=True, age_s=pytest.approx(2.5, abs=.3))
    with pytest.raises(RuntimeError, match='video missing or stale'):
        video_runtime(5.).check()
    with pytest.raises(RuntimeError, match='video missing or stale'):
        video_runtime(None).check()                            # no frame at all


def test_the_relaxed_video_check_keeps_the_stop_and_battery_rules():
    rt = video_runtime(.1)
    rt.stop.set()
    with pytest.raises(RuntimeError, match='stop requested'):
        rt.check()
    with pytest.raises(RuntimeError, match='low battery'):
        video_runtime(.1, battery=25).check()


def test_exit_is_shown_from_the_last_good_range_when_the_beam_lost_the_person():
    """Real log: ToF 64 -> 42 cm, centred, then 8191 for 1.5 s; the old code landed without showing EXIT."""
    drone, calls = drone_stub()
    reads = []
    drone.read_tof_cm = lambda: reads.append('read') or None          # a fresh read would fail the same way
    rt = FusionRuntime(drone, {}, NS(arm=True, final_standoff_cm=30))
    rt.log = Mock()
    rt.final_fallback_range = 44.
    rt.verify_signal()                                              # does not raise ...
    assert reads == [] and 'hover' in calls                         # ... and does not ask the ToF again
    assert rt.final_fallback_range is None                          # used once
    with pytest.raises(RuntimeError, match='signal evidence expired'):
        rt.verify_signal()                                          # the normal check is back (tof=None)
