import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import rescue_mission as pm
from corridor_runtime import Runtime
from runtime_core import Detection, Frame

LEFT = (.9, (83, 0, 570, 719), 'open doorway')           # centre 326 of 960: 16% left of centre
CENTERED = (.9, (300, 0, 660, 719), 'open doorway')
SMALL = (.9, (200, 0, 700, 719), 'open doorway')         # centre 450: 3% ... made small below
SMALL_LEFT = (.9, (140, 0, 590, 719), 'open doorway')    # centre 365: 12% left (the small-error band)


def detection(opening):
    frame = Frame(1, time.monotonic(), NS(shape=(720, 960, 3)))
    return Detection(frame, time.monotonic(), 1., (), opening)


def room_runtime(openings, mode='aim'):
    drone = Mock()
    drone.read_tof_cm.return_value = 100
    rt = Runtime(drone, {}, NS(max_age=1., visual_clearance=True, room_entry_cm=200, align_mode=mode))
    rt.check, rt.log = Mock(), Mock()
    rt.stop.wait = Mock(return_value=False)
    rt.reacquire_door = Mock(side_effect=[detection(o) for o in openings])
    rt.yaw, rt.forward = Mock(), Mock()
    rt.advance_into_room = Mock()
    rt.survey_room = Mock(return_value=True)
    return rt


def test_door_left_of_centre_is_aimed_at_with_one_turn_not_a_ninety_degree_shift():
    rt = room_runtime([LEFT, CENTERED])
    assert rt.room(LEFT) is True
    rt.yaw.assert_called_once_with(-11)                  # 16% of 66 degrees, to the left
    rt.forward.assert_not_called()                       # no 20 cm sidestep
    rt.advance_into_room.assert_called_once()


def test_door_right_of_centre_turns_clockwise_and_clipped_boxes_still_give_a_direction():
    rt = room_runtime([(.9, (600, 0, 959, 719), 'open doorway'), CENTERED])
    rt.room(LEFT)
    (turn,), _ = rt.yaw.call_args
    assert turn > 0 and 10 <= turn <= 45
    rt = room_runtime([(.9, (0, 0, 120, 719), 'open doorway'), CENTERED])
    rt.room(LEFT)
    (turn,), _ = rt.yaw.call_args
    assert turn == -29 or -45 <= turn <= -10             # left-clipped: aims left, bounded


def test_a_small_error_is_accepted_in_aim_mode_but_still_aborts_in_shift_mode():
    rt = room_runtime([SMALL_LEFT])
    assert rt.room(SMALL_LEFT) is True
    rt.yaw.assert_not_called()
    legacy = room_runtime([SMALL_LEFT], mode='shift')
    with pytest.raises(RuntimeError, match='alignment uncertain'):
        legacy.room(SMALL_LEFT)


def test_it_gives_up_after_three_aims_that_do_not_centre_the_door():
    rt = room_runtime([LEFT, LEFT, LEFT, LEFT])
    with pytest.raises(RuntimeError, match='alignment failed'):
        rt.room(LEFT)
    assert rt.yaw.call_count == 3 and rt.advance_into_room.call_count == 0


def test_shift_mode_keeps_the_old_sidestep():
    rt = room_runtime([LEFT, CENTERED], mode='shift')
    rt.room(LEFT)
    assert [c.args for c in rt.yaw.call_args_list] == [(-90,), (90,)]
    rt.forward.assert_called_once_with(20, lateral_alignment=True)


def test_reacquire_accepts_a_small_error_only_in_aim_mode():
    def reacquire(mode):
        drone = Mock()
        rt = Runtime(drone, {}, NS(max_age=1., visual_clearance=True, align_mode=mode))
        rt.check, rt.log = Mock(), Mock()
        rt.stop.wait = Mock(return_value=False)
        seq = [0]

        def observe(**kw):
            seq[0] += 1
            frame = Frame(seq[0], time.monotonic(), NS(shape=(720, 960, 3)))
            return [Detection(frame, time.monotonic(), 1., (), SMALL_LEFT)]
        rt.observe = Mock(side_effect=observe)
        return rt.reacquire_door(SMALL_LEFT, timeout=.5, alignment_check=True)

    assert reacquire('aim').opening == SMALL_LEFT
    with pytest.raises(RuntimeError, match='alignment uncertain'):
        reacquire('shift')


def test_premain_defaults_to_strafe_and_accepts_aim_and_shift():
    assert pm.parse_args([]).align_mode == 'strafe'
    assert pm.parse_args(['--align-mode', 'aim']).align_mode == 'aim'
    assert pm.parse_args(['--align-mode', 'shift']).align_mode == 'shift'
    with pytest.raises(SystemExit):
        pm.parse_args(['--align-mode', 'spin'])


# Real log: box centres sat on the 10% line, so the label flipped centered/small_error every frame.
FLIPPING = [(329, 815), (330, 811), (324, 865), (325, 796), (322, 788), (320, 880), (322, 879)]


def reacquire_stream(boxes, mode):
    drone = Mock()
    rt = Runtime(drone, {}, NS(max_age=1., visual_clearance=True, align_mode=mode))
    rt.check, rt.log = Mock(), Mock()
    rt.stop.wait = Mock(return_value=False)
    seq = [0]

    def observe(**kw):
        seq[0] += 1
        box = boxes[(seq[0]-1) % len(boxes)]
        frame = Frame(seq[0], time.monotonic(), NS(shape=(720, 960, 3)))
        return [Detection(frame, time.monotonic(), 1., (), (.5, (box[0], 0, box[1], 720), 'open doorway'))]
    rt.observe = Mock(side_effect=observe)
    return rt.reacquire_door(LEFT, timeout=1., alignment_check=True)


def test_boxes_flipping_across_the_ten_percent_line_still_confirm_alignment_in_aim_mode():
    result = reacquire_stream(FLIPPING, 'aim')
    # decision is taken from the median box of three frames
    assert result.opening[1][0] in (324, 325, 329, 330) and result.opening[1][2] in (796, 811, 815, 865)


def test_the_same_stream_still_fails_in_shift_mode_as_before():
    with pytest.raises(RuntimeError, match='alignment uncertain'):
        reacquire_stream(FLIPPING, 'shift')


def test_a_missing_detection_still_resets_the_three_in_a_row_in_aim_mode():
    seq = [0]
    drone = Mock()
    rt = Runtime(drone, {}, NS(max_age=1., visual_clearance=True, align_mode='aim'))
    rt.check, rt.log = Mock(), Mock()
    rt.stop.wait = Mock(return_value=False)
    pattern = [True, True, False] * 20                          # never three detections in a row

    def observe(**kw):
        seq[0] += 1
        frame = Frame(seq[0], time.monotonic(), NS(shape=(720, 960, 3)))
        opening = (.5, (330, 0, 810, 720), 'open doorway') if pattern[(seq[0]-1) % 3] else None
        return [Detection(frame, time.monotonic(), 1., (), opening)]
    rt.observe = Mock(side_effect=observe)
    with pytest.raises(RuntimeError, match='alignment uncertain'):
        rt.reacquire_door(LEFT, timeout=.5, alignment_check=True)


def test_clipped_boxes_do_not_confirm_in_aim_mode():
    with pytest.raises(RuntimeError, match='alignment uncertain'):
        reacquire_stream([(0, 960)] * 3, 'aim')                 # clipped on both sides


def entry_runtime(**extra):
    drone = Mock()
    drone.tello.set_speed = Mock()
    rt = Runtime(drone, {}, NS(max_age=1., visual_clearance=True, room_entry_cm=200, **extra))
    rt.log = Mock()
    rt.forward = Mock()
    return rt


def test_the_entry_move_alone_uses_the_faster_speed_then_returns_to_cruise():
    rt = entry_runtime(entry_speed_cm_s=30, cruise_speed_cm_s=10)
    seen = []
    rt.forward = Mock(side_effect=lambda *a, **k: seen.append(rt.drone.tello.set_speed.call_args[0][0]))
    rt.advance_into_room(LEFT)
    assert seen == [30]                                      # fast while moving
    assert [c.args[0] for c in rt.drone.tello.set_speed.call_args_list] == [30, 10]


def test_speed_goes_back_to_cruise_even_when_the_entry_fails():
    rt = entry_runtime(entry_speed_cm_s=30, cruise_speed_cm_s=10)
    rt.forward = Mock(side_effect=RuntimeError('not acknowledged'))
    with pytest.raises(RuntimeError):
        rt.advance_into_room(LEFT)
    assert [c.args[0] for c in rt.drone.tello.set_speed.call_args_list] == [30, 10]


def test_no_speed_change_when_unset_or_equal():
    for extra in ({}, dict(entry_speed_cm_s=10, cruise_speed_cm_s=10)):
        rt = entry_runtime(**extra)
        rt.advance_into_room(LEFT)
        rt.drone.tello.set_speed.assert_not_called()
        rt.forward.assert_called_once()


def test_takeoff_sets_the_cruise_speed_and_options_validate():
    assert Runtime(Mock(), {}, NS(cruise_speed_cm_s=15)).cruise_speed() == 15
    assert Runtime(Mock(), {}, NS()).cruise_speed() == 10
    args = pm.parse_args([])
    assert (args.entry_speed_cm_s, args.cruise_speed_cm_s) == (30, 10)
    for bad in (['--entry-speed-cm-s', '5'], ['--cruise-speed-cm-s', '120']):
        with pytest.raises(SystemExit):
            pm.parse_args(bad)


def test_the_sideways_distance_comes_from_how_wide_the_doorway_looks():
    rt = room_runtime([], mode='strafe')
    # centre 326 of 960 is 16% left; the box is 487 px wide = a 90 cm door  ->  about 28 cm to the left
    assert rt.lateral_offset_cm((83, 0, 570, 719), 960) == pytest.approx(.16*960*90/487, rel=.02)
    assert rt.lateral_offset_cm((1, 0, 264, 719), 960) is None            # cut off by the frame: width says nothing
    assert rt.lateral_offset_cm((300, 0, 660, 719), 960) < 10             # centred: almost nothing to move
    assert rt.lateral_offset_cm((0, 0, 959, 719), 960) is None


def test_strafe_mode_moves_the_drone_to_the_door_centre_instead_of_only_turning():
    rt = room_runtime([LEFT, CENTERED], mode='strafe')
    rt.strafe = Mock()
    rt.room(LEFT)
    (sign, cm), _ = rt.strafe.call_args
    assert sign == -1 and 26 <= cm <= 31                      # door on the left -> slide left about 28 cm
    rt.yaw.assert_not_called()                                # no turn needed


def test_strafe_mode_falls_back_to_turning_when_the_distance_cannot_be_measured():
    rt = room_runtime([(.9, (1, 0, 264, 719), 'open doorway'), CENTERED], mode='strafe')
    rt.strafe = Mock()
    rt.room(LEFT)
    rt.strafe.assert_not_called()
    rt.yaw.assert_called_once_with(-24)


def strafe_runtime(approved=True, people=()):
    drone = Mock()
    rt = Runtime(drone, {}, NS(max_age=1., align_mode='strafe'))
    rt.check, rt.log = Mock(), Mock()
    rt.after = 0
    rt.approval = Mock(return_value=approved)
    rt.observe = Mock(return_value=[Detection(Frame(1, time.monotonic(), NS(shape=(720, 960, 3))), 0, 0, people, None)])
    rt.pose = [0., 100., 90.]
    return rt


def test_strafe_slides_without_turning_and_keeps_the_route_replayable():
    rt = strafe_runtime()
    rt.strafe(+1, 28)
    rt.drone.move_right_cm.assert_called_once_with(28)
    rt.drone.rotate_clockwise.assert_not_called()
    assert rt.pose == [pytest.approx(0, abs=1e-9), pytest.approx(72), 90.]   # facing east: right = south
    assert rt.route == [('yaw', 90), ('forward', 28), ('yaw', -90)]
    left = strafe_runtime()
    left.strafe(-1, 40)
    left.drone.move_left_cm.assert_called_once_with(40)
    assert left.pose[1] == pytest.approx(140)


def test_strafe_does_not_move_if_video_recovers_after_the_person_check():
    rt = strafe_runtime()
    rt._video_recovery_generation = 0
    rt.check = lambda: setattr(rt, '_video_recovery_generation', 1)

    with pytest.raises(RuntimeError, match='video recovered after side-path check'):
        rt.strafe(+1, 28)
    rt.drone.move_right_cm.assert_not_called()


def test_strafe_clamps_to_the_sdk_range_and_needs_the_operator_and_a_clear_view():
    rt = strafe_runtime()
    rt.strafe(+1, 5)
    rt.drone.move_right_cm.assert_called_once_with(20)
    big = strafe_runtime()
    big.strafe(+1, 400)
    big.drone.move_right_cm.assert_called_once_with(100)
    declined = strafe_runtime(approved=False)
    with pytest.raises(RuntimeError, match='not approved'):
        declined.strafe(+1, 28)
    declined.drone.move_right_cm.assert_not_called()
    with pytest.raises(RuntimeError, match='person'):
        strafe_runtime(people=((1, 2, 3, 4),)).strafe(+1, 28)


def height_runtime(step):
    drone = Mock()
    drone.tello.get_distance_tof.side_effect = [83, 83, 83, 150, 150, 150]
    args = NS(max_age=1.) if step is None else NS(max_age=1., height_step_cm=step)
    rt = Runtime(drone, {}, args)
    rt.check, rt.log, rt.observe, rt.barrier = Mock(), Mock(), Mock(), Mock()
    rt.stop.wait = Mock(return_value=False)
    return rt


def test_the_takeoff_height_is_reached_in_one_climb_when_the_step_allows_it():
    rt = height_runtime(100)
    rt.set_takeoff_height(150)
    rt.drone.move_up_cm.assert_called_once_with(67)           # 150 - 83 in a single command


def test_the_old_forty_centimetre_steps_remain_the_default_of_the_standalone_runner():
    rt = height_runtime(None)
    rt.drone.tello.get_distance_tof.side_effect = [83, 83, 83, 123, 123, 123, 150, 150, 150]
    rt.set_takeoff_height(150)
    assert [c.args[0] for c in rt.drone.move_up_cm.call_args_list] == [40, 27]


def test_premain_climbs_in_one_step_by_default():
    assert pm.parse_args([]).height_step_cm == 100
    assert pm.parse_args(['--takeoff-step-cm', '40']).height_step_cm == 40
    with pytest.raises(SystemExit):
        pm.parse_args(['--takeoff-step-cm', '10'])
