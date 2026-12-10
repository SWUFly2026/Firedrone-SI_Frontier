"""Exit alignment and crossing checks without a drone or SDK connection."""
import math
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import classroom_fusion_runtime as module
import rescue_mission as pm
from classroom_fusion_runtime import FusionRuntime
from fusion_route import Motion
from corridor_runtime import Runtime
from runtime_core import Detection, Frame
from exit_guidance import ExitDoorSearchUncertain, exit_candidates


def detection(box=(300, 0, 660, 700), sequence=1, people=()):
    now=time.monotonic()
    opening=(.9,box,'doorway')
    return Detection(Frame(sequence,now,NS(shape=(720,960,3))),now,1.,people,opening,
                     openings=(opening,))


def runtime():
    calls=[]
    drone=NS(hover=lambda:calls.append('hover'),tello=NS(),
             move_left_cm=lambda cm:calls.append(('left',cm)),
             move_right_cm=lambda cm:calls.append(('right',cm)))
    rt=FusionRuntime(drone,{},NS(arm=True,max_age=1,align_mode='strafe',door_assist_seconds=20))
    rt.corridor_plan=dict(start=(-200,-40),door_front=(-200,0),entry_heading=90,entry_cm=200)
    rt.tracker=NS(snapshot=lambda:(Motion(time.monotonic(),-90,0,0),(0.,0.),100.),
                  reanchor=Mock())
    rt.check=Mock()
    rt.log=Mock()
    rt.approval=Mock(return_value=True)
    rt.barrier=Mock()
    rt.turn_safe=Mock()
    return rt,calls


def test_existing_entry_alignment_helpers_remain_available():
    assert Runtime.align_door is FusionRuntime.align_door
    assert Runtime.reacquire_door is FusionRuntime.reacquire_door
    assert Runtime.strafe is FusionRuntime.strafe


def test_exit_requires_selection_approval_then_refinement():
    rt,_=runtime()
    rt.scan_exit_door=Mock(return_value=(detection().opening,960))
    rt.refine_exit_door=Mock(side_effect=lambda *a:setattr(rt,'exit_alignment_heading',-90))
    assert rt.align_exit_door() is True
    rt.refine_exit_door.assert_called_once()
    assert rt.approval.call_args[0][0].startswith('EXIT:')
    assert rt.exit_alignment_heading==-90
    assert rt.alignment_state()=='ROOM_EXIT'


def test_rejected_exit_does_not_align_or_cross():
    rt,_=runtime()
    rt.scan_exit_door=Mock(return_value=(detection().opening,960))
    rt.approval.return_value=False
    rt.align_door=Mock()
    with pytest.raises(RuntimeError,match='not approved'):
        rt.align_exit_door()
    rt.align_door.assert_not_called()
    assert rt.exit_alignment_heading is None


def test_missing_exit_never_falls_back_to_estimated_crossing():
    rt,_=runtime()
    rt.scan_exit_door=Mock(return_value=None)
    rt.align_door=Mock()
    with pytest.raises(RuntimeError,match='not found'):
        rt.align_exit_door()
    rt.approval.assert_not_called()
    rt.align_door.assert_not_called()


def test_side_alignment_requires_approval_and_rechecks_people():
    rt,calls=runtime()
    rt.observe=Mock(side_effect=[[detection()], [detection(people=((10,10,20,40),))]])
    with pytest.raises(RuntimeError,match='person'):
        rt.strafe(1,40)
    assert calls==[]
    rt.approval.assert_called_once()


def test_entry_helper_uses_measured_width_to_slide_then_reconfirms_center():
    rt,calls=runtime()
    rt.reacquire_door=Mock(side_effect=[detection((600,0,900,700)),detection()])
    rt.observe=Mock(side_effect=lambda **kw:[detection()])
    result=rt.align_door((.9,(600,0,900,700),'doorway'))
    assert calls==[('right',81)]
    assert result.opening[1]==(300,0,660,700)
    assert rt.reacquire_door.call_count==2


@pytest.mark.parametrize('mode',['strafe','aim'])
def test_entry_helper_turns_toward_clipped_box_then_reconfirms(mode):
    rt,_=runtime()
    rt.args.align_mode=mode
    rt.yaw=Mock()
    rt.reacquire_door=Mock(side_effect=[detection((0,0,290,700)),detection()])
    rt.align_door((.9,(0,0,290,700),'doorway'))
    rt.yaw.assert_called_once_with(-23)


def crossing_runtime():
    rt,_=runtime()
    rt.exit_alignment_required=True
    rt.exit_alignment_heading=-80.
    rt.exit_alignment_target=detection().opening
    rt.tracker.snapshot=lambda:(Motion(time.monotonic(),-80,0,0),(0.,25.),100.)
    rt.reacquire_door=Mock(side_effect=lambda *a,**kw:detection())
    rt._return_loop=Mock()
    rt.refine_exit_door=Mock()
    return rt


def test_crossing_follows_aligned_heading_without_reanchoring_position():
    rt=crossing_runtime()
    rt.return_to_corridor_start(True)
    assert rt._return_loop.call_count==2
    (goal,),=rt._return_loop.call_args_list[0].args[:1]
    assert math.degrees(math.atan2(goal[0],goal[1]-25))==pytest.approx(-80)
    assert rt._return_loop.call_args_list[1].args[0]==[(-200.,-40.)]
    rt.tracker.reanchor.assert_not_called()
    assert rt.crossing_exit is False
    rt.refine_exit_door.assert_called_once()
    assert rt.refine_exit_door.call_args.kwargs=={'allow_corrections':False}


def test_alignment_changed_after_crossing_approval_prevents_motion():
    rt=crossing_runtime()
    rt.refine_exit_door.side_effect=ExitDoorSearchUncertain('exit alignment changed after approval')
    with pytest.raises(RuntimeError,match='changed after approval'):
        rt.return_to_corridor_start(True)
    rt._return_loop.assert_not_called()


def test_crossing_failure_stops_before_corridor_leg_and_does_not_detour():
    rt=crossing_runtime()
    rt._return_loop.side_effect=module.ReturnBlocked('clearance_unknown_or_short')
    rt.avoid_obstacle=Mock()
    with pytest.raises(module.ReturnBlocked):
        rt.return_to_corridor_start(True)
    rt.avoid_obstacle.assert_not_called()
    assert rt._return_loop.call_count==1 and rt.crossing_exit is False


def test_alignment_failure_lands_without_corridor_crossing(monkeypatch):
    rt,_=runtime()
    rt.drone.land=Mock()
    rt.tracker_calibration=Mock()
    rt.args.corridor_return=rt.args.door_return=True
    rt.find_and_approach=Mock(return_value=False)
    rt.return_fused=Mock()
    rt.align_exit_door=Mock(side_effect=RuntimeError('exit doorway not found'))
    rt.return_to_corridor_start=Mock()
    tracker=NS(latest=NS(yaw=90.),start=lambda:tracker,close=Mock())
    monkeypatch.setattr(module,'RouteTracker',lambda *a:tracker)
    rt.mission_from_entry()
    assert 'exit doorway not found' in rt.error
    rt.return_fused.assert_called_once()
    rt.return_to_corridor_start.assert_not_called()
    rt.drone.land.assert_called_once()
    tracker.close.assert_called_once()


def test_combined_mission_cannot_disable_exit_vision_and_still_cross():
    with pytest.raises(SystemExit):
        pm.parse_args(['--no-door-return'])
    args=pm.parse_args(['--no-door-return','--no-corridor-return'])
    assert args.corridor_return is False and args.door_return is False


def refinement_runtime(monkeypatch, boxes=None, *, repeated=False, tof=math.inf, people=()):
    from test_search_mission import ClockStop2
    clock=ClockStop2()
    monkeypatch.setattr(module.time,'monotonic',lambda:clock.t)
    rt,calls=runtime()
    rt.stop=clock
    rt.after=0
    rt.tof_raw=Mock(return_value=tof)
    rt.exit_expected_heading=-90
    sequence=[0]
    stream=iter(boxes or [(300,0,660,700)]*100)
    last=[(300,0,660,700)]
    def result():
        sequence[0]+=1
        last[0]=next(stream,last[0])
        return detection(last[0],sequence=1 if repeated else sequence[0],people=people)
    rt.results.get=result
    return rt,calls,clock


def test_refinement_requires_three_distinct_centered_frames_and_never_translates(monkeypatch):
    rt,calls,clock=refinement_runtime(monkeypatch)
    rt.refine_exit_door(-90,clock.t+1)
    assert rt.exit_alignment_heading==-90 and rt.tof_raw.call_count==3
    assert calls==[] and not rt.turn_safe.called


def test_repeated_frames_cannot_confirm_exit_alignment(monkeypatch):
    rt,_,clock=refinement_runtime(monkeypatch,repeated=True)
    with pytest.raises(ExitDoorSearchUncertain,match='not confirmed'):
        rt.refine_exit_door(-90,clock.t+.2)
    assert not hasattr(rt,'exit_alignment_target')


@pytest.mark.parametrize('tof',[None,math.nan,40])
def test_invalid_or_near_sensor_is_fatal_without_correction(monkeypatch,tof):
    rt,calls,clock=refinement_runtime(monkeypatch,tof=tof)
    with pytest.raises(RuntimeError,match='invalid/near ToF'):
        rt.refine_exit_door(-90,clock.t+1)
    assert calls==[] and not rt.turn_safe.called


def test_person_blocks_exit_refinement(monkeypatch):
    rt,_,clock=refinement_runtime(monkeypatch,people=((10,10,40,80),))
    with pytest.raises(RuntimeError,match='person'):
        rt.refine_exit_door(-90,clock.t+1)


def test_off_center_exit_turns_once_then_requires_new_centered_frames(monkeypatch):
    rt,calls,clock=refinement_runtime(monkeypatch,boxes=[(650,0,900,700)]+[(300,0,660,700)]*3)
    rt.refine_exit_door(-90,clock.t+1)
    rt.turn_safe.assert_called_once_with(20)
    assert rt.tof_raw.call_count==4 and calls==[]


def test_clipped_exit_is_perception_uncertainty_and_does_not_move(monkeypatch):
    rt,calls,clock=refinement_runtime(monkeypatch,boxes=[(0,0,660,700)])
    with pytest.raises(ExitDoorSearchUncertain,match='clipped'):
        rt.refine_exit_door(-90,clock.t+1)
    assert calls==[] and not rt.turn_safe.called


def test_final_approval_recheck_cannot_start_another_alignment_turn(monkeypatch):
    rt,_,clock=refinement_runtime(monkeypatch,boxes=[(650,0,900,700)])
    with pytest.raises(ExitDoorSearchUncertain,match='changed after approval'):
        rt.refine_exit_door(-90,clock.t+1,allow_corrections=False)
    rt.turn_safe.assert_not_called()


def test_closed_door_can_focus_search_but_never_confirm_open_exit(monkeypatch):
    rt,_,clock=refinement_runtime(monkeypatch)
    result=detection()
    closed=NS(label='door',confidence=.9,box=(300,0,660,700))
    from dataclasses import replace
    result=replace(result,opening=None,openings=(),regions=(closed,))
    assert exit_candidates(result)==()
    assert exit_candidates(result,include_closed=True)==((.9,closed.box,'door'),)
    rt.results.get=lambda:replace(result,frame=Frame(int(clock.t*1000),clock.t,result.frame.image))
    with pytest.raises(ExitDoorSearchUncertain,match='not confirmed'):
        rt.refine_exit_door(-90,clock.t+.2)


def test_perception_retry_uses_last_candidate_heading_and_stops_after_five():
    rt,_=runtime()
    rt.scan_exit_door=Mock(return_value=(detection().opening,960))
    rt.refine_exit_door=Mock(side_effect=ExitDoorSearchUncertain('door lost'))
    with pytest.raises(ExitDoorSearchUncertain,match='search limit'):
        rt.align_exit_door()
    assert rt.scan_exit_door.call_count==rt.refine_exit_door.call_count==5
    assert rt.scan_exit_door.call_args_list[0].args[0] is None
    assert all(c.args[0]==-90 for c in rt.scan_exit_door.call_args_list[1:])


def test_sensor_and_command_failures_are_not_retried():
    rt,_=runtime()
    rt.scan_exit_door=Mock(return_value=(detection().opening,960))
    rt.refine_exit_door=Mock(side_effect=RuntimeError('telemetry stale'))
    with pytest.raises(RuntimeError,match='telemetry stale'):
        rt.align_exit_door()
    assert rt.scan_exit_door.call_count==1


def test_full_scan_stops_rotating_as_soon_as_a_candidate_appears(monkeypatch):
    rt,_,clock=refinement_runtime(monkeypatch)
    candidate=(detection().opening,960)
    rt.seek_exit_candidate=Mock(side_effect=[None,None,candidate])
    assert rt.scan_exit_door(None,clock.t+20)==candidate
    assert [c.args[0] for c in rt.turn_safe.call_args_list]==[0,45,45]


def test_local_scan_uses_small_offsets_without_translation(monkeypatch):
    rt,calls,clock=refinement_runtime(monkeypatch)
    rt.seek_exit_candidate=Mock(return_value=None)
    assert rt.scan_exit_door(-90,clock.t+20) is None
    assert [c.args[0] for c in rt.turn_safe.call_args_list]==[0,0,15,-30,45,-60]
    assert calls==[]


def test_latest_flight_27_of_28_waypoints_hands_over_to_exit_without_detour(monkeypatch):
    from test_return_avoid import return_rig
    rt,calls,clock,avoided=return_rig(monkeypatch,at=(26.096,10.172))
    rt.exit_alignment_required=True
    rt.tracker.begin_return=lambda:[(50.,30.)]*26+[(20.,10.),(0.,0.)]
    rt.tracker.steering=lambda *a:((0,12,0,0),False)
    # The intermediate points remaining at failure were all in the final cluster.
    rt._return_loop_original=rt._return_loop
    rt._return_loop=lambda goals,progress,*args:rt._return_loop_original(goals,{'index':26},*args)
    rt.return_fused()
    assert avoided==[] and rt.returning_to_exit is False
    assert clock.t>=10.5
    assert all(c[1]==(0,0,0,0) for c in calls if isinstance(c,tuple) and c[0]=='rc')


def test_near_origin_with_a_remaining_far_waypoint_does_not_skip_the_route(monkeypatch):
    from test_return_avoid import return_rig
    rt,_,_,avoided=return_rig(monkeypatch,at=(26.,10.))
    rt.exit_alignment_required=True
    rt.tracker.begin_return=lambda:[(100.,100.),(0.,0.)]
    rt.return_fused()
    assert avoided==['clearance_unknown_or_short']


def test_stale_tof_cannot_trigger_the_room_side_handoff(monkeypatch):
    from test_return_avoid import return_rig
    from person_fusion import RangeSample
    rt,_,clock,avoided=return_rig(monkeypatch,at=(26.,10.))
    rt.exit_alignment_required=True
    original=module.ToFPoller
    def stale_poller(*args):
        poller=original(*args)
        poller.latest=NS(get=lambda:RangeSample(1,clock.t-3,clock.t-3,43.))
        return poller
    monkeypatch.setattr(module,'ToFPoller',stale_poller)
    rt.log=Mock()
    with pytest.raises(RuntimeError,match='tof_stale'):
        rt.return_fused()
    assert avoided==[]
    assert not any(c.args[0]=='exit_room_side_reached' for c in rt.log.call_args_list)


def test_slow_range_query_invalidates_the_exit_frame(monkeypatch):
    rt,_,clock=refinement_runtime(monkeypatch)
    frame=detection()
    def late():
        clock.t+=.7
        return math.inf
    rt.tof_raw.side_effect=late
    with pytest.raises(RuntimeError,match='reply late'):
        rt.check_exit_observation(frame)
    rt.turn_safe.assert_not_called()


def test_ambiguous_center_candidates_do_not_focus_the_search(monkeypatch):
    from dataclasses import replace
    rt,_,clock=refinement_runtime(monkeypatch)
    def ambiguous():
        r=detection(sequence=int(clock.t*1000))
        return replace(r,openings=(r.opening,(.99,(310,0,650,700),'doorway')))
    rt.results.get=ambiguous
    assert rt.seek_exit_candidate(seconds=.15) is None


def test_closed_door_is_a_search_candidate_but_windows_are_not(monkeypatch):
    from dataclasses import replace
    rt,_,clock=refinement_runtime(monkeypatch)
    r=detection()
    closed=NS(label='closed_door',confidence=.9,box=(300,0,660,700))
    window=NS(label='window',confidence=.99,box=(350,0,610,700))
    rt.results.get=lambda:replace(r,frame=Frame(int(clock.t*1000),clock.t,r.frame.image),
                                 opening=None,openings=(),regions=(closed,window))
    assert rt.seek_exit_candidate(seconds=.15)==((.9,closed.box,'door'),960)


def test_focus_uses_fresh_heading_after_operator_wait():
    rt,_=runtime()
    heading=[-90.]
    rt.tracker.snapshot=lambda:(Motion(time.monotonic(),heading[0],0,0),(0.,0.),100.)
    rt.scan_exit_door=Mock(return_value=(detection().opening,960))
    rt.approval.side_effect=lambda reason:heading.__setitem__(0,-80.) or True
    rt.refine_exit_door=Mock()
    assert rt.align_exit_door() is True
    assert rt.turn_safe.call_args.args==(-10.,)
