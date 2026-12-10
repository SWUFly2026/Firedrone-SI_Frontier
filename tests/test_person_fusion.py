from dataclasses import replace
from types import SimpleNamespace as NS
from pathlib import Path
import argparse
import math
import threading
import pytest
from runtime_core import Frame,Detection
from aperture_guard import Region
from person_fusion import Calibration,PersonFusion,RangeSample,Decision,ApproachPolicy,load_calibration
from fusion_control import RcLease,ToFPoller
from fusion_route import RouteEstimate,Motion,MotionMeter
from classroom_fusion_runtime import FusionRuntime,return_block_reason


def calibration():
    # SYNTHETIC TEST DATA, never copy into real calibration.
    return Calibration(100,100,(.45,.45,.55,.55),2,5,10,3,.1,10,'synthetic tests',True)


def scene(seq=1,stamp=10,box=(30,10,70,90),people=None,obstacles=(),mask=None):
    polygon=mask if mask is not None else ((30,10),(70,10),(70,90),(30,90))
    region=Region('people',.9,box,polygon)
    return Detection(Frame(seq,stamp,NS(shape=(100,100,3))),stamp+.1,100,
                     (box,) if people is None else people,None,obstacles,(region,))


def sample(seq=1,stamp=10.1,cm=100):
    return RangeSample(seq,stamp,stamp+.05,cm)


def test_valid_mask_range_association_and_tof_seeded_visual_scale():
    f=PersonFusion(calibration())
    d=f.assess(scene(),sample(),10.2)
    assert d.valid and d.range_cm==d.visual_range_cm==100


@pytest.mark.parametrize('cm',[None,0,-1,float('nan'),float('inf'),121,819.1,50,69.9])
def test_invalid_or_too_near_tof_never_moves(cm):
    d=PersonFusion(calibration()).assess(scene(),sample(cm=cm),10.2)
    assert not d.valid
    assert ApproachPolicy(calibration()).command(d)==((0,0,0,0),False)


@pytest.mark.parametrize('result,reading,now,reason',[
    (None,sample(),10.2,'image'),
    (scene(stamp=9),sample(),10.2,'image'),
    (scene(),None,10.2,'tof'),
    (scene(),sample(stamp=9.5),10.2,'tof'),
    (scene(),sample(stamp=10.3),10.2,'tof'),
    (scene(people=()),sample(),10.2,'one_person'),
    (scene(people=((1,1,10,10),(20,20,30,30))),sample(),10.2,'one_person'),
    (scene(obstacles=((1,1,10,10),)),sample(),10.2,'surface'),
    (scene(mask=()),sample(),10.2,'mask'),
    (scene(box=(0,0,70,90)),sample(),10.2,'clipped'),
    (scene(mask=((1,1),(20,1),(20,90),(1,90))),sample(),10.2,'footprint'),
])
def test_invalid_camera_or_tof_blocks(result,reading,now,reason):
    d=PersonFusion(calibration()).assess(result,reading,now)
    assert not d.valid and reason in d.reason


def test_resolution_mismatch_no_calibration_and_late_reply():
    assert PersonFusion().assess(scene(),sample(),10.2).reason=='calibration_required'
    f=PersonFusion(replace(calibration(),width=200))
    assert 'resolution' in f.assess(scene(),sample(),10.2).reason
    f=PersonFusion(calibration())
    assert 'late' in f.assess(scene(),RangeSample(1,10,10.26,100),10.27).reason


def test_visual_range_disagreement_is_not_averaged_away():
    f=PersonFusion(calibration())
    assert f.assess(scene(),sample(),10.2).valid
    assert f.assess(scene(2,10.2),sample(2,10.3,70),10.4).reason=='visual_tof_disagree'


def test_repeated_frames_cannot_confirm_motion_or_arrival():
    p=ApproachPolicy(calibration())
    d=Decision(True,'ok',100,100,0,1,1)
    for _ in range(10): assert p.command(d)==((0,0,0,0),False)
    p.command(replace(d,frame_sequence=2,range_sequence=2))
    assert p.command(replace(d,frame_sequence=3,range_sequence=3))[0][1]>0
    assert p.command(Decision(False,'lost'))==((0,0,0,0),False)
    d=replace(d,range_cm=80)
    for _ in range(10): assert not p.command(d)[1]


def test_rc_decelerates_and_stops_before_signal():
    p=ApproachPolicy(calibration())
    commands=[]
    for i,cm in enumerate([110,110,110,90,80,80,80],1):
        command,arrived=p.command(Decision(True,'ok',cm,cm,0,i,i))
        commands.append(command[1])
    assert commands[2]>commands[3]>commands[4]==0 and arrived


def test_yaw_alignment_precedes_forward_when_off_center():
    p=ApproachPolicy(calibration())
    for i in range(3):
        command,_=p.command(Decision(True,'ok',110,110,.1,i,i))
    assert command==(0,0,0,6)


def test_lease_expires_independently_of_ai_loop_and_operator_stop():
    now=[10.]
    stop=threading.Event()
    lease=RcLease(lambda *a:None,stop,clock=lambda:now[0])
    lease.update((0,10,0,2),10.3)
    assert lease.current()==(0,10,0,2)
    now[0]=10.13
    assert lease.current()==(0,0,0,0)
    lease.update((0,10,0,0),10.14)
    now[0]=10.15
    assert lease.current()==(0,0,0,0)
    lease.update((0,10,0,0),11)
    stop.set()
    assert lease.current()==(0,0,0,0)


def test_poller_rejects_wrong_reply_without_retry():
    calls=[]
    tello=NS(send_command_with_return=lambda *a,**k:calls.append(a) or 'ok')
    p=ToFPoller(tello)
    p.run()
    assert p.error and len(calls)==3                 # tolerates two stray replies, not three
    assert p.latest.get().cm is None                  # and publishes them as INVALID, never as a range


def test_template_invalid_but_arm_falls_back_to_unmeasured_default():
    path=Path(__file__).resolve().parent/'fusion_calibration.template.json'
    if not path.exists(): path=path.parent.parent/path.name
    with pytest.raises(ValueError,match='calibration'): load_calibration(path)
    p=argparse.ArgumentParser()
    args=NS(diagnostics=False,extra_up_cm=0,person_wait_seconds=30,
            fusion_calibration=None,arm=True)
    FusionRuntime.validate_args(p,args)
    assert args.calibration.evidence.startswith('UNMEASURED')


@pytest.mark.parametrize('field,value',[
    ('max_speed_cm_s',0),('telemetry_scale_cm_s',float('nan')),
    ('stopping_distance_cm',None),('verified',False),('evidence',''),
    ('beam_rect',(.5,.5,.5,.5)),('range_error_cm',100)
])
def test_fake_or_incomplete_calibration_rejected(field,value):
    with pytest.raises(ValueError): replace(calibration(),**{field:value}).validate()


def test_route_integrates_signed_velocity_not_rc_duration_and_retraces():
    route=RouteEstimate()
    t=0.
    for _ in range(11):
        route.update(Motion(t,0,10,0));t+=.1
    assert route.y==pytest.approx(10) and route.x==0
    goals=route.reverse_waypoints()
    assert goals[-1]==(0.,0.)
    # Reset to stopped sample at same heading, then physical rotation at rest.
    route.update(Motion(t,0,0,0),False);t+=.1
    route.update(Motion(t,180,0,0),False);t+=.1
    for _ in range(11):
        route.update(Motion(t,180,10,0),False);t+=.1
    assert abs(route.y)<.01 and abs(route.x)<.01


def test_route_gap_and_stale_telemetry_abort():
    route=RouteEstimate()
    route.update(Motion(1,0,10,0))
    with pytest.raises(RuntimeError,match='gap'): route.update(Motion(2,0,10,0))
    state=[{}]; now=[10.]
    meter=MotionMeter(NS(get_current_state=lambda:state[0]),10,20,lambda:now[0])
    assert meter.sample() is None
    state[0]={'yaw':0,'vgx':-1,'vgy':0}      # measured: forward motion reads as NEGATIVE vgx
    assert meter.sample().forward_cm_s==10
    now[0]=10.3
    with pytest.raises(RuntimeError,match='stale'): meter.sample()


@pytest.mark.parametrize('reading,result',[
    (sample(cm=None),scene(people=())),(sample(cm=50),scene(people=())),
    (sample(cm=50),scene(people=((1,1,2,2),))),
    (sample(),scene(stamp=9,people=()))
])
def test_return_never_uses_blind_backwards_or_bad_clearance(reading,result):
    assert return_block_reason(result,reading,10.2,0,calibration())


def test_clear_fresh_return_and_forward_only_steering():
    assert return_block_reason(scene(people=()),sample(),10.2,0,calibration()) is None
    r=RouteEstimate();r.y=20
    cmd,done=r.steering((0,0),Motion(1,0,0,0))
    assert cmd[1]==0 and not done
    cmd,done=r.steering((0,0),Motion(1,180,0,0))
    assert cmd[1]>0 and not done


def test_telemetry_is_takeoff_frame_with_reversed_sign_measured_on_flight_logs():
    """Flight logs: facing yaw 94 and flying forward gave vgx~0, vgy=-2 (never body-frame)."""
    import math
    from fusion_route import RouteEstimate
    state=[{}]; now=[10.]
    meter=MotionMeter(NS(get_current_state=lambda:state[0]),10,40,lambda:now[0])
    meter.sample()
    route=RouteEstimate()
    for i in range(10):
        state[0]={'yaw':94,'vgx':0,'vgy':-2}
        now[0]+=.1
        route.update(meter.sample())
    # 10 samples * 0.1s * 20cm/s ~ 18cm to the RIGHT of the takeoff heading (+x), not +y
    assert route.x>15 and abs(route.y)<3
    # facing yaw 0 flying forward: vgx negative -> +y
    state[0]={'yaw':0,'vgx':-2,'vgy':0}; now[0]+=.1
    m=meter.sample()
    assert m.forward_cm_s==pytest.approx(20) and abs(m.lateral_cm_s)<1e-6


def test_add_straight_extends_route_for_untracked_slow_creep():
    from fusion_route import RouteEstimate
    r=RouteEstimate()
    r.add_straight(64,90)               # 64cm toward +x
    assert r.x==pytest.approx(64) and abs(r.y)<1e-6 and r.points[-1]==pytest.approx((64,0),abs=1e-6)
    assert r.distance==64


def test_return_steering_uses_commands_that_actually_move_this_drone():
    r=RouteEstimate(); r.x=0; r.y=100
    cmd,done=r.steering((0,0),Motion(1,180,0,0))         # facing the target, 100cm away
    assert not done and cmd[1]==20 and cmd[3]==0
    r.y=30
    assert r.steering((0,0),Motion(1,180,0,0))[0][1]==12   # close in: still above the 5-unit deadband
    cmd,_=r.steering((0,0),Motion(1,150,0,0))               # 30 deg off: turn first, firmly
    assert cmd[1]==0 and abs(cmd[3])>=15
    cmd,_=r.steering((0,0),Motion(1,170,0,0))               # 10 deg off: creep forward while turning
    assert cmd[1]>0 and cmd[3]!=0


def test_waypoint_radius_lets_the_trail_be_passed_without_stopping():
    r=RouteEstimate(); r.x=0; r.y=10
    assert r.steering((0,0),Motion(1,180,0,0),radius=3)[1] is False
    assert r.steering((0,0),Motion(1,180,0,0),radius=15)[1] is True


def test_return_cruises_while_home_is_far_even_if_next_waypoint_is_close():
    r=RouteEstimate(); r.x=0; r.y=10                          # next breadcrumb only 10cm away
    assert r.steering((0,0),Motion(1,180,0,0))[0][1]==12      # alone it would creep
    assert r.steering((0,0),Motion(1,180,0,0),cruise=True)[0][1]==20
