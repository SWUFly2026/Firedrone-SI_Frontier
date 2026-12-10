from types import SimpleNamespace as NS
import threading
import pytest
import classroom_fusion_runtime as module
from classroom_fusion_runtime import FusionRuntime
from person_fusion import Calibration
from fusion_route import Motion
from runtime_core import Frame,Detection
from person_fusion import RangeSample,Decision


def cal():
    return Calibration(100,100,(.45,.45,.55,.55),2,5,10,3,.1,10,'synthetic',True)


def runtime():
    calls=[]
    drone=NS(tello=NS(retry_count=3),takeoff=lambda:calls.append('takeoff'),
             hover=lambda:calls.append('hover'),land=lambda:calls.append('land'))
    args=NS(arm=True,calibration=cal(),max_age=1,extra_up_cm=0)
    rt=FusionRuntime(drone,{},args)
    rt.check=lambda:None
    rt.wait_for_person=lambda:calls.append('person')
    rt.approval=lambda reason:calls.append('approval') or True
    rt.barrier=lambda:None
    rt.target=lambda:None
    rt.preflight_fusion=lambda:calls.append('preflight')
    rt.log=lambda *a,**k:None
    return rt,calls


def test_full_mission_order_and_preserved_terminal_approvals(monkeypatch):
    rt,calls=runtime()
    tracker=NS(latest=True,start=lambda:tracker,close=lambda:calls.append('tracker_close'))
    monkeypatch.setattr(module,'RouteTracker',lambda *a:tracker)
    rt.approach_fused=lambda:calls.append('approach')
    rt.verify_signal=lambda:calls.append('recheck')
    rt.signal=lambda:calls.append('EXIT')
    rt.return_fused=lambda:calls.append('return')
    rt.mission()
    assert calls==['person','approval','person','preflight','takeoff','approval','approach','recheck',
                   'EXIT','approval','return','tracker_close','hover','land']
    assert rt.done.is_set() and rt.error is None and rt.drone.tello.retry_count==1


@pytest.mark.parametrize('stage',['approach_fused','verify_signal','signal','return_fused'])
def test_mission_failure_stops_then_lands_without_next_stage(monkeypatch,stage):
    rt,calls=runtime()
    tracker=NS(latest=True,start=lambda:tracker,close=lambda:calls.append('tracker_close'))
    monkeypatch.setattr(module,'RouteTracker',lambda *a:tracker)
    stages=['approach_fused','verify_signal','signal','return_fused']
    for name in stages: setattr(rt,name,lambda name=name:calls.append(name))
    def fail(): raise RuntimeError('injected '+stage)
    setattr(rt,stage,fail)
    rt.mission()
    assert 'injected' in rt.error and calls[-2:]==['hover','land']
    assert all(s not in calls for s in stages[stages.index(stage)+1:])


def test_preview_never_arms_or_sends_exit():
    rt,calls=runtime();rt.args.arm=False
    rt.preview=lambda:calls.append('diagnostic')
    rt.mission()
    assert calls==['diagnostic']


def test_rejected_takeoff_has_no_flight():
    rt,calls=runtime()
    rt.approval=lambda reason:False
    rt.mission()
    assert calls==['person']


def test_bad_live_sensor_preflight_prevents_takeoff():
    rt,calls=runtime()
    def fail(): raise RuntimeError('preflight ToF invalid')
    rt.preflight_fusion=fail
    rt.mission()
    assert 'takeoff' not in calls and 'land' not in calls and 'preflight' in rt.error


def test_expired_signal_evidence_cannot_display_exit():
    rt,_=runtime()
    rt.arrival_evidence=(NS(assess=lambda *a:Decision(False,'stale')),None)
    with pytest.raises(RuntimeError,match='evidence'): rt.verify_signal()


class ClockStop:
    def __init__(self): self.t=10.
    def is_set(self): return False
    def wait(self,dt): self.t+=dt;return False


def configure_loop(monkeypatch,rt,calls,person=False):
    clock=ClockStop();rt.stop=clock
    monkeypatch.setattr(module.time,'monotonic',lambda:clock.t)
    rt.after=0
    rt.yaw=lambda angle,record:calls.append(('yaw',angle))
    rt.drone.tello.send_rc_control=lambda *a:None
    poller=NS(error=None,start=lambda:poller,close=lambda:calls.append('poller_close'),
              latest=NS(get=lambda:RangeSample(1,clock.t-.05,clock.t,110)))
    monkeypatch.setattr(module,'ToFPoller',lambda *a:poller)
    lease=NS(error=None,start=lambda:lease,close=lambda:calls.append('lease_close'),
             update=lambda command,until:calls.append(('rc',command)))
    monkeypatch.setattr(module,'RcLease',lambda *a:lease)
    rt.results=NS(get=lambda:Detection(Frame(1,clock.t-.1,NS(shape=(100,100,3))),clock.t,100,
                                  ((30,10,70,90),) if person else (),None))
    return clock,poller,lease


def test_return_faces_forward_and_finishes_only_after_zero_speed_dwell(monkeypatch):
    rt,calls=runtime()
    clock,_,_=configure_loop(monkeypatch,rt,calls)
    n=[0]
    def steer(target,radius=3,cruise=False):
        n[0]+=1
        return ((0,5,0,0),False) if n[0]==1 else ((0,0,0,0),True)
    rt.tracker=NS(begin_return=lambda:[(0,0)],steering=steer,
                  snapshot=lambda:(Motion(clock.t,180,0,0),(0,0),40))
    rt.return_fused()
    assert calls[:2]==[('yaw',90),('yaw',90)]
    assert calls[-2:]==['lease_close','poller_close']
    assert ('rc',(0,5,0,0)) in calls and clock.t>=10.5


def test_person_in_return_view_alone_does_not_stop_forward(monkeypatch):
    rt,calls=runtime()
    clock,_,_=configure_loop(monkeypatch,rt,calls,person=True)      # ToF reads 110 cm: clear
    n=[0]
    def steer(target,radius=3,cruise=False):
        n[0]+=1
        return ((0,5,0,0),False) if n[0]==1 else ((0,0,0,0),True)
    rt.tracker=NS(begin_return=lambda:[(0,0)],steering=steer,
                  snapshot=lambda:(Motion(clock.t,180,0,0),(0,100),20))
    rt.return_fused()
    assert ('rc',(0,5,0,0)) in calls and calls[-2:]==['lease_close','poller_close']


def test_person_in_view_with_a_close_tof_reading_blocks_forward(monkeypatch):
    rt,calls=runtime()
    clock,poller,_=configure_loop(monkeypatch,rt,calls,person=True)
    poller.latest=NS(get=lambda:RangeSample(1,clock.t-.05,clock.t,45))        # under 60 cm: collision risk
    rt.tracker=NS(begin_return=lambda:[(0,0)],steering=lambda target,radius=3,cruise=False:((0,5,0,0),False),
                  snapshot=lambda:(Motion(clock.t,180,0,0),(0,100),20))
    with pytest.raises(RuntimeError,match='return blocked'): rt.return_fused()
    assert all(item[1]==(0,0,0,0) for item in calls if isinstance(item,tuple) and item[0]=='rc')
    assert calls[-2:]==['lease_close','poller_close']


def test_approach_invalidates_active_motion_before_waiting_for_poller(monkeypatch):
    rt,calls=runtime()
    clock,_,_=configure_loop(monkeypatch,rt,calls)
    rt.tracker=NS(snapshot=lambda:(Motion(clock.t,0,0,0),(0,0),0))
    seq=[0]
    def assess(*a):
        seq[0]+=1
        return (Decision(True,'ok',110,110,0,seq[0],seq[0]) if seq[0]<=3
                else Decision(False,'person_lost'))
    monkeypatch.setattr(module,'PersonFusion',lambda *a:NS(assess=assess))
    with pytest.raises(RuntimeError,match='person_lost'): rt.approach_fused()
    assert ('rc',(0,12,0,0)) in calls
    assert calls[-3:]==[('rc',(0,0,0,0)),'lease_close','poller_close']
