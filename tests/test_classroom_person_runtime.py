import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import pytest
from classroom_person_runtime import ClassroomRuntime, approach_step
from runtime_core import Frame, Detection


@pytest.mark.parametrize('value',[None,float('nan'),float('inf'),0,-1,121,819.1,49,69])
def test_unknown_and_near_ranges_never_allow_approach(value):
    with pytest.raises(RuntimeError): approach_step(value)


@pytest.mark.parametrize('value,expected',[(70,0),(80,0),(89.9,0),(90,20),(110,20),(120,20)])
def test_50cm_floor_has_extra_braking_margin(value,expected):
    assert approach_step(value)==expected


def runtime():
    calls=[]
    drone=SimpleNamespace(hover=lambda:calls.append('hover'),
        move_forward_cm=lambda cm:calls.append(('forward',cm)),
        read_tof_cm=lambda:110,
        tello=SimpleNamespace(send_read_command=lambda s:calls.append(s) or 'mled ok',
                              get_battery=lambda:80,set_speed=lambda s:None),
        takeoff=lambda:calls.append('takeoff'),land=lambda:calls.append('land'))
    rt=ClassroomRuntime(drone,{},SimpleNamespace(arm=True,signal_only=False,approach_limit_cm=60,
                       extra_up_cm=0,max_age=1))
    rt.check=lambda:None
    rt.barrier=lambda:None
    rt.after=0
    def observation(count=1):
        frame=Frame(1,time.monotonic(),SimpleNamespace(shape=(100,100,3)))
        return [Detection(frame,time.monotonic(),1,((30,10,70,90),),None)]*count
    rt.observe=observation
    # Startup state-machine logic is tested separately with actual result slots.
    rt.wait_for_person=lambda: (observation()[0],(30,10,70,90))
    return rt,calls


def test_approach_repeats_steps_and_records_only_completed_moves():
    rt,calls=runtime()
    ranges=iter([110,90,70])
    rt.ranges=lambda:next(ranges)
    rt.approach()
    assert calls==[('forward',20),('forward',20)]
    assert rt.route==[('forward',20),('forward',20)]


def test_lost_or_multiple_people_do_not_move():
    for people in [(),((1,1,20,80),(30,1,60,80))]:
        rt,calls=runtime()
        rt.observe=lambda:[SimpleNamespace(people=people)]
        with pytest.raises(RuntimeError): rt.approach()
        assert not calls


def test_range_query_expiry_blocks_motion():
    rt,calls=runtime()
    rt.ranges=lambda:110
    rt.fresh=lambda r:(_ for _ in ()).throw(RuntimeError('expired'))
    with pytest.raises(RuntimeError,match='expired'): rt.approach()
    assert not calls


def test_signal_failure_prevents_return_and_lands():
    rt,calls=runtime()
    rt.approval=lambda reason:True
    rt.approach=lambda:None
    rt.drone.tello.send_read_command=lambda command:'error'
    rt.return_to_start=lambda:pytest.fail('must not return')
    rt.mission()
    assert 'acknowledgement' in rt.error and calls[-1]=='land'


def test_return_inverse_commands_close_estimated_route_without_blind_backwards():
    rt,calls=runtime()
    route=[('yaw',10),('forward',20),('forward',20),('yaw',-10),('forward',20)]
    rt.route=list(route)
    commands=[]
    rt.yaw=lambda angle,record=True:commands.append(('yaw',angle))
    rt.advance=lambda cm,record=True:commands.append(('forward',cm))
    rt.ranges=lambda:110
    rt.observe=lambda:[SimpleNamespace(people=(),obstacles=())]
    rt.fresh=lambda r:None
    rt.return_to_start()
    x=y=yaw=0.
    for kind,value in route+commands:
        if kind=='yaw': yaw+=value
        else:
            x+=value*math.sin(math.radians(yaw)); y+=value*math.cos(math.radians(yaw))
    assert abs(x)<1e-8 and abs(y)<1e-8 and yaw%360==0
    assert rt.route==[]


def test_unknown_return_range_does_not_translate():
    rt,calls=runtime()
    rt.route=[('forward',20)]
    rt.yaw=lambda angle,record:None
    rt.observe=lambda:[SimpleNamespace(people=(),obstacles=())]
    rt.drone.read_tof_cm=lambda:None
    with pytest.raises(RuntimeError,match='ToF unavailable'):rt.return_to_start()
    assert not any(isinstance(c,tuple) and c[0]=='forward' for c in calls)
    assert rt.route==[('forward',20)]


def test_grounded_signal_mode_never_takes_off_or_moves():
    rt,calls=runtime()
    rt.args.arm=False
    rt.args.signal_only=True
    rt.approval=lambda reason:True
    rt.signal=lambda:calls.append('signal')
    rt.mission()
    assert calls==['signal']


def test_failed_move_not_recorded_for_return():
    rt,calls=runtime()
    def fail(cm):raise RuntimeError('command acknowledgement lost')
    rt.drone.move_forward_cm=fail
    with pytest.raises(RuntimeError):rt.advance(20)
    assert not rt.route


def test_successful_mission_orders_approach_signal_return_and_land():
    rt,calls=runtime()
    rt.approval=lambda reason:True
    rt.approach=lambda:calls.append('approach')
    rt.signal=lambda:calls.append('signal')
    rt.return_to_start=lambda:calls.append('return')
    rt.mission()
    assert calls==['takeoff','approach','signal','return','hover','land']
    assert rt.drone.tello.retry_count==1


def test_signal_only_plus_arm_rejected_before_connection():
    import classroom_person_runtime
    result=subprocess.run([sys.executable,str(Path(classroom_person_runtime.__file__)),
                           '--signal-only','--arm'],capture_output=True,text=True)
    assert result.returncode==2 and 'cannot be combined' in result.stderr
