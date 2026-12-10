import time
from types import SimpleNamespace
import pytest
from aperture_guard import Region, Aperture, propose_aperture, assess_entry
from runtime_core import Frame, Detection
from scene_runtime import Runtime, MOTION_MAX_AGE


def region(label,box=(20,10,180,190),polygon=True):
    x1,y1,x2,y2=box
    return Region(label,.9,box,((x1,y1),(x2,y1),(x2,y2),(x1,y2)) if polygon else ())


def detection(regions,age=0):
    frame=Frame(1,time.monotonic()-age,SimpleNamespace(shape=(200,200,3)))
    return Detection(frame,time.monotonic(),100,(),None,(),tuple(regions),
                     propose_aperture(regions,(200,200,3)))


def test_door_leaf_is_not_an_aperture():
    a=propose_aperture([region('door')],(200,200,3))
    assert a.target is None and not a.entry_allowed
    assert a.reason=='door_leaf_not_aperture'


def test_bbox_without_segmentation_does_not_generate_target():
    a=propose_aperture([region('doorway',polygon=False)],(200,200,3))
    assert a.reason=='doorway_mask_missing' and a.target is None


@pytest.mark.parametrize('label',['door','window','mirror','people'])
def test_target_excludes_right_hand_solid_surface(label):
    a=propose_aperture([region('doorway'),region(label,(100,10,180,190))],(200,200,3))
    assert a.target is not None and a.target[0]<100
    assert not a.entry_allowed and a.reason=='metric_clearance_unverified'


def test_fully_occluded_aperture_has_no_target():
    a=propose_aperture([region('doorway'),region('door')],(200,200,3))
    assert a.target is None and not a.entry_allowed


def test_people_boxes_block_candidate():
    a=propose_aperture([region('doorway')],(200,200,3),people=((20,10,180,190),))
    assert a.target is None


def test_clipped_doorway_boundary_rejected():
    a=propose_aperture([region('doorway',(0,0,180,190))],(200,200,3))
    assert a.reason=='doorway_boundary_clipped' and a.target is None


@pytest.mark.parametrize('age,after',[ (.75,0), (0,time.monotonic()+10**6)])
def test_old_and_pre_rotation_results_cannot_supply_target(age,after):
    result=detection([region('doorway')],age)
    a=assess_entry(result,time.monotonic(),after)
    assert a.reason=='stale_or_pre_motion_frame' and a.target is None


def test_mask_cannot_authorize_entry_even_if_caller_sets_flag():
    d=Detection(Frame(1,time.monotonic(),None),time.monotonic(),1,(),None,
                aperture=Aperture('metric_clearance_unverified',(50,50),entry_allowed=True))
    assert not assess_entry(d,time.monotonic(),0).entry_allowed


def test_room_stops_and_reacquires_without_any_translation_or_approval():
    calls=[]
    rt=Runtime(SimpleNamespace(hover=lambda:calls.append('hover')),{},SimpleNamespace(max_age=1))
    def observe(count):
        assert count==3 and calls==['hover']
        d=detection([region('doorway')])
        # Test clock: represent frames received after the settling barrier.
        rt.after=d.frame.decoded_at-.01
        return [d]*3
    rt.observe=observe
    rt.approval=lambda reason:pytest.fail('entry approval must not be requested')
    rt.yaw=lambda *args,**kwargs:pytest.fail('must not steer into bbox')
    rt.forward=lambda *args,**kwargs:pytest.fail('must not enter')
    assert rt.room() is False and calls==['hover'] and rt.route==[]


def test_tof_query_delay_expires_control_frame_before_translation(monkeypatch):
    import scene_runtime as live
    now=[10.]
    monkeypatch.setattr(live.time,'monotonic',lambda:now[0])
    moves=[]
    def tof():
        now[0]+=MOTION_MAX_AGE+.01
        return 120
    drone=SimpleNamespace(read_tof_cm=tof,move_forward_cm=moves.append,
                          tello=SimpleNamespace(get_battery=lambda:80))
    rt=Runtime(drone,{},SimpleNamespace(max_age=1))
    frame=Frame(1,10.,None)
    rt.frames.put(frame)
    rt.after=9.
    rt.results.put(Detection(frame,10.,1,(),None))
    with pytest.raises(RuntimeError,match='expired'):
        rt.forward(20)
    assert moves==[]


def test_door_leaf_stops_cruise_but_has_no_entry_target():
    d=detection([region('door',(100,10,180,190))])
    rt=Runtime(None,{},SimpleNamespace(max_age=1))
    rt.after=d.frame.decoded_at-.01
    rt.results.put(d)
    rt.check=lambda:None
    assert rt.cruise_guard()=='door'
    assert d.aperture.target is None


def test_step_scan_never_requests_enter_to_bypass_aperture_guard():
    calls=[]
    drone=SimpleNamespace(takeoff=lambda:None,move_up_cm=lambda cm:None,
        land=lambda:calls.append('land'),tello=SimpleNamespace(set_speed=lambda s:None))
    rt=Runtime(drone,{},SimpleNamespace(arm=True,steps=1,corridor_mode='step-scan',max_age=1))
    rt.check=lambda:None
    rt.observe=lambda count=1:[SimpleNamespace(people=(),opening=(.9,(10,10,90,90),'doorway'))]*count
    rt.approval=lambda reason:calls.append(('approval',reason)) or True
    rt.yaw=lambda angle:calls.append(('yaw',angle))
    rt.forward=lambda cm:calls.append(('forward',cm))
    rt.room=lambda:calls.append('entry_blocked') or False
    rt.mission()
    assert len([c for c in calls if isinstance(c,tuple) and c[0]=='approval'])==1
    assert calls[-2:]==['entry_blocked','land']
    assert [c for c in calls if isinstance(c,tuple) and c[0]=='forward']==[('forward',40)]
