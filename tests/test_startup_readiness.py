import io
import json
import threading
import sys
from types import SimpleNamespace
import pytest
from runtime_core import Frame, Detection
from scene_runtime import Runtime
from classroom_person_runtime import ClassroomRuntime
from person_readiness import PersonReadiness


BOX=(30,10,70,90)


def detection(seq=1,stamp=1.,people=(BOX,)):
    return Detection(Frame(seq,stamp,None),stamp+.01,10,people,None)


def test_readiness_needs_three_distinct_single_person_frames():
    gate=PersonReadiness()
    assert not gate.update(detection(0,people=()),1.1,0,.5)
    assert not gate.update(detection(1),1.1,0,.5)
    assert not gate.update(detection(1),1.2,0,.5)
    assert gate.votes==1
    assert not gate.update(detection(2),1.2,0,.5)
    assert gate.update(detection(3),1.3,0,.5)


@pytest.mark.parametrize('bad',[None,detection(2,stamp=0),detection(2,people=()),
                                  detection(2,people=(BOX,BOX))])
def test_missing_stale_or_multiple_person_resets_readiness(bad):
    gate=PersonReadiness()
    gate.update(detection(1),1.1,0,.5)
    assert not gate.update(bad,1.2,0,.5)
    assert gate.votes==0


def test_person_switch_resets_votes():
    gate=PersonReadiness()
    gate.update(detection(1),1.1,0,.5)
    gate.update(detection(2),1.1,0,.5)
    assert not gate.update(detection(3,people=((80,10,99,90),)),1.1,0,.5)
    assert gate.votes==1


def test_sensor_monitor_actual_thread_receives_runtime():
    rt=Runtime(SimpleNamespace(tello=SimpleNamespace(get_current_state=lambda:{'yaw':0,'bat':80})),{},SimpleNamespace())
    recorded=threading.Event()
    rt.journal=io.StringIO()
    original=rt.log
    def log(event,**data):
        original(event,**data)
        if event=='telemetry_sample': recorded.set(); rt.stop.set()
    rt.log=log
    rt.start_sensor_monitor()
    try:
        assert recorded.wait(1)
    finally:
        rt.stop.set()
        for thread in rt.threads: thread.join(1)
    assert rt.error is None
    assert json.loads(rt.journal.getvalue().splitlines()[0])['telemetry']['bat']==80


def test_worker_signature_error_is_reported_and_stops_runtime():
    rt=Runtime(None,{},SimpleNamespace())
    def needs_argument(arg): pass
    rt.spawn(needs_argument)
    rt.threads[0].join(1)
    assert rt.stop.is_set() and 'TypeError' in rt.error


def waiting_runtime(monkeypatch,counts):
    import classroom_person_runtime as module
    clock=[1.]
    monkeypatch.setattr(module.time,'monotonic',lambda:clock[0])
    rt=ClassroomRuntime(None,{},SimpleNamespace(max_age=1,person_wait_seconds=.8))
    rt.after=0
    rt.check=lambda:None
    rt.log=lambda *a,**k:None
    sequence=[0]
    counts=iter(counts)
    class Wait:
        def wait(self,delay):
            clock[0]+=.1
            sequence[0]+=1
            count=next(counts,0)
            rt.results.put(detection(sequence[0],clock[0],(BOX,)*count))
            return False
    rt.stop=Wait()
    return rt


def test_grounded_setup_waits_through_zero_and_multiple_people(monkeypatch):
    rt=waiting_runtime(monkeypatch,[0,2,1,1,1])
    result,box=rt.wait_for_person()
    assert result.frame.sequence==5 and box==BOX


def test_no_person_times_out_without_flight(monkeypatch):
    rt=waiting_runtime(monkeypatch,[0]*20)
    with pytest.raises(RuntimeError,match='setup timeout'): rt.wait_for_person()


def test_stop_interrupts_setup(monkeypatch):
    rt=waiting_runtime(monkeypatch,[0])
    rt.stop.wait=lambda delay:True
    with pytest.raises(RuntimeError,match='stop requested'):rt.wait_for_person()


def test_main_startup_wires_real_monitor_without_drone_or_gui(monkeypatch,tmp_path):
    import cv2
    import numpy as np
    import scene_runtime as live
    import sensor_diagnostics
    observed=threading.Event()
    class Drone:
        def __init__(self,*args):
            self.tello=SimpleNamespace(streamon=lambda:None,get_current_state=self.state)
        def state(self):
            observed.set()
            return {'bat':80,'yaw':0}
        def connect(self): pass
        def close(self): pass
    monkeypatch.setitem(sys.modules,'drone.controller',SimpleNamespace(DroneController=Drone))
    monkeypatch.setattr(live.Runtime,'capture',lambda rt:rt.frames.put(Frame(1,live.time.monotonic(),np.zeros((100,100,3),np.uint8))))
    monkeypatch.setattr(sensor_diagnostics,'grounded_ranges',lambda rt:rt.stop.wait())
    monkeypatch.setattr(cv2,'imshow',lambda *a:None)
    monkeypatch.setattr(cv2,'destroyAllWindows',lambda:None)
    monkeypatch.setattr(cv2,'waitKey',lambda ms:ord('q') if observed.wait(1) else pytest.fail('monitor was not started correctly'))
    monkeypatch.setattr(live.TerminalControls,'run',lambda self:None)
    monkeypatch.setattr(sys,'argv',['scene_runtime.py','--diagnostics'])
    monkeypatch.chdir(tmp_path)
    live.main()
    rows=[json.loads(line) for path in (tmp_path/'logs').glob('*.jsonl') for line in path.read_text(encoding='utf-8').splitlines()]
    assert any(r['event']=='telemetry_sample' for r in rows)
    assert not any(r['event']=='worker_abort' for r in rows)
