import threading
from types import SimpleNamespace
import numpy as np
import pytest
from runtime_core import Frame
from single_scene_model import load_scene_model, infer_scene
from scene_runtime import Runtime, ai_result_view


NAMES={0:'doorway',1:'door',2:'people',3:'window',4:'mirror'}


def result():
    boxes=[SimpleNamespace(cls=[i],conf=[.9],xyxy=[(10+i*5,10,60+i*5,80)]) for i in range(5)]
    return SimpleNamespace(names=NAMES,boxes=boxes,masks=None)


def test_one_call_returns_people_and_doorways_without_using_door_as_target():
    calls=[]
    def model(image,**kwargs):
        calls.append(kwargs)
        return [result()]
    frame=Frame(1,1.,np.zeros((100,100,3),np.uint8))
    d=infer_scene(model,frame,256)
    assert len(calls)==1 and calls[0]['imgsz']==256
    assert len(d.people)==1 and d.people[0]==(20,10,70,80)
    assert d.opening[2]=='doorway' and len(d.regions)==5
    assert len(d.obstacles)==3
    assert d.aperture.entry_allowed is False
    assert d.frame is frame


def test_low_confidence_and_missing_masks_are_handled():
    r=result()
    r.boxes[2].conf=[.1]
    frame=Frame(1,1.,np.zeros((100,100,3),np.uint8))
    d=infer_scene(lambda *a,**k:[r],frame,256)
    assert not d.people and d.aperture.target is None


def test_loader_constructs_only_one_model(tmp_path):
    path=tmp_path/'scene.pt'
    path.touch()
    calls=[]
    model=SimpleNamespace(names=NAMES)
    loaded=load_scene_model(path,lambda p:calls.append(p) or model)
    assert loaded is model and calls==[str(path)]


def test_missing_model_does_not_trigger_download(tmp_path):
    with pytest.raises(ValueError,match='missing'):
        load_scene_model(tmp_path/'missing.pt',lambda p:pytest.fail('must not load'))


def test_person_only_model_rejected(tmp_path):
    path=tmp_path/'person.pt'
    path.touch()
    with pytest.raises(ValueError,match='must contain'):
        load_scene_model(path,lambda p:SimpleNamespace(names={0:'person'}))


def test_worker_skips_intermediate_frames_while_model_is_busy():
    started,release=threading.Event(),threading.Event()
    seen=[]
    rt=Runtime(None,{},SimpleNamespace(imgsz=256))
    def model(image,**kwargs):
        seen.append(int(image[0,0,0]))
        if len(seen)==1:
            started.set()
            assert release.wait(2)
        else:
            rt.stop.set()
        return [result()]
    rt.models={'scene':model}
    def frame(n):
        return Frame(n,float(n),np.full((100,100,3),n,np.uint8))
    rt.frames.put(frame(1))
    worker=threading.Thread(target=rt.inference)
    worker.start()
    try:
        assert started.wait(2)
        rt.frames.put(frame(2))
        rt.frames.put(frame(3))
        release.set()
        worker.join(2)
        assert not worker.is_alive() and rt.error is None
        assert seen==[1,3] and rt.results.get().frame.sequence==3
    finally:
        rt.stop.set()
        release.set()
        worker.join(2)


def test_overlay_uses_copy_of_analysis_source_not_newest_image():
    class CV:
        def putText(self,*args): pass
    frame=Frame(1,1.,np.full((100,100,3),7,np.uint8))
    d=infer_scene(lambda *a,**k:[],frame,256)
    view=ai_result_view(CV(),d,2.,0.,1.) # stale result, text only
    assert np.all(view==7) and not np.shares_memory(view,frame.image)
    view[:]=99
    assert np.all(frame.image==7)
