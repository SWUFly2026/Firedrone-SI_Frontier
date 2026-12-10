"""One inference pass supplies people, door leaves and doorway masks."""
import time
from pathlib import Path
from aperture_guard import Region, normalize_label, propose_aperture
from runtime_core import Detection, same_box
from door_state import head_vetoes_doorway, open_doorway_candidates


def load_scene_model(path, factory):
    if not Path(path).is_file():
        raise ValueError('offline model missing: '+str(path))
    model = factory(str(path))
    names = model.names.values() if isinstance(model.names,dict) else model.names
    labels = {normalize_label(name) for name in names}
    if not {'door','doorway'} <= labels or not labels.intersection({'person','people'}):
        raise ValueError('single model must contain person/people, door and doorway classes')
    return model


def infer_scene(model, frame, imgsz, clock=time.monotonic):
    started = clock()
    people, doorways, obstacles, regions = [], [], [], []
    door_items = []
    # Exactly ONE model call, owned by the inference worker, never by the GUI.
    for result in model(frame.image, imgsz=imgsz, verbose=False):
        if result.boxes is None:
            continue
        masks = getattr(result,'masks',None)
        polygons = masks.xy if masks is not None else []
        door_states = getattr(result,'door_states',None) or {}
        for index, box in enumerate(result.boxes):
            conf = float(box.conf[0])
            name = normalize_label(result.names[int(box.cls[0])])
            if name in ('door', 'doorway') and door_states.get(index):
                door_items.append((name, conf, tuple(map(int, box.xyxy[0])), door_states[index]))
            if conf < .5:
                continue
            label = normalize_label(result.names[int(box.cls[0])])
            # The door-state head says this 'doorway' is a closed door: never use it as an opening.
            if head_vetoes_doorway(label, door_states.get(index)):
                label = 'door'
            bbox = tuple(map(int,box.xyxy[0]))
            polygon = tuple(map(tuple,polygons[index].tolist())) if index<len(polygons) else ()
            regions.append(Region(label,conf,bbox,polygon))
            if label in ('person','people'):
                people.append(bbox)
            elif label == 'doorway':
                doorways.append((conf,bbox,label))
            else:
                # Known solid-surface candidates veto motion. Absence of
                # these classes is NOT absence of furniture or other hazards.
                obstacles.append(bbox)
    # Sure-open boxes the detector only half believes (it flips doorway/door at 0.3-0.5): keep them as doorways.
    for conf, bbox in open_doorway_candidates(door_items):
        if not any(r.label == 'doorway' and same_box(bbox, tuple(r.box)) for r in regions):
            regions.append(Region('doorway', conf, bbox, ()))
            doorways.append((conf, bbox, 'doorway'))
    aperture = propose_aperture(regions,frame.image.shape,people,obstacles)
    ended = clock()
    return Detection(frame,ended,(ended-started)*1000,tuple(people),
                     max(doorways,default=None),tuple(obstacles),tuple(regions),aperture,
                     openings=tuple(doorways))
