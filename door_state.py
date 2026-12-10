"""Scene model with the extra closed_door / open_doorway state head.

The fine-tuned checkpoint stores two things: the 5-class segmentation detector
(loaded by YOLO as usual) and a small classifier under ``door_state_weights``
that YOLO ignores. This module rebuilds that classifier, taps the detector's
feature maps while it runs, and judges each door/doorway box once more.

The head is a second opinion on the detector's own class, never a free-space
guarantee. If it is missing or fails, detection continues without it.
"""
import math
from pathlib import Path

DOOR_CLASSES = ('door', 'doorway')
CLOSED_STATE = 'closed_door'
OPEN_STATE = 'open_doorway'
# The detector's 'doorway' is vetoed only when the head is clearly sure it is closed.
DEFAULT_VETO_CONFIDENCE = .6
# The detector often flips one and the same opening between 'doorway' and 'door' at 0.3-0.5 while the
# head keeps answering open_doorway (1.00). A box the head is sure is open therefore qualifies at a
# lower detector confidence than a bare 'doorway' detection.
HEAD_OPEN_CONFIDENCE = .9
HEAD_MIN_DETECTOR_CONFIDENCE = .25


def head_vetoes_doorway(label, state, veto_confidence=DEFAULT_VETO_CONFIDENCE):
    """True when a detector 'doorway' should be treated as a closed door instead."""
    if label != 'doorway' or not state:
        return False
    name, confidence = state
    return name == CLOSED_STATE and confidence >= veto_confidence


def _overlap(a, b):
    width, height = min(a[2], b[2])-max(a[0], b[0]), min(a[3], b[3])-max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.
    inter = width*height
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def open_doorway_candidates(items, door_conf=.5, veto=DEFAULT_VETO_CONFIDENCE,
                            head_min_conf=HEAD_MIN_DETECTOR_CONFIDENCE, head_open=HEAD_OPEN_CONFIDENCE):
    """[(confidence, box)] of open-doorway candidates from door/doorway detections.

    items: (class_name, confidence, box, state) with state = (head_name, head_confidence) or None.
    A 'doorway' detection qualifies at door_conf unless the head calls it closed; a door or doorway
    box the head is sure is open qualifies at head_min_conf. Boxes of one opening merge into one."""
    found = []
    for name, conf, box, state in items:
        sure_open = state is not None and state[0] == OPEN_STATE and state[1] >= head_open
        if name == 'doorway' and conf >= door_conf and not head_vetoes_doorway(name, state, veto):
            found.append((conf, tuple(box)))
        elif sure_open and name in DOOR_CLASSES and conf >= head_min_conf:
            found.append((conf, tuple(box)))
    merged = []
    for conf, box in sorted(found, key=lambda f: -f[0]):
        if not any(_overlap(box, kept[1]) >= .3 for kept in merged):
            merged.append((conf, box))
    return merged


def letterbox_geometry(image_shape, input_shape, imgsz):
    """Map original-image pixels to the network input the way Ultralytics letterboxes.

    Returns (ratio, left, top). The padding is read from the real input size, so it
    holds for the rectangular inputs Ultralytics uses at inference.
    """
    height, width = image_shape[:2]
    ratio = min(imgsz / height, imgsz / width)
    in_h, in_w = input_shape
    left = (in_w - round(width * ratio)) / 2
    top = (in_h - round(height * ratio)) / 2
    return ratio, left, top


def normalized_boxes(boxes, image_shape, input_shape, imgsz):
    """Original-pixel xyxy boxes -> 0..1 coordinates of the network input."""
    ratio, left, top = letterbox_geometry(image_shape, input_shape, imgsz)
    in_h, in_w = input_shape
    return [((x1*ratio+left)/in_w, (y1*ratio+top)/in_h, (x2*ratio+left)/in_w, (y2*ratio+top)/in_h)
            for x1, y1, x2, y2 in boxes]


class DoorStateHead:
    def __init__(self, torch, network, names, pool_size, trained_imgsz):
        self.torch, self.network = torch, network
        self.names, self.pool_size, self.trained_imgsz = names, pool_size, trained_imgsz

    @classmethod
    def from_checkpoint(cls, path):
        """Returns None when the file carries no state head (e.g. the old model)."""
        import torch
        from torch import nn
        checkpoint = torch.load(str(path), map_location='cpu', weights_only=False)
        config = checkpoint.get('door_state_config')
        weights = checkpoint.get('door_state_weights')
        if not config or weights is None:
            return None
        names = {int(k): str(v) for k, v in config['names'].items()}
        if set(names) != {0, 1}:
            raise ValueError('door state head must have classes 0 and 1')
        hidden = int(config.get('hidden', 128))
        feature_dim = int(weights['1.weight'].shape[1])
        network = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden),
                                nn.SiLU(), nn.Dropout(.2), nn.Linear(hidden, 2))
        network.load_state_dict(weights)
        network.eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        return cls(torch, network, names, int(config.get('pool_size', 3)),
                   int(config.get('imgsz', 640)))

    def pool(self, features, boxes):
        """3x3 grid of feature samples inside each box, all levels joined (RoI pooling)."""
        torch = self.torch
        functional = torch.nn.functional
        size = self.pool_size
        box = torch.tensor(boxes, dtype=torch.float32)
        positions = (torch.arange(size) + .5) / size
        xs = box[:, 0, None] + (box[:, 2]-box[:, 0])[:, None]*positions
        ys = box[:, 1, None] + (box[:, 3]-box[:, 1])[:, None]*positions
        grid = torch.stack((xs[:, None, :].expand(-1, size, -1),
                            ys[:, :, None].expand(-1, -1, size)), dim=-1)*2-1
        index = torch.zeros(len(boxes), dtype=torch.long)
        return torch.cat([functional.grid_sample(f.float().index_select(0, index), grid,
                                                 align_corners=False, mode='bilinear',
                                                 padding_mode='zeros').flatten(1)
                          for f in features], dim=1)

    def classify(self, features, boxes):
        """boxes: normalized xyxy (network input). Returns [(state_name, confidence)]."""
        if not boxes:
            return []
        with self.torch.no_grad():
            probability = self.network(self.pool(features, boxes)).softmax(1)
            confidence, index = probability.max(1)
        return [(self.names[int(i)], float(c)) for c, i in zip(confidence, index)]


class DoorStateScene:
    """Callable like a YOLO model; every result also carries ``door_states``.

    ``door_states`` maps a box index of ``result.boxes`` to (state_name, confidence)
    for door/doorway boxes. It is empty when the head is absent or failed.
    """
    def __init__(self, path, factory, use_head=True):
        self.yolo = factory(str(path))
        self.names = self.yolo.names
        self.head = DoorStateHead.from_checkpoint(path) if use_head else None
        self.features = None
        self.error = None
        if self.head is not None:
            self.yolo.model.model[-1].register_forward_pre_hook(self._capture)

    @property
    def has_head(self):
        return self.head is not None and self.error is None

    def _capture(self, module, inputs):
        self.features = tuple(inputs[0])

    def __call__(self, image, imgsz=640, **options):
        self.features = None
        results = self.yolo(image, imgsz=imgsz, **options)
        for result in results:
            result.door_states = self._states(result, image.shape, imgsz)
        return results

    def _states(self, result, image_shape, imgsz):
        if self.head is None or self.error is not None or self.features is None:
            return {}
        try:
            if result.boxes is None or not len(result.boxes) or self.features[0].shape[0] != 1:
                return {}
            indices = [i for i, cls in enumerate(result.boxes.cls.tolist())
                       if str(result.names[int(cls)]).lower() in DOOR_CLASSES]
            if not indices:
                return {}
            stride = int(self.yolo.model.stride[0])
            input_shape = (self.features[0].shape[2]*stride, self.features[0].shape[3]*stride)
            boxes = [tuple(result.boxes.xyxy[i].tolist()) for i in indices]
            states = self.head.classify(self.features, normalized_boxes(boxes, image_shape,
                                                                         input_shape, imgsz))
            return dict(zip(indices, states))
        except Exception as exc:  # the head is advisory: never break detection
            self.error = repr(exc)
            print('[DOOR-STATE] head disabled:', self.error, flush=True)
            return {}
        finally:
            self.features = None


def load_door_state_scene(path, factory, use_head=True):
    """Same checks as load_scene_model, but returns the head-carrying wrapper."""
    from single_scene_model import load_scene_model
    scene = DoorStateScene(path, factory, use_head)
    load_scene_model(path, lambda _: scene)  # validates the class names, loads nothing twice
    return scene


def trim_to_open_part(box, solids, min_keep=.3, min_vertical=.5):
    """Narrow an open-doorway box to its open part when a closed leaf, window or mirror covers the rest.

    A two-leaf door with one leaf shut is detected as one doorway box, whose centre lies on the closed
    leaf. `solids` are boxes of things that are NOT passable. A solid that covers almost the whole box is
    the same object seen twice and is ignored; so is a trim that would leave less than `min_keep` of it."""
    x1, y1, x2, y2 = box
    width, height = x2-x1, y2-y1
    if width <= 0 or height <= 0:
        return box
    spans = [(x1, x2)]
    for sx1, sy1, sx2, sy2 in solids:
        if min(y2, sy2)-max(y1, sy1) < min_vertical*height or sx2 <= x1 or sx1 >= x2:
            continue
        if sx1 <= x1+.1*width and sx2 >= x2-.1*width:
            continue
        cut = []
        for a, b in spans:
            if sx2 <= a or sx1 >= b:
                cut.append((a, b))
                continue
            if sx1 > a:
                cut.append((a, sx1))
            if sx2 < b:
                cut.append((sx2, b))
        spans = cut or spans
    a, b = max(spans, key=lambda s: s[1]-s[0])
    if b-a < min_keep*width:
        return box
    return (int(a), y1, int(b), y2)
