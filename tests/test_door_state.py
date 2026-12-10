import pytest
import torch
from torch import nn
from types import SimpleNamespace as NS

import door_state
from door_state import (DoorStateHead, DoorStateScene, head_vetoes_doorway, letterbox_geometry,
                        normalized_boxes)

CHANNELS = (64, 128, 256)  # 448 channels x 3x3 cells = 4032 features, as in the fine-tuned model


def checkpoint(tmp_path, with_head=True):
    network = nn.Sequential(nn.LayerNorm(4032), nn.Linear(4032, 128), nn.SiLU(), nn.Dropout(.2),
                            nn.Linear(128, 2))
    data = {'model': 'detector'}
    if with_head:
        data['door_state_config'] = {'names': {0: 'closed_door', 1: 'open_doorway'},
                                     'pool_size': 3, 'hidden': 128, 'imgsz': 640}
        data['door_state_weights'] = network.state_dict()
    path = tmp_path / 'model.pt'
    torch.save(data, path)
    return path


def features(batch=1, size=(40, 52)):
    h, w = size
    return (torch.randn(batch, CHANNELS[0], h, w), torch.randn(batch, CHANNELS[1], h//2, w//2),
            torch.randn(batch, CHANNELS[2], h//4, w//4))


def test_old_model_without_head_gives_none(tmp_path):
    assert DoorStateHead.from_checkpoint(checkpoint(tmp_path, with_head=False)) is None


def test_head_pools_4032_numbers_and_names_the_state(tmp_path):
    head = DoorStateHead.from_checkpoint(checkpoint(tmp_path))
    assert head.names == {0: 'closed_door', 1: 'open_doorway'}
    boxes = [(.1, .1, .5, .9), (.4, .2, .9, .8)]
    assert head.pool(features(), boxes).shape == (2, 4032)
    result = head.classify(features(), boxes)
    assert [name for name, _ in result] and all(n in head.names.values() and 0 <= c <= 1 for n, c in result)
    assert head.classify(features(), []) == []


def test_letterbox_mapping_matches_ultralytics_rectangular_input():
    # 960x720 frame at imgsz 416 -> 416x312 content padded to a 416x320 input (4px bars).
    ratio, left, top = letterbox_geometry((720, 960), (320, 416), 416)
    assert ratio == pytest.approx(416/960) and left == 0 and top == pytest.approx(4)
    (box,) = normalized_boxes([(0, 0, 960, 720)], (720, 960), (320, 416), 416)
    assert box == pytest.approx((0, 4/320, 1, 316/320))


@pytest.mark.parametrize('label,state,expected', [
    ('doorway', ('closed_door', .9), True),
    ('doorway', ('closed_door', .5), False),     # not sure enough to veto
    ('doorway', ('open_doorway', .99), False),
    ('doorway', None, False),                      # no head: detector class stands
    ('door', ('closed_door', .99), False),         # only an opening is ever vetoed
])
def test_veto_rule(label, state, expected):
    assert head_vetoes_doorway(label, state) is expected


class FakeLayer(nn.Module):
    def forward(self, x):
        return x


class Boxes:
    def __init__(self, cls, xyxy, conf):
        self.cls, self.xyxy, self.conf = torch.tensor(cls), torch.tensor(xyxy), torch.tensor(conf)

    def __len__(self):
        return len(self.cls)


def fake_yolo(boxes):
    layer = FakeLayer()
    model = NS(model=[layer], stride=torch.tensor([8, 16, 32]))
    result = NS(names={0: 'doorway', 1: 'door', 2: 'people'}, boxes=boxes)

    def call(image, imgsz=416, **options):
        layer(list(features(size=(40, 52))))  # what the detector's head receives
        return [result]
    call.names = result.names
    call.model = model
    return call


def scene(tmp_path, boxes):
    return DoorStateScene(checkpoint(tmp_path), lambda path: fake_yolo(boxes))


def test_only_door_and_doorway_boxes_are_judged(tmp_path):
    boxes = Boxes([0., 2., 1.], [[10, 10, 400, 700]]*3, [.9, .9, .9])
    out = scene(tmp_path, boxes)(NS(shape=(720, 960, 3)), imgsz=416)
    assert sorted(out[0].door_states) == [0, 2]  # people (index 1) is not a door


def test_head_failure_never_breaks_detection(tmp_path, monkeypatch):
    s = scene(tmp_path, Boxes([0.], [[10, 10, 400, 700]], [.9]))
    monkeypatch.setattr(s.head, 'classify', lambda *a: (_ for _ in ()).throw(RuntimeError('boom')))
    out = s(NS(shape=(720, 960, 3)), imgsz=416)
    assert out[0].door_states == {} and 'boom' in s.error and not s.has_head
    assert s(NS(shape=(720, 960, 3)), imgsz=416)[0].door_states == {}  # stays off, no retry


def test_no_head_means_empty_states(tmp_path):
    s = DoorStateScene(checkpoint(tmp_path, with_head=False), lambda p: fake_yolo(Boxes([0.], [[1, 1, 9, 9]], [.9])))
    assert not s.has_head and s(NS(shape=(720, 960, 3)), imgsz=416)[0].door_states == {}
