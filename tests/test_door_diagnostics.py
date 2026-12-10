import json
import time
from types import SimpleNamespace

import cv2
import numpy as np

from door_diagnostics import DiagnosticWriter
from corridor_runtime import Runtime
from runtime_core import Detection, Frame


def test_low_confidence_and_closed_door_are_diagnostic_only():
    rt = Runtime(None, {}, SimpleNamespace(imgsz=320, door_imgsz=320,
                                          door_labels=['open doorway']))
    def model(image, **kwargs):
        assert kwargs['conf'] == .1
        rt.stop.set()
        boxes = [SimpleNamespace(conf=[score], cls=[cls], xyxy=[(0, 0, 30, 40)])
                 for score, cls in ((.3, 1), (.99, 0), (.7, 1))]
        return [SimpleNamespace(boxes=boxes, names={0: 'closed_door', 1: 'open_doorway'})]
    rt.models = {'door': model}
    rt.frames.put(Frame(1, time.monotonic(), np.zeros((72, 96, 3), dtype=np.uint8)))
    rt.inference()
    result = rt.results.get()
    assert rt.error is None
    assert len(result.door_diagnostics) == 3
    assert len(result.openings) == 1
    assert result.opening[0] == .7
    assert result.opening[2] == 'open doorway'


def test_saved_raw_matches_inference_frame_and_metadata(tmp_path):
    image = np.full((100, 200, 3), 50, dtype=np.uint8)
    door = (.3, (0, 0, 130, 100), 'open doorway')
    result = Detection(Frame(17, 123., image), 124., 10., (), None, door_diagnostics=(door,))
    writer = DiagnosticWriter(tmp_path / 'images')
    writer.submit(result, {'stage': 'before_alignment', 'target': door})
    writer.close()
    record = json.loads(next((tmp_path / 'images').glob('*.json')).read_text())
    assert record['frame_sequence'] == 17
    assert record['entry_candidates'] == []
    assert record['door_diagnostics'][0][0] == .3
    raw = cv2.imdecode(np.frombuffer((writer.directory / record['raw_image']).read_bytes(),
                                   dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(raw, image)
    assert np.all(image == 50)  # overlay never modifies raw input
    assert (writer.directory / record['diagnostic_image']).is_file()


def test_write_failure_does_not_escape_into_mission(tmp_path, capsys):
    blocked = tmp_path / 'file'
    blocked.write_text('occupied')
    result = Detection(Frame(1, 0., np.zeros((10, 10, 3), dtype=np.uint8)), 0., 0., (), None)
    writer = DiagnosticWriter(blocked)
    writer.submit(result, {'stage': 'reacquire_failed'})
    writer.close()
    assert not writer.worker.is_alive()
    assert 'DIAGNOSTIC SAVE FAILED' in capsys.readouterr().out
