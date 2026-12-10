import json
import subprocess
import sys
import threading
from pathlib import Path
import cv2
import numpy as np
from preview_snapshots import PreviewSnapshots
from runtime_core import Frame
from terminal_controls import ApprovalGate, TerminalControls


def frame(time=1.):
    return Frame(1,time,np.full((40,60,3),42,np.uint8))


def test_opt_in_snapshot_is_lossless_unlabeled_and_not_source_mutation(tmp_path):
    stop=threading.Event()
    writer=PreviewSnapshots(tmp_path/'raw',stop)
    source=frame()
    assert writer.request(source,now=1.1).startswith('queued')
    item=writer.pending.get_nowait()
    source.image[:]=0
    path=writer.save(item)
    saved=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    assert np.all(saved==42)
    metadata=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    assert metadata['ground_truth'] is None and metadata['source']=='raw_decoded_frame'


def test_stale_missing_and_armed_requests_never_queue(tmp_path):
    writer=PreviewSnapshots(tmp_path,threading.Event())
    for f,armed in [(None,False),(frame(0),False),(frame(2),True),(frame(3),False)]:
        writer.request(f,armed=armed,now=2)
        assert writer.pending.empty()


def test_queue_is_bounded(tmp_path):
    writer=PreviewSnapshots(tmp_path,threading.Event())
    writer.request(frame(),now=1.1)
    assert writer.request(frame(),now=1.1).startswith('busy')
    assert writer.pending.qsize()==1


def test_snapshot_key_does_not_approve_pending_flight():
    gate=ApprovalGate()
    gate.begin()
    called=[]
    terminal=TerminalControls(gate,threading.Event(),threading.Event(),on_snapshot=lambda:called.append('save'))
    for char in 's\n': terminal.feed(char)
    assert called==['save'] and not gate.event.is_set()


def test_save_error_does_not_crash_worker(tmp_path):
    stop=threading.Event()
    messages=[]
    writer=PreviewSnapshots(tmp_path,stop,messages.append)
    writer.request(frame(),now=1.1)
    def fail(item): raise OSError('disk full')
    writer.save=fail
    stop.set()
    writer.run()
    assert 'save failed' in messages[0] and writer.pending.empty()


def test_arm_collection_rejected_before_drone_import():
    import scene_runtime
    result=subprocess.run([sys.executable,str(Path(scene_runtime.__file__)),
                           '--arm','--snapshot-dir','raw'],capture_output=True,text=True)
    assert result.returncode==2 and 'grounded collection only' in result.stderr
