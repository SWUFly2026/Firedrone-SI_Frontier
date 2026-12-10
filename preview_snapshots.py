"""Opt-in, grounded raw-frame collection; no annotation, uploads or flight calls."""
import json
import queue
import time
import uuid
from pathlib import Path


class PreviewSnapshots:
    def __init__(self, directory, stop, report=print):
        self.directory = Path(directory)
        self.stop = stop
        self.report = report
        self.pending = queue.Queue(maxsize=1)

    def request(self, frame, armed=False, now=None):
        now = time.monotonic() if now is None else now
        if armed or self.stop.is_set():
            return 'disabled: snapshots are grounded-preview only'
        if frame is None or not 0 <= now-frame.decoded_at <= 1.:
            return 'not saved: camera frame missing or stale'
        try:
            # Source is the raw capture slot, never the rendered display.
            self.pending.put_nowait((frame.sequence,frame.decoded_at,frame.image.copy(),now))
        except queue.Full:
            return 'busy: previous snapshot still pending'
        return 'queued: saving raw camera frame (no labels)'

    def save(self, item):
        import cv2
        sequence, decoded_at, image, requested_at = item
        ok, encoded = cv2.imencode('.png',image)
        if not ok:
            raise RuntimeError('PNG encoding failed')
        self.directory.mkdir(parents=True,exist_ok=True)
        name = f'frame_{time.time_ns()}_{sequence}_{uuid.uuid4().hex[:8]}'
        path = self.directory / (name+'.png')
        # Exclusive creation: never overwrite an existing user's image.
        with path.open('xb') as stream:
            stream.write(encoded.tobytes())
        metadata = dict(sequence=sequence,decoded_at=decoded_at,requested_at=requested_at,
                        width=int(image.shape[1]),height=int(image.shape[0]),
                        source='raw_decoded_frame',ground_truth=None,
                        note='Unlabeled. Door open/closed state must be reviewed by a human.')
        with path.with_suffix('.json').open('x',encoding='utf-8') as stream:
            json.dump(metadata,stream,ensure_ascii=False,indent=2)
        return path.resolve()

    def run(self):
        while not self.stop.is_set() or not self.pending.empty():
            try:
                item = self.pending.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                path = self.save(item)
                self.report('[SNAPSHOT] saved: '+str(path))
            except Exception as exc:
                self.report('[SNAPSHOT] save failed (partial files may exist): '+repr(exc))
            finally:
                self.pending.task_done()
