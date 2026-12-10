"""Bounded, asynchronous evidence capture; never used to authorize motion."""
import json
from pathlib import Path
from queue import Queue, Empty, Full
import threading


def draw_diagnostics(image, detections):
    import cv2

    height, width = image.shape[:2]
    for confidence, box, label in detections:
        x1, y1, x2, y2 = box
        clipped = x1 <= 2 or y1 <= 2 or x2 >= width-2 or y2 >= height-2
        color = (255, 160, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        text = f'{label} {confidence:.2f} DIAG' + (' EDGE' if clipped else '')
        cv2.putText(image, text, (max(0, x1), max(14, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    scores = [f'{label}: {max((c for c, _, name in detections if name == label), default=0):.2f}'
              for label in ('open doorway', 'closed door')]
    cv2.putText(image, 'DIAG >=0.10 | ' + ' | '.join(scores), (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 160, 0), 1)


class DiagnosticWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.queue = Queue(maxsize=16)
        self.stop = threading.Event()
        self.count = 0
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def submit(self, result, metadata):
        try:
            self.queue.put_nowait((result, metadata))
        except Full:
            print('DIAGNOSTIC: image queue full; sample skipped')

    def _run(self):
        import cv2

        while not self.stop.is_set() or not self.queue.empty():
            try:
                result, metadata = self.queue.get(timeout=.1)
            except Empty:
                continue
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                self.count += 1
                stem = f'{self.count:05d}_{metadata["stage"]}_f{result.frame.sequence}'
                raw_name, marked_name = stem + '_raw.png', stem + '_diagnostic.png'
                raw = result.frame.image
                marked = raw.copy()
                draw_diagnostics(marked, result.door_diagnostics)
                for name, image in ((raw_name, raw), (marked_name, marked)):
                    ok, encoded = cv2.imencode('.png', image)
                    if not ok:
                        raise RuntimeError('PNG encoding failed')
                    with (self.directory / name).open('xb') as output:
                        output.write(encoded.tobytes())
                record = dict(metadata, frame_sequence=result.frame.sequence,
                              decoded_at=result.frame.decoded_at,
                              inference_ms=result.inference_ms,
                              shape=list(raw.shape), door_diagnostics=result.door_diagnostics,
                              entry_candidates=result.openings, people=result.people,
                              diagnostic_confidence_floor=.1, entry_confidence_floor=.5,
                              raw_image=raw_name, diagnostic_image=marked_name)
                (self.directory / (stem + '.json')).write_text(
                    json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            except Exception as exc:
                print(f'DIAGNOSTIC SAVE FAILED: {exc}')
            finally:
                self.queue.task_done()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=15)
        if self.worker.is_alive():
            print('DIAGNOSTIC: writer still busy; some queued images may not be saved')
