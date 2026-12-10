"""Camera-only dataset capture: SPACE/S saves a raw PNG; Q/ESC exits."""
import argparse
from datetime import datetime
from pathlib import Path
import threading
import time
import uuid


def save_image(image, directory):
    import cv2

    path = directory / (datetime.now().strftime('drone_%Y%m%d_%H%M%S_%f_')
                        + uuid.uuid4().hex[:8] + '.png')
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    # Python file I/O supports Korean Windows paths. Never overwrite an image.
    with path.open('xb') as output:
        output.write(encoded.tobytes())
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='192.168.10.1')
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent / 'captures')
    args = parser.parse_args()
    import av
    import cv2
    from djitellopy import Tello

    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    drone = Tello(host=args.host)
    stop = threading.Event()
    lock = threading.Lock()
    latest = None
    error = None

    def capture():
        nonlocal latest, error
        try:
            with av.open(drone.get_udp_video_address(), timeout=(5.0, 2.0)) as stream:
                for frame in stream.decode(video=0):
                    if stop.is_set():
                        break
                    image = frame.to_ndarray(format='bgr24')
                    with lock:
                        latest = (image, time.monotonic())
        except Exception as exc:
            error = repr(exc)
        finally:
            stop.set()

    worker = None
    connected = False
    window = 'Drone camera | SPACE/S save | Q/ESC quit'
    saved = 0
    try:
        drone.connect()
        connected = True
        print(f'Battery: {drone.get_battery()}%')
        drone.streamon()
        worker = threading.Thread(target=capture, daemon=True)
        worker.start()
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        print(f'Save folder: {directory}\nClick the video window, then SPACE/S to save.')
        started = time.monotonic()
        while not stop.is_set():
            with lock:
                snapshot = latest
            if snapshot is not None:
                raw, decoded_at = snapshot
                age = time.monotonic() - decoded_at
                display = raw.copy()
                cv2.putText(display, f'SPACE/S: save | Q/ESC: quit | saved {saved} | age {age:.1f}s',
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                cv2.imshow(window, display)
            elif time.monotonic() - started > 10:
                raise RuntimeError('No video received within 10 seconds')
            key = cv2.waitKey(20) & 255
            if key in (ord('q'), ord('Q'), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (32, ord('s'), ord('S')):
                if snapshot is None or time.monotonic() - snapshot[1] > 1.0:
                    print('Not saved: waiting for a fresh video frame.')
                    continue
                try:
                    path = save_image(snapshot[0], directory)
                    saved += 1
                    print(f'Saved {saved}: {path}')
                except (OSError, RuntimeError, cv2.error) as exc:
                    print(f'Save failed: {exc}')
        if error:
            raise RuntimeError(f'Camera decoder stopped: {error}')
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if worker is not None:
            worker.join(timeout=7)
        try:
            if connected:
                drone.end()
        finally:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
