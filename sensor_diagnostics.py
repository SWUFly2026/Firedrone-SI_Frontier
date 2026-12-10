"""Read-only state sampling; range queries are restricted to grounded diagnostics."""
import time
from measurement_report import parse_tof


def monitor(runtime):
    previous, last_frame, next_frame = None, -1, 0.
    try:
        while not runtime.stop.is_set():
            state = runtime.drone.tello.get_current_state()
            # DJITelloPy replaces this dictionary on reception. This timestamp
            # is local observation time, NOT a synchronized IMU timestamp.
            if state and state is not previous:
                previous = state
                fields = ('vgx', 'vgy', 'vgz', 'yaw', 'pitch', 'roll',
                          'agx', 'agy', 'agz', 'h', 'bat', 'templ', 'temph')
                runtime.log('telemetry_sample', quiet=True,
                            telemetry={k:state[k] for k in fields if k in state})
            now = time.monotonic()
            frame = runtime.frames.get()
            if frame and frame.sequence != last_frame and now >= next_frame:
                last_frame, next_frame = frame.sequence, now + .5
                result = runtime.results.get()
                runtime.log('frame_sample', quiet=True, sequence=frame.sequence,
                            decoded_at=frame.decoded_at,
                            decode_age_ms=(now-frame.decoded_at)*1000,
                            inference_ms=result.inference_ms if result else None,
                            result_age_ms=(now-result.frame.decoded_at)*1000 if result else None)
            runtime.stop.wait(.01)
    except Exception as exc:
        runtime.error = 'SENSOR_MONITOR: ' + repr(exc)
        runtime.stop.set()


def grounded_ranges(runtime):
    if runtime.args.arm or not runtime.args.diagnostics:
        raise ValueError('range diagnostic worker must never run in armed mode')
    try:
        while not runtime.stop.is_set():
            started = time.monotonic()
            raw = runtime.drone.tello.send_read_command('EXT tof?')
            value = parse_tof(raw)
            runtime.range_status = f'ToF {value} cm | raw {raw}'
            runtime.log('tof_sample', quiet=True, raw=raw, tof_cm=value,
                        query_started=started, query_duration_ms=(time.monotonic()-started)*1000)
            runtime.stop.wait(.5)
    except Exception as exc:
        runtime.error = 'TOF_DIAGNOSTIC: ' + repr(exc)
        runtime.stop.set()
