"""Offline sensor/odometry validation. Does not open a drone connection."""
import argparse
import json
import math
from pathlib import Path


def parse_tof(raw):
    parts = raw.strip().split()
    if len(parts) != 2 or parts[0].lower() != 'tof':
        return None
    try:
        mm = int(parts[1])
    except ValueError:
        return None
    return mm / 10. if 0 < mm < 8190 else None


def summarize(records, measurement=None, expected_path_cm=None, expected_yaw_deg=None):
    records = sorted(records, key=lambda r:r['monotonic'])
    start, end = None, None
    if measurement is not None:
        starts = [r for r in records if r['event']=='measurement_begin' and r.get('measurement')==measurement]
        ends = [r for r in records if r['event']=='measurement_end' and r.get('measurement')==measurement]
        if len(starts)!=1 or len(ends)!=1 or ends[0]['monotonic']<=starts[0]['monotonic']:
            raise ValueError('measurement needs exactly one ordered begin/end pair')
        start, end = starts[0]['monotonic'], ends[0]['monotonic']
        records = [r for r in records if start <= r['monotonic'] <= end]
    elif expected_path_cm is not None or expected_yaw_deg is not None:
        raise ValueError('ground-truth comparisons require --measurement')
    packets = [r for r in records if r['event']=='telemetry_sample']
    boundary_gap = bool(start is not None and (not packets or
                        packets[0]['monotonic']-start > .3 or end-packets[-1]['monotonic'] > .3))
    path, gaps, rejected, headings = 0., 0, 0, []
    previous = None
    for r in packets:
        try:
            vx, vy, yaw = [float(r['telemetry'][k]) for k in ('vgx','vgy','yaw')]
            if not all(math.isfinite(v) for v in (vx,vy,yaw)):
                raise ValueError('nonfinite state')
        except (KeyError, TypeError, ValueError):
            rejected += 1
            previous = None
            continue
        speed = math.hypot(vx,vy)*10.  # SDK3 nominal dm/s -> cm/s
        now = r['monotonic']
        if previous:
            dt = now-previous[0]
            if 0 < dt <= .3:
                path += .5*(previous[1]+speed)*dt
            else:
                gaps += 1
        previous = now,speed
        headings.append(yaw)
    net_yaw = None if not headings else sum((b-a+180)%360-180 for a,b in zip(headings,headings[1:]))
    ranges = [r.get('tof_cm') for r in records if r['event']=='tof_sample']
    valid_ranges = [v for v in ranges if isinstance(v,(int,float)) and math.isfinite(v) and v>0]
    frames = [r for r in records if r['event']=='frame_sample']
    fps = None
    if len(frames)>1 and frames[-1]['decoded_at']>frames[0]['decoded_at']:
        fps = (frames[-1]['sequence']-frames[0]['sequence'])/(frames[-1]['decoded_at']-frames[0]['decoded_at'])
    result = dict(telemetry_samples=len(packets), rejected_samples=rejected,
                  measurement_boundary_gap=boundary_gap,
                  telemetry_gaps=gaps, estimated_path_cm=path if len(headings)>1 else None,
                  measured_yaw_change_deg=net_yaw if len(headings)>1 else None,
                  tof_samples=len(ranges), tof_valid_samples=len(valid_ranges),
                  tof_mean_cm=sum(valid_ranges)/len(valid_ranges) if valid_ranges else None,
                  approximate_decode_fps=fps, metric_position_validated=False,
                  units='SDK3 nominal velocity scale 10 cm/s per unit; validate on real hardware',
                  limitations='Path length is not displacement. No XY position/door clearance inferred.')
    if expected_path_cm is not None:
        if expected_path_cm < 0 or not math.isfinite(expected_path_cm):
            raise ValueError('expected path must be finite and nonnegative')
        result['expected_path_cm'] = expected_path_cm
        result['path_error_cm'] = path-expected_path_cm if len(headings)>1 and not gaps and not rejected and not boundary_gap else None
    if expected_yaw_deg is not None:
        if not math.isfinite(expected_yaw_deg):
            raise ValueError('expected yaw must be finite')
        result['yaw_error_deg'] = net_yaw-expected_yaw_deg if len(headings)>1 and not gaps and not rejected and not boundary_gap else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--measurement', type=int)
    p.add_argument('--expected-path-cm', type=float)
    p.add_argument('--expected-yaw-deg', type=float)
    args = p.parse_args()
    try:
        with args.log.open(encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        if not records or any('monotonic' not in r for r in records):
            raise ValueError('log needs new monotonic timestamps; old logs cannot be synchronized')
        report = summarize(records, args.measurement, args.expected_path_cm, args.expected_yaw_deg)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
