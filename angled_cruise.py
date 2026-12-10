"""Bounded body-frame RC translation with yaw-aware command mixing.

SDK 3.0 specifies vgx/vgy in dm/s. Their horizontal norm is integrated as
travelled path length, NOT metrically localized forward displacement. Heading
feedback keeps commands along the requested bearing; drift is not measured.
"""
import math
import time


def wrap(angle):
    return (angle + 180) % 360 - 180


def body_command(relative_bearing, speed=10):
    """Right-positive angle relative to body nose; RC is (right, forward)."""
    angle = math.radians(relative_bearing)
    return round(speed * math.sin(angle)), round(speed * math.cos(angle))


def distance_budget(front_cm):
    if front_cm is None or not math.isfinite(front_cm) or front_cm < 100:
        raise RuntimeError('front 1m clearance not measured; angled cruise inhibited')
    return min(100., front_cm - 60.)


class VelocityMeter:
    """Local receipt monitor for installed DJITelloPy's replaced state dicts."""
    def __init__(self, tello, clock=time.monotonic):
        self.tello, self.clock = tello, clock
        self.previous = tello.get_current_state()
        self.stamp = None

    def prime(self):
        """Require an actual newly replaced telemetry packet before first use."""
        deadline = self.clock()+1.
        while self.clock() < deadline:
            if self.tello.get_current_state() is not self.previous:
                return self.sample()
            time.sleep(.01)
        raise RuntimeError('no new telemetry before cruise')

    def sample(self):
        now = self.clock()
        state = self.tello.get_current_state()
        if state is not self.previous:
            self.previous, self.stamp = state, now
        if self.stamp is None or now-self.stamp > .3:
            raise RuntimeError('telemetry stalled')
        try:
            yaw, vx, vy = (float(state[k]) for k in ('yaw', 'vgx', 'vgy'))
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError('missing yaw/velocity telemetry') from exc
        if not all(math.isfinite(v) for v in (yaw, vx, vy)):
            raise RuntimeError('invalid telemetry')
        speed_cm_s = math.hypot(vx, vy)*10.0
        if speed_cm_s > 60:
            raise RuntimeError('unexpected speed or telemetry units; calibration required')
        return yaw, speed_cm_s


class AngledCruise:
    """Only one owner sends SDK commands. Range queries occur at zero RC.

    Every nonzero burst is <= 0.20 s with stop/perception checks at 20 Hz.
    No waiting for slow inference/ToF while a nonzero RC command is active.
    """
    def __init__(self, send_rc, sample, guard, distance_query, clock=time.monotonic,
                 sleep=time.sleep):
        self.send, self.sample, self.guard = send_rc, sample, guard
        self.distance_query, self.clock, self.sleep = distance_query, clock, sleep
        self.travelled = 0.

    def run(self, distance_cm, heading_deg, relative_bearing=-45.):
        if not 0 < distance_cm <= 100:
            raise ValueError('distance must be in (0, 100] cm')
        start, last, previous_speed = self.clock(), None, 0.
        distance = 0.
        # Reserve stopping margin; never extend motion to make rounded logs.
        target = max(0., distance_cm-5.)
        stationary_at = start
        try:
            while distance < target:
                reason = self.guard()
                if reason:
                    return reason
                if self.clock()-start > 12:
                    raise RuntimeError('cruise deadline; position uncertain')
                self.send(0, 0, 0, 0)
                range_cm = self.distance_query()
                if range_cm is None or not math.isfinite(range_cm) or range_cm < 60:
                    raise RuntimeError('angled ToF unavailable/near obstacle')
                # ToF query may block; re-check all freshness AFTER it returns.
                reason = self.guard()
                if reason:
                    return reason
                burst_end = self.clock()+.20
                while self.clock() < burst_end and distance < target:
                    reason = self.guard()
                    if reason:
                        return reason
                    yaw, speed = self.sample()
                    now = self.clock()
                    if abs(wrap(yaw-heading_deg)) > 10:
                        raise RuntimeError('heading drift exceeds 10 degrees')
                    if last is not None:
                        dt = now-last
                        if dt > .35:
                            # We were stopped querying ToF. Conservatively add
                            # a small braking allowance, never integrate stale
                            # speeds across a long blocked query.
                            distance += min(5., previous_speed*.2)
                        else:
                            distance += (previous_speed+speed)*.5*dt
                    self.travelled = distance
                    last, previous_speed = now, speed
                    if speed > 1:
                        stationary_at = now
                    elif now-stationary_at > 2:
                        raise RuntimeError('no measured travel; stop rather than spin in place')
                    if distance >= target:
                        break
                    lr, fb = body_command(relative_bearing+wrap(heading_deg-yaw))
                    self.send(lr, fb, 0, 0)
                    self.sleep(.05)
                self.send(0, 0, 0, 0)
            return 'distance_limit'
        finally:
            self.send(0, 0, 0, 0)
