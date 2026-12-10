"""Long-range approach (about 7m -> ~1m) with vision steering and a forward ToF guard.

The scene model has NO desk/chair class: furniture is not detected. Safety here is
(1) flying above desk height, (2) one forward ToF beam, (3) stopping on any
window/mirror/second-person surprise. It cannot see low, side or glass obstacles.
Range beyond the ToF limit arrives as math.inf (free), invalid readings as None.
"""
import math
from angled_cruise import wrap
from runtime_core import same_box
from person_height import focal_px, SHOULDER_BOX_CM

HFOV_DEG = 66.0        # Tello 960x720 horizontal field of view (approximate)

HANDOFF_CM = 115       # stop here, aligned, then ToF-only final approach
TOO_NEAR_CM = 50       # abort: something is much closer than the person should be
PERSON_NEAR_MIN_CM = 30   # a visible, near-sized person this close is the target, not an obstacle: hold
PERSON_NEAR_BOX_CM = 130  # the box width must say the person really is this close
SLOW_CM = (200, 150)   # slower below these
CRUISE = 20           # rc units, ~17 cm/s on this drone (rc 12 ~ 10 cm/s)
CENTER_FRACTION = .06
TURN_FIRST_FRACTION = .12
HANDOFF_SAMPLES = 3


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def pick_target(people, previous=None):
    """Several people may be visible: keep the previous target, else the largest (closest)."""
    if previous is not None:
        same = [b for b in people if same_box(previous, b)]
        if same:
            return max(same, key=area)
    return max(people, key=area)


def hazard_from(obstacles, shape):
    """Door/window/mirror boxes have no distance: only a LARGE box across the centre
    column counts as ahead; small or side ones (far walls) do not hold the drone."""
    height, width = shape[:2]
    for b in obstacles:
        covers_center = b[0] < width*.5 < b[2]
        if covers_center and area(b) > .35*width*height:
            return True
    return False


class AimController:
    """Look -> turn by the measured angle using TELEMETRY yaw -> settle -> look again.

    Vision arrives ~0.4s late at ~4 fps, so steering proportionally on the live box
    oscillates and crawls. Here one detection sets a yaw target; the (fast) telemetry
    yaw closes the loop, and the next detection is only used after the turn settles.
    """
    def __init__(self):
        self.target = None
        self.settle_until = 0.
        self.last_seq = -1

    def step(self, now, frame_seq, frame_time, err_frac, yaw_deg):
        """Return (yaw_command, turning)."""
        if self.target is None:
            if err_frac is None or frame_seq == self.last_seq or frame_time <= self.settle_until:
                return 0, False
            self.last_seq = frame_seq
            angle = err_frac*HFOV_DEG
            if abs(angle) <= 4:
                return 0, False
            self.target = wrap(yaw_deg+angle)
        error = wrap(self.target-yaw_deg)
        if abs(error) <= 3:
            self.target = None
            self.settle_until = now+.6
            return 0, False
        # Measured: rc yaw 8 turned only ~0.7 deg/s. Use a firm minimum, slow near target.
        cmd = clamp(round(error*1.5), -60, 60)
        if abs(cmd) < 18:
            cmd = 18 if error > 0 else -18
        return cmd, True


class FarApproachPolicy:
    def __init__(self):
        self.last_seq = None
        self.ready = 0
        self.target = None

    def command(self, people, width, tof_cm, tof_seq, hazard=False, yaw_cmd=None):
        """Return ((lr, fb, ud, yaw), state). state: moving|hold|handoff."""
        if not people or tof_cm is None or (isinstance(tof_cm, float) and math.isnan(tof_cm)):
            self.ready = 0
            return (0, 0, 0, 0), 'hold'
        box = self.target = pick_target(people, self.target)
        err = (box[0]+box[2])/(2*width)-.5
        yaw = 0 if abs(err) < .04 else clamp(round(err*40), -10, 10)
        if yaw_cmd is not None:
            yaw = yaw_cmd
        if tof_cm < TOO_NEAR_CM:
            # In a real flight the beam passed over a seated person and first read 66 cm, then 44 cm: the drone was
            # already stopped next to the person it was approaching. Landing there helps nobody; hold and let the
            # ToF-only final approach take over. Anything else this close still aborts.
            span = box[2]-box[0]
            box_cm = focal_px(width)*SHOULDER_BOX_CM/span if span > 0 else 1e9
            if tof_cm >= PERSON_NEAR_MIN_CM and box_cm <= PERSON_NEAR_BOX_CM:
                if abs(err) > CENTER_FRACTION:
                    self.ready = 0
                    return (0, 0, 0, yaw), 'moving'
                if tof_seq != self.last_seq:
                    self.last_seq = tof_seq
                    self.ready += 1
                return (0, 0, 0, 0), 'handoff' if self.ready >= HANDOFF_SAMPLES else 'moving'
            raise RuntimeError(f'far approach: obstacle/person too near ({tof_cm:.0f}cm)')
        if hazard:
            self.ready = 0
            return (0, 0, 0, 0), 'hold'
        if tof_cm <= HANDOFF_CM:
            if abs(err) > CENTER_FRACTION:
                self.ready = 0
                return (0, 0, 0, yaw), 'moving'
            if tof_seq != self.last_seq:
                self.last_seq = tof_seq
                self.ready += 1
            return (0, 0, 0, 0), 'handoff' if self.ready >= HANDOFF_SAMPLES else 'moving'
        self.ready = 0
        if abs(err) > TURN_FIRST_FRACTION or yaw_cmd:
            return (0, 0, 0, yaw), 'moving'
        # rc 12 measured ~10 cm/s. The ToF only sees ~1.2 m, so 'inf' means 'unknown but not
        # close': cruise at ~17 cm/s, then slow as soon as anything is in range.
        forward = CRUISE if tof_cm > SLOW_CM[0] else 8 if tof_cm > SLOW_CM[1] else 5
        return (0, forward, 0, yaw), 'moving'
