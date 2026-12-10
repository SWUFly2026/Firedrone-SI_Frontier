"""Final creep from the fused-approach handoff (~80cm) to a close standoff (default 30cm).

Closer than the calibrated fusion window the person fills/clips the frame, so the
camera mask gate can no longer vouch for the target. This phase is therefore:
  * ToF-driven forward speed, heading held by telemetry (no vision steering),
  * hard-abort on a too-near, invalid or jumping range (no blind retreat),
  * entered only after the fused approach AND a separate terminal approval.
It is NOT proof the ToF beam hits the face, and the 30cm figure is a sensor
reading to the ToF origin, not a verified body-to-face distance.
"""
from angled_cruise import wrap

MAX_FORWARD = 14      # RC units (~11 cm/s); forward = 0.2 * (range - standoff), so it is only reached when far
MIN_FORWARD = 5     # rc 3-4 does not overcome the Tello deadband (stalled at 46cm)
MAX_YAW = 4
MIN_AIM_YAW = 12      # rc yaw below ~12 barely rotates this drone
MAX_AIM_YAW = 25
OFF_AXIS_FRACTION = .15
ARRIVE_TOLERANCE_CM = 3
ARRIVE_SAMPLES = 3
MAX_VALID_CM = 120
MAX_RANGE_JUMP_CM = 15
VERY_CLOSE_CM = 12          # a reading this short aborts at once; between this and the hard minimum it needs 2
BREACH_SAMPLES = 2          # distinct readings under the hard minimum before aborting (the ToF often glitches)
STALL_SAMPLES = 4           # distinct readings (~1 s) without 2 cm of progress = the creep is below the Tello deadband
STALL_PROGRESS_CM = 2
MAX_BOOST = 5               # extra rc units added while stalled: +2 at the first stall, then +1 (RcLease caps at 12)


def hard_min_cm(standoff_cm):
    return max(15., standoff_cm-10.)


class FinalApproachPolicy:
    """Stateful RC command source; arrival needs distinct consecutive ToF samples."""
    def __init__(self, standoff_cm=30., heading=0.):
        if not 25 <= standoff_cm <= 70:
            raise ValueError('final standoff must be 25..70 cm')
        self.standoff = float(standoff_cm)
        self.heading = heading
        self.hard_min = hard_min_cm(self.standoff)
        self.last = None            # (sequence, cm)
        self.arrival = 0
        self.breaches = 0
        self.breach_seq = None      # sequence of the last short reading that was counted
        self.progress_cm = None     # best range at the last sign of progress
        self.stalled = 0
        self.boost = 0

    def command(self, range_cm, sequence, yaw, vision_err=None):
        """Return ((lr, fb, ud, yaw), arrived). Raises on any unsafe reading."""
        if range_cm is None or not 0 < range_cm <= MAX_VALID_CM:
            raise RuntimeError('final approach: ToF invalid/out of range; stop')
        distinct = self.last is None or sequence != self.last[0]
        if range_cm < self.hard_min:
            # One short reading is often a glitch (a ToF reply of 46 cm was followed by one of 19 cm and
            # then 44 cm again). Hold still for it; only a repeat, or a really short reading, aborts.
            if range_cm < VERY_CLOSE_CM:
                raise RuntimeError(f'final approach: hard standoff breach ({range_cm:.0f}cm)')
            if sequence != self.breach_seq:
                self.breach_seq = sequence
                self.breaches += 1
            if self.breaches >= BREACH_SAMPLES:
                raise RuntimeError(f'final approach: hard standoff breach ({range_cm:.0f}cm)')
            return (0, 0, 0, 0), False       # self.last keeps the last GOOD range for the jump check
        if distinct:
            self.breaches = 0
        if self.last is not None and distinct and abs(range_cm-self.last[1]) > MAX_RANGE_JUMP_CM:
            raise RuntimeError('final approach: ToF jump; target moved or beam changed')
        if distinct:
            self.last = (sequence, range_cm)
        error = wrap(self.heading-yaw)
        steer = max(-MAX_YAW, min(MAX_YAW, round(error*.5)))
        off_axis = False
        if vision_err is not None:      # centered-person steering when visible
            # Flight log: vision_err grew 0.03 -> 0.40 while creeping with yaw <=4 (does nothing
            # on this drone) and the drone slid past the person. Use firm yaw (>=12) and stop
            # advancing while the person is >15% off the image centre.
            if abs(vision_err) > .05:
                steer = (1 if vision_err > 0 else -1)*max(MIN_AIM_YAW, min(MAX_AIM_YAW, round(abs(vision_err)*100)))
            else:
                steer = 0
            error = 0
            off_axis = abs(vision_err) > OFF_AXIS_FRACTION
        if range_cm <= self.standoff+ARRIVE_TOLERANCE_CM:
            if distinct:
                self.arrival += 1
            return (0, 0, 0, 0), self.arrival >= ARRIVE_SAMPLES
        self.arrival = 0
        if distinct:
            if self.progress_cm is None or range_cm <= self.progress_cm - STALL_PROGRESS_CM:
                self.progress_cm, self.stalled, self.boost = range_cm, 0, 0
            else:
                self.stalled += 1
                if self.stalled >= STALL_SAMPLES:
                    self.boost, self.stalled = min(MAX_BOOST, self.boost+(2 if self.boost == 0 else 1)), 0
        forward = max(MIN_FORWARD, min(MAX_FORWARD, round((range_cm-self.standoff)*.2)))
        if forward:
            # Stalled below the deadband: push a little harder, but gently when the target is close.
            forward += min(self.boost, MAX_BOOST if range_cm-self.standoff >= 8 else 1)
        if abs(error) > 8 or off_axis:
            forward = 0
        return (0, forward, 0, steer), False
