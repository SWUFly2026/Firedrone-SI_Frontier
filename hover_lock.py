"""Hold the drone's sideways position while it hovers, using the forward camera.

The Tello drifts sideways on its own when its downward positioning is poor (glossy floor, dim room).
While the drone waits (an operator approval, a depth computation) the image of a still scene must not
move. The shift of the image since the lock started, minus the part the IMU says was a turn, is a sideways
translation, and a small RC lateral command pushes it back toward zero.

A drift toward or away from the scene changes the image SCALE (log-polar phase correlation), and a small
forward/back RC command pushes it back. This is how a drone that creeps backwards while it waits is held.

Limits (all deliberate): lateral RC units <= 5 (about 4 cm/s), forward/back <= 4, at most 40 cm of estimated
correction per hold and axis, a low-confidence or huge shift gives up and the drone simply hovers as before.
The correction needs no distance: it only drives the image shift and scale change to zero.
"""
import math
import threading
import time

import cv2
import numpy as np

from fusion_control import RcLease

PIXELS_PER_DEGREE = 960/66.        # image px per degree of turn (HFOV 66 deg at 960 px)
DEADBAND_PX = 12.                  # about 2 cm at a few metres of scene depth
GAIN_PX_PER_UNIT = 8.
MAX_UNITS = 5
MAX_FB_UNITS = 3
SCALE_DEADBAND = .04            # about 3 cm at 1.5 m of scene depth
SCALE_GAIN = 64.                # RC units per unit of (1 - scale)
MAX_SCALE_ERROR = .3
MAX_TRAVEL_CM = 40.
MAX_SHIFT_PX = 250.
MIN_RESPONSE = .10
UNIT_CM_S = .83
QUIET_AFTER_S = .5
CONFIRM_FRAMES = 3       # a correction needs this many fresh frames in a row asking for the same direction


def wrap(angle):
    return (angle+180.) % 360.-180.


def image_shift_px(anchor_gray, gray):
    """(dx, response): how far the content of `gray` moved right (+) relative to `anchor_gray`."""
    window = cv2.createHanningWindow((anchor_gray.shape[1], anchor_gray.shape[0]), cv2.CV_32F)
    # phaseCorrelate multiplies its inputs by the window IN PLACE: pass copies or the anchor fades every frame.
    (dx, _), response = cv2.phaseCorrelate(anchor_gray.copy(), gray.copy(), window)
    return dx, response


def image_scale(anchor_gray, gray):
    """(scale, response): how much bigger the content of `gray` is than that of `anchor_gray` (>1 = nearer)."""
    height, width = anchor_gray.shape
    centre = (width/2, height/2)
    radius = min(centre)
    flags = cv2.WARP_POLAR_LOG | cv2.INTER_LINEAR
    a = cv2.warpPolar(anchor_gray, (width, height), centre, radius, flags)
    b = cv2.warpPolar(gray, (width, height), centre, radius, flags)
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    (dx, _), response = cv2.phaseCorrelate(a.copy(), b.copy(), window)
    return math.exp(dx*math.log(radius)/width), response


def forward_command(scale):
    """RC forward units for a scale change. Content that got SMALLER (scale < 1) means the drone drifted BACK, so
    the command is positive (forward)."""
    error = 1.-scale
    if abs(error) <= SCALE_DEADBAND:
        return 0
    if error < 0:
        return 0        # never push BACKWARD on a guess: there is no rear sensor, and the scene may simply have changed
    return int(max(-MAX_FB_UNITS, min(MAX_FB_UNITS, round(error*SCALE_GAIN))))


def lateral_command(residual_px):
    """RC left/right units for a sideways shift residual. Content that moved LEFT (negative) means the
    drone drifted RIGHT, so the command is negative (left) too."""
    if abs(residual_px) <= DEADBAND_PX:
        return 0
    return int(max(-MAX_UNITS, min(MAX_UNITS, round(residual_px/GAIN_PX_PER_UNIT))))


def turn_shift_px(delta_yaw_deg, width=960):
    """Image shift a turn of delta_yaw_deg (clockwise +) alone produces: turning right moves content left."""
    return -delta_yaw_deg*width/66.


class HoverLock:
    def __init__(self, send_rc, external_stop, frames, imu_yaw, log=None, max_age=.3, mask=None):
        self.frames, self.imu_yaw, self.log, self.max_age = frames, imu_yaw, log or (lambda *a, **k: None), max_age
        self.mask = mask         # callable -> person boxes to blank out: a moving person is not a drifting drone
        self.lease = RcLease(send_rc, external_stop)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.travel_cm = 0.
        self.travel_fb_cm = 0.
        self.max_scale_error = 0.
        self.max_residual = 0.
        self.gave_up = None
        self.started = None
        self.votes = {'lr': [], 'fb': []}

    def __enter__(self):
        self.started = time.monotonic()
        self.lease.start()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=1)
        try:
            self.lease.update((0, 0, 0, 0), time.monotonic())
        finally:
            self.lease.close()
        time.sleep(QUIET_AFTER_S)      # let the drone leave RC mode before an SDK move follows
        self.log('hover_lock_done', seconds=round(time.monotonic()-self.started, 1),
                 estimated_correction_cm=round(self.travel_cm, 1), max_shift_px=round(self.max_residual),
                 estimated_forward_correction_cm=round(self.travel_fb_cm, 1),
                 max_scale_error=round(self.max_scale_error, 3),
                 gave_up=self.gave_up, rc_error=self.lease.error)
        return False

    def prepare(self, frame):
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        scale = 320./gray.shape[1]
        small = np.float32(cv2.resize(gray, (320, int(gray.shape[0]*scale))))
        if self.mask is not None:
            fill = float(np.median(small))
            for x1, y1, x2, y2 in (self.mask() or ()):
                pad = .1*max(x2-x1, y2-y1)             # the person moves a little within one frame
                small[max(0, int((y1-pad)*scale)):int((y2+pad)*scale)+1,
                      max(0, int((x1-pad)*scale)):int((x2+pad)*scale)+1] = fill
        return small, 1/scale

    def confirmed(self, axis, value):
        """`value` only once the last CONFIRM_FRAMES frames all asked for the same non-zero direction."""
        votes = self.votes[axis]
        votes.append((value > 0)-(value < 0))
        del votes[:-CONFIRM_FRAMES]
        if value and len(votes) == CONFIRM_FRAMES and all(v == votes[-1] for v in votes):
            return value
        return 0

    def run(self):
        anchor = None
        last_seq, last_t, command, fb = -1, time.monotonic(), 0, 0
        last_fresh = last_t
        try:
            while not self.stop.is_set():
                now = time.monotonic()
                self.travel_cm += command*UNIT_CM_S*(now-last_t)
                self.travel_fb_cm += fb*UNIT_CM_S*(now-last_t)
                last_t = now
                frame = self.frames.get()
                if (frame is not None and frame.sequence != last_seq and now-frame.decoded_at <= self.max_age
                        and self.gave_up is None):
                    last_seq = frame.sequence
                    last_fresh = now
                    gray, up = self.prepare(frame)
                    yaw = self.imu_yaw()
                    if anchor is None:
                        anchor = (gray, yaw)
                    else:
                        dx, response = image_shift_px(anchor[0], gray)
                        residual = dx*up-turn_shift_px(wrap(yaw-anchor[1]), frame.image.shape[1])
                        self.max_residual = max(self.max_residual, abs(residual))
                        # A sideways shift also looks like a scale change about the image centre: remove it first.
                        scale, scale_response = image_scale(anchor[0], np.roll(gray, -int(round(dx)), axis=1))
                        if scale_response >= MIN_RESPONSE and abs(math.log(scale)) <= MAX_SCALE_ERROR:
                            self.max_scale_error = max(self.max_scale_error, abs(1.-scale))
                            fb = self.confirmed('fb', forward_command(scale) if abs(self.travel_fb_cm) <= MAX_TRAVEL_CM else 0)
                        else:
                            fb = self.confirmed('fb', 0)
                        if response < MIN_RESPONSE:
                            command = 0
                        elif abs(residual) > MAX_SHIFT_PX or abs(self.travel_cm) > MAX_TRAVEL_CM:
                            self.gave_up = 'shift_too_large' if abs(residual) > MAX_SHIFT_PX else 'correction_budget'
                            command = 0
                        else:
                            command = self.confirmed('lr', lateral_command(residual))
                if self.gave_up is not None or now-last_fresh > .4:
                    command = fb = 0           # no fresh look for .4 s: stop pushing
                self.lease.update((command, fb, 0, 0), now+.12)
                self.stop.wait(.03)
        except Exception as exc:
            self.gave_up = 'error: '+repr(exc)
            self.lease.update((0, 0, 0, 0), time.monotonic())
