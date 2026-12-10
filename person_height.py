"""Vertical aiming at a person: climb or descend so the camera looks at the chest.

The camera looks roughly level, so the chest line of the person must be at the image centre. Where the chest
is in the image depends on how far the person is: it lies CHEST_BELOW_HEAD_CM under the top of the head, which
is f*CHEST_BELOW_HEAD_CM/distance pixels at distance `distance`. A person close to the drone fills and overflows
the frame (feet cut off), so a fixed fraction of the box height is wrong there (it made the drone climb in a
real flight). The distance comes from the forward ToF when it reads, otherwise from the box width.

The command is an RC up/down speed (+ = up) for the approach loops.
"""
import math

HFOV_DEG = 66.
CHEST_BELOW_HEAD_CM = 35.     # top of the head to the chest centre
SHOULDER_BOX_CM = 55.         # width of a person's box (shoulders and arms) for the distance estimate
MAX_TOF_CM = 250.             # a ToF reading above this is not the person
DEADBAND = .06                # fraction of the image height (about 3 degrees)
GAIN = 80.                    # RC units per unit of image-height error
DOWN_TAPER_PER_CM = .5        # near the floor limit the descent slows: units <= (height - MIN_HEIGHT_CM) * this
MAX_UP_UNITS = 30             # measured: vertical RC moves this drone at only ~0.3 cm/s per unit (9-12 units = 1-3 cm/s)
MAX_DOWN_UNITS = 35           # the RC lease allows 35; forward motion is frozen while the height is corrected
MIN_UNITS = 12                # RC vertical units below about 10 do not move the drone at all (measured: h stayed put at -5/-6)
CAMERA_PITCH_DOWN_DEG = 7.    # the camera looks slightly down: something at the camera's own height appears ABOVE
                              # the image centre. Estimated from one logged flight (feet and head both ~90 px high).
HEAD_CUT_ERROR = -.1          # the head is out of the top of the view: climb gently
MIN_HEIGHT_CM, MAX_HEIGHT_CM = 70, 170


def focal_px(image_width):
    return (image_width/2)/math.tan(math.radians(HFOV_DEG/2))


def person_distance_cm(box, image_width, tof_cm=None):
    """ToF when it is a plausible reading, else the shoulder-width estimate; None if neither works."""
    if tof_cm is not None and math.isfinite(tof_cm) and 20 <= tof_cm <= MAX_TOF_CM:
        return tof_cm
    width = box[2]-box[0]
    return focal_px(image_width)*SHOULDER_BOX_CM/width if width > 0 else None


def aim_error(box, image_height, image_width, tof_cm=None):
    """Chest-line error as a fraction of the image height (negative = chest above the centre = go up).

    None when the box carries no usable vertical information."""
    top, bottom = box[1], box[3]
    if bottom <= top or image_height <= 0:
        return None
    if top <= 2:
        return HEAD_CUT_ERROR
    distance = person_distance_cm(box, image_width, tof_cm)
    if distance is None:
        return None
    chest = top+focal_px(image_width)*CHEST_BELOW_HEAD_CM/distance
    # A chest at the camera's height sits on the horizon line, which is above the centre by the camera tilt.
    horizon = image_height/2-focal_px(image_width)*math.tan(math.radians(CAMERA_PITCH_DOWN_DEG))
    return max(-.5, min(.5, (chest-horizon)/image_height))


def ud_command(box, image_height, image_width, height_cm=None, tof_cm=None):
    """RC up/down units (+ = up) for one person box; 0 inside the deadband or at the height limits."""
    error = aim_error(box, image_height, image_width, tof_cm)
    if error is None or abs(error) <= DEADBAND:
        return 0
    wanted = max(MIN_UNITS, int(round(abs(error)*GAIN)))
    if error < 0:
        units = min(MAX_UP_UNITS, wanted)
    else:
        limit = MAX_DOWN_UNITS
        if height_cm is not None:
            limit = min(limit, max(MIN_UNITS, int((height_cm-MIN_HEIGHT_CM)*DOWN_TAPER_PER_CM)))
        units = -min(limit, wanted)
    if height_cm is not None:
        if units > 0 and height_cm >= MAX_HEIGHT_CM:
            return 0
        if units < 0 and height_cm <= MIN_HEIGHT_CM:
            return 0
    return units


PERSON_HEIGHT_CM = 170.


def box_distance_cm(box, image_shape):
    """Distance to a person from the box alone (about +-40 %: a seated person looks farther than they are).

    Whole body visible: height based. Head or feet cut off, or both: width based (shoulder width). A standing
    person already fills the frame from about 1.4 m away, so 'head and feet both cut' says nothing about the
    distance; reporting 0 there froze the approach for 75 s in a real flight (box height 720, width 290 = 140 cm)."""
    height, width = image_shape[:2]
    top, bottom = box[1], box[3]
    top_cut, bottom_cut = top <= 2, bottom >= height-2
    f = focal_px(width)
    if not top_cut and not bottom_cut and bottom > top:
        return f*PERSON_HEIGHT_CM/(bottom-top)
    span = box[2]-box[0]
    return f*SHOULDER_BOX_CM/span if span > 0 else 0.


HEAD_TO_TARGET_CM = 40.        # the camera goes this far below the top of the head (upper chest)
HEIGHT_DEADBAND_CM = 8.
CLIMB_ABOVE_START_CM = 10.     # never climb more than this above the height at which the person was first seen


def horizon_row(image_height, image_width):
    """Image row of the camera's own height line (above the centre by the camera tilt)."""
    return image_height/2-focal_px(image_width)*math.tan(math.radians(CAMERA_PITCH_DOWN_DEG))


def target_height_cm(box, image_shape, height_cm, tof_cm=None):
    """Absolute drone height (cm, as the telemetry 'h' reports it) at which the camera is at the person's upper
    chest, or None when the box has no usable top.

    The top of the head is `distance * (horizon_row - top) / f` above the camera; the target is HEAD_TO_TARGET_CM
    below that. Distance from the forward ToF or, failing that, from the box width."""
    image_height, image_width = image_shape[:2]
    top = box[1]
    if height_cm is None or top <= 2:
        return None
    distance = person_distance_cm(box, image_width, tof_cm)
    if distance is None:
        return None
    head_above_camera = distance*(horizon_row(image_height, image_width)-top)/focal_px(image_width)
    return height_cm+head_above_camera-HEAD_TO_TARGET_CM


def ud_for_target(target_cm, height_cm, ceiling_cm=None):
    """RC up/down units (+ = up) toward a target height; 0 inside the deadband. Limits: MIN/MAX_HEIGHT_CM and the
    ceiling; vertical units under MIN_UNITS do nothing on this drone, so a move is at least that fast."""
    target = max(MIN_HEIGHT_CM, min(MAX_HEIGHT_CM if ceiling_cm is None else min(MAX_HEIGHT_CM, ceiling_cm), target_cm))
    error = target-height_cm
    if abs(error) <= HEIGHT_DEADBAND_CM:
        return 0
    wanted = max(MIN_UNITS, int(round(abs(error)*1.5)))
    if error > 0:
        return min(MAX_UP_UNITS, wanted)
    limit = min(MAX_DOWN_UNITS, max(MIN_UNITS, int((height_cm-MIN_HEIGHT_CM)*DOWN_TAPER_PER_CM)))
    return -min(limit, wanted)
