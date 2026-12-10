"""How far to fly after the door is centred, from the doorway's apparent width.

Pinhole model: distance = f * real_width / pixel_width, with f from the camera's horizontal field of view.
The result is an estimate from the detector box (no depth network is needed for it) and is only used to
choose the single entry command; passage is still not verified.
"""
import math

HFOV_DEG = 66.
DOOR_WIDTH_CM = 90.
MARGIN_CM = 70.            # past the door plane, enough to be clearly inside before the room survey
MIN_ENTRY_CM, MAX_ENTRY_CM = 100, 200


def door_distance_cm(box, image_width, door_width_cm=DOOR_WIDTH_CM, hfov_deg=HFOV_DEG):
    """Distance to the doorway plane in cm, or None when the box is clipped by the image edge."""
    x1, _, x2, _ = box
    pixels = x2-x1
    if pixels <= 0 or x1 <= 2 or x2 >= image_width-2:
        return None
    focal = (image_width/2)/math.tan(math.radians(hfov_deg/2))
    return focal*door_width_cm/pixels


def plan_entry_cm(box, image_width, fallback_cm=MAX_ENTRY_CM, door_width_cm=DOOR_WIDTH_CM,
                  margin_cm=MARGIN_CM, hfov_deg=HFOV_DEG):
    """(entry_cm, info): a multiple of 10 in 100..200; `fallback_cm` when the distance cannot be estimated."""
    distance = door_distance_cm(box, image_width, door_width_cm, hfov_deg)
    if distance is None:
        return fallback_cm, dict(source='fallback', reason='doorway_clipped_or_invalid', door_distance_cm=None)
    wanted = distance+margin_cm
    entry = int(round(min(MAX_ENTRY_CM, max(MIN_ENTRY_CM, wanted))/10.0)*10)
    return entry, dict(source='door_width', door_distance_cm=round(distance), door_width_cm=door_width_cm,
                       margin_cm=margin_cm, unclamped_cm=round(wanted))
