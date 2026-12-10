"""No-hardware primitives for timestamped perception and commanded-path replay."""
from dataclasses import dataclass
from collections import deque
import threading
import math


class Latest:
    """Single slot: slow consumers never accumulate a queue."""
    def __init__(self):
        self.lock = threading.Lock()
        self.value = None

    def put(self, value):
        with self.lock:
            self.value = value

    def get(self):
        with self.lock:
            return self.value


@dataclass(frozen=True)
class Frame:
    sequence: int
    decoded_at: float
    image: object


@dataclass(frozen=True)
class Detection:
    frame: Frame
    finished_at: float
    inference_ms: float
    people: tuple
    opening: object
    # Scene-model fields (fusion/return stage); keep their positions stable.
    obstacles: tuple = ()
    regions: tuple = ()
    aperture: object = None
    # Corridor door-entry fields; pass these by keyword.
    openings: tuple = ()
    door_diagnostics: tuple = ()

    def usable(self, now, after, max_age):
        return self.frame.decoded_at > after and 0 <= now - self.frame.decoded_at <= max_age


def centered(box, width, tolerance=.10):
    return abs((box[0] + box[2]) / (2 * width) - .5) <= tolerance


def door_alignment(box, width):
    """Image-only alignment; a clipped aperture may give direction, not center.

    A 10-15% dead band prevents a fixed 20cm correction for a small error.
    Neither the dead band nor clipping authorizes entry.
    """
    if width <= 0 or box[2] <= box[0]:
        return 'invalid'
    left_clipped, right_clipped = box[0] <= 2, box[2] >= width - 2
    if left_clipped or right_clipped:
        # Permit a visible interval crossing the image center. The interval
        # midpoint must still be at least 15% off-center; this estimates only
        # correction direction, never an entry-ready full aperture center.
        if left_clipped and not right_clipped and box[2] <= .70 * width:
            return 'left'
        if right_clipped and not left_clipped and box[0] >= .30 * width:
            return 'right'
        return 'clipped'
    error = (box[0] + box[2]) / (2 * width) - .5
    if abs(error) <= .10:
        return 'centered'
    if abs(error) <= .15:
        return 'small_error'
    return 'right' if error > 0 else 'left'


def same_box(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, right-left) * max(0, bottom-top)
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return area > 0 and overlap / area >= .3


def central_doors(candidates, width):
    """Current-frame candidates nearest the optical image center, no identity match.

    Keep near-ties (2 pixels) ambiguous rather than choosing by confidence.
    """
    if not candidates:
        return []
    offset = lambda door: abs((door[1][0] + door[1][2]) / 2 - width / 2)
    best = min(map(offset, candidates))
    return [door for door in candidates if offset(door) <= best + 2]


def door_matches_after_shift(reference, candidate, width, height, lateral_direction):
    """Bounded image-geometry hypothesis after a known lateral translation.

    This is not an identity or free-space guarantee; multiple plausible doors
    must be rejected by the caller. Positive direction means moved right.
    """
    a, b = reference[1], candidate[1]
    aw, ah = a[2]-a[0], a[3]-a[1]
    bw, bh = b[2]-b[0], b[3]-b[1]
    if min(aw, ah, bw, bh, width, height) <= 0 or lateral_direction not in (-1, 1):
        return False
    dx = (b[0]+b[2]-a[0]-a[2])/2
    dy = (b[1]+b[3]-a[1]-a[3])/2
    return (candidate[2] == reference[2]
            and abs(dx) <= .4*width
            and -lateral_direction*dx >= -.03*width
            and abs(dy) <= .12*height
            and .5 <= bw/aw <= 2.0 and .7 <= bh/ah <= 1.4
            and max(0, min(a[3], b[3])-max(a[1], b[1])) >= .6*min(ah, bh))


def clearance_ok(distance, step, margin=100):
    return distance is not None and math.isfinite(distance) and distance >= step + margin


def inverse_route(actions):
    """Reverse completed commands, not a sum of distances after arbitrary yaw.

    Reverse translations face the return direction and move FORWARD so the
    front sensor is relevant. Coordinates remain command estimates, not SLAM.
    """
    result = []
    for kind, value in reversed(actions):
        if kind == 'yaw':
            result.append(('yaw', -value))
        elif kind == 'forward':
            result.extend([('yaw', 90), ('yaw', 90), ('forward', value),
                           ('yaw', -90), ('yaw', -90)])
        elif kind == 'rc':
            bearing, distance = value
            # Return while facing the travel direction. rc45 records motion
            # -45 degrees from the nose: its reverse bearing is +135 degrees.
            turn = bearing + 180
            if not 0 <= turn <= 180:
                raise ValueError('unsupported RC route bearing')
            turns = [90, turn-90] if turn > 90 else [turn]
            result.extend(('yaw', a) for a in turns if a)
            result.append(('rc_forward', distance))
            result.extend(('yaw', -a) for a in reversed(turns) if a)
        else:
            raise ValueError('Unsupported route action: ' + kind)
    return result


def verified_path(graph, start, goal, blocked=()):
    """Only caller-verified graph edges; unknown cells never become detours."""
    blocked = {frozenset(e) for e in blocked}
    queue = deque([(start, [start])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if node == goal:
            return path
        for nxt in graph.get(node, ()):
            if nxt not in seen and frozenset((node, nxt)) not in blocked:
                seen.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None
