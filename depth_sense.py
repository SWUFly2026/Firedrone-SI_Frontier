"""Monocular depth (Depth Anything V2 Small) as a spatial aid while the drone hovers.

The model returns RELATIVE inverse depth: bigger = nearer, with an unknown scale and offset per image.
Nothing here is a distance in centimetres; the forward ToF stays the only range sensor. What the map is
good for is the layout of one frame: which columns are near (door frame, wall) and which are far (the
room or corridor behind an opening).

On this 4-core CPU one frame takes about 1 s at 266 px input height, so it is meant for a stationary
moment (a door search, a blocked path), never for the control loop.

Weights: `python download_depth_model.py` (Apache-2.0 Small model, ~100 MB, kept out of git).
"""
from dataclasses import dataclass
from pathlib import Path
import os
import threading
import time

import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / 'models' / 'depth_anything_v2_small'
INPUT_HEIGHT = 266            # multiple of 14; 518 = 4 s, 392 = 2 s, 266 = 1 s on this laptop

# Opening search on the per-frame normalised map (0 = farthest 5%, 1 = nearest 5%).
BAND_TOP, BAND_BOTTOM = .20, .80   # rows used: skips the ceiling and the (always near) floor
FAR_LEVEL = .40                    # a column this far or farther can be the inside of an opening
MIN_WIDTH, MAX_WIDTH = .12, .85    # opening width as a fraction of the frame
MIN_CONTRAST = .30                 # flank level minus opening level
FLANK = .06                        # width of the flank strips, fraction of the frame


@dataclass(frozen=True)
class DepthMap:
    sequence: object
    inverse: np.ndarray            # HxW float32 in 0..1, 1 = nearest in this frame
    inference_ms: float
    finished_at: float = 0.        # time.monotonic() when it was computed


@dataclass(frozen=True)
class Opening:
    x1: int
    x2: int
    confidence: float              # flank-to-opening contrast, 0..1
    clipped_left: bool
    clipped_right: bool


class DepthSense:
    """Lazy loader around the Hugging Face model; `estimate` is safe to call from any one thread."""

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, input_height=INPUT_HEIGHT, threads=None):
        self.model_dir = Path(model_dir)
        self.input_height = int(input_height)
        # Leave one core to the video decoder and the detector: with all cores busy for 1.3 s per depth frame the
        # detector's results went stale (the exit confirmation kept resetting).
        self.threads = threads if threads is not None else max(1, (os.cpu_count() or 4)-1)
        self.error = None
        self._model = self._processor = None
        self._lock = threading.Lock()
        self._cache = (None, None)

    @property
    def available(self):
        weights = self.model_dir / 'model.safetensors'
        # A Git LFS pointer file is a few hundred bytes: the real weights are ~99 MB.
        return self.error is None and weights.is_file() and weights.stat().st_size > 10_000_000

    @property
    def last(self):
        """The most recently computed DepthMap (None before the first one); never triggers inference."""
        return self._cache[1]

    def load(self):
        """Load the weights and warm up once, so the first in-flight call is not a 4 s stall."""
        with self._lock:
            if self._model is not None:
                return self
            try:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation
                self._processor = AutoImageProcessor.from_pretrained(str(self.model_dir))
                self._model = AutoModelForDepthEstimation.from_pretrained(str(self.model_dir)).eval()
            except Exception as exc:      # missing weights/package: the mission just runs without depth
                self.error = repr(exc)
                raise
        self.estimate(np.full((240, 320, 3), 127, np.uint8))
        return self

    def estimate(self, image_bgr, sequence=None):
        """DepthMap for one BGR frame (cached by sequence number)."""
        if sequence is not None and self._cache[0] == sequence:
            return self._cache[1]
        if self._model is None:
            self.load()
        import cv2
        import torch
        height, width = image_bgr.shape[:2]
        size = {'height': self.input_height, 'width': max(14, int(self.input_height*width/height)//14*14)}
        started = time.perf_counter()
        previous = torch.get_num_threads()
        try:
            if self.threads:
                torch.set_num_threads(self.threads)
            inputs = self._processor(images=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), return_tensors='pt',
                                     size=size, do_resize=True, keep_aspect_ratio=False, ensure_multiple_of=14)
            with torch.no_grad():
                raw = self._model(**inputs).predicted_depth[0].numpy()
        finally:
            torch.set_num_threads(previous)
        result = DepthMap(sequence, normalise(cv2.resize(raw, (width, height))), (time.perf_counter()-started)*1000,
                          time.monotonic())
        self._cache = (sequence, result)
        return result


def normalise(depth):
    """Per-frame 0..1 (5th..95th percentile); the model's scale and offset are arbitrary."""
    low, high = np.percentile(depth, (5, 95))
    return np.clip((depth-low)/max(high-low, 1e-6), 0, 1).astype(np.float32)


def column_profile(inverse, top=BAND_TOP, bottom=BAND_BOTTOM, smooth=.02):
    """Median nearness of every image column inside the horizontal band, lightly smoothed."""
    height, width = inverse.shape
    profile = np.median(inverse[int(top*height):max(int(bottom*height), int(top*height)+1)], axis=0)
    window = max(1, int(smooth*width))
    if window > 1:
        profile = np.convolve(np.pad(profile, window//2, mode='edge'), np.ones(window)/window, mode='valid')[:width]
    return profile


def find_openings(profile, far=FAR_LEVEL, min_width=MIN_WIDTH, max_width=MAX_WIDTH, min_contrast=MIN_CONTRAST,
                  flank=FLANK):
    """Runs of far columns with nearer columns beside them: the look of an opening in a wall.

    A run that touches the image edge is returned as clipped; a run with no near neighbour on either
    side (the whole view is far) is not an opening."""
    width = len(profile)
    is_far = profile < far
    runs, start = [], None
    for x in range(width+1):
        inside = x < width and is_far[x]
        if inside and start is None:
            start = x
        elif not inside and start is not None:
            runs.append([start, x-1])
            start = None
    merged = []                                   # close one-pixel gaps (a door handle, a thin pole)
    for run in runs:
        if merged and run[0]-merged[-1][1] <= max(2, int(.02*width)):
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    strip = max(2, int(flank*width))
    found = []
    for a, b in merged:
        fraction = (b-a+1)/width
        if not min_width <= fraction <= max_width:
            continue
        level = float(np.mean(profile[a:b+1]))
        flanks = []
        if a > int(.02*width):
            flanks.append(float(np.mean(profile[max(0, a-strip):a])))
        if b < width-1-int(.02*width):
            flanks.append(float(np.mean(profile[b+1:b+1+strip])))
        if not flanks:
            continue
        contrast = min(flanks)-level
        if contrast >= min_contrast:
            found.append(Opening(a, b, round(min(1., contrast), 3), a <= int(.02*width), b >= width-1-int(.02*width)))
    return sorted(found, key=lambda o: -o.confidence)


def opening_box(opening, shape):
    """(x1, y1, x2, y2) in the detector's pixel convention, spanning the rows the search used."""
    height = shape[0]
    return (int(opening.x1), int(BAND_TOP*height), int(opening.x2), int(BAND_BOTTOM*height))


def clearance_by_azimuth(inverse, hfov_deg=66., bins=9):
    """[(azimuth_deg, nearness 0..1)] left to right across the field of view (negative = left).

    Nearness is the 80th percentile of the rows in front of the drone, so a single near object in a
    bin makes the bin count as near. Relative values only."""
    height, width = inverse.shape
    rows = inverse[int(.35*height):int(.80*height)]
    edges = np.linspace(0, width, bins+1).astype(int)
    out = []
    for i in range(bins):
        centre = (edges[i]+edges[i+1])/2/width-.5
        out.append((round(centre*hfov_deg, 1), round(float(np.percentile(rows[:, edges[i]:edges[i+1]], 80)), 3)))
    return out


def free_heading(clearance, toward=None, max_nearness=.45):
    """Azimuth of the most open bin (nearest to `toward` degrees when given), or None if all are near."""
    open_bins = [(azimuth, nearness) for azimuth, nearness in clearance if nearness <= max_nearness]
    if not open_bins:
        return None
    if toward is None:
        return min(open_bins, key=lambda b: b[1])[0]
    return min(open_bins, key=lambda b: (abs(b[0]-toward), b[1]))[0]


SQUARE_TOLERANCE = .08    # relative nearness difference between the walls left and right of a doorway


def flank_asymmetry(inverse, box, strip=.08, top=.30, bottom=.80):
    """Right-minus-left nearness of the wall beside a doorway box, relative units (0 = seen face-on).

    Positive: the right side is nearer, so the camera points left of the wall normal and should turn
    right (clockwise). None when a strip would leave the image."""
    height, width = inverse.shape
    size = max(2, int(strip*width))
    x1, x2 = int(box[0]), int(box[2])
    gap = max(2, int(.01*width))
    if x1-gap-size < 0 or x2+gap+size > width:
        return None
    rows = inverse[int(top*height):int(bottom*height)]
    left = float(np.median(rows[:, x1-gap-size:x1-gap]))
    right = float(np.median(rows[:, x2+gap:x2+gap+size]))
    return right-left


def render(dmap, size=(480, 360)):
    """Colour picture of a depth map (bright = near) with the openings the search finds, for the video window."""
    import cv2
    image = cv2.applyColorMap((dmap.inverse*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    for opening in find_openings(column_profile(dmap.inverse)):
        x1, y1, x2, y2 = opening_box(opening, dmap.inverse.shape)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
    return cv2.resize(image, size)


def entry_features(inverse):
    """Numbers describing one view for the entry log (relative units, nothing here controls the drone).

    left_edge/right_edge: nearness of the outer 12 % columns (door frame or wall passing out of view);
    centre: middle third; far_fraction: share of columns that look far; profile: 32-bin column nearness."""
    profile = column_profile(inverse)
    width = len(profile)
    edge = max(1, int(.12*width))
    bins = np.array_split(profile, 32)
    return dict(left_edge=round(float(profile[:edge].mean()), 3), right_edge=round(float(profile[-edge:].mean()), 3),
                centre=round(float(profile[width//3:2*width//3].mean()), 3),
                far_fraction=round(float((profile < FAR_LEVEL).mean()), 3),
                openings=[dict(x1=o.x1, x2=o.x2, confidence=o.confidence, clipped=o.clipped_left or o.clipped_right)
                          for o in find_openings(profile)],
                profile=[round(float(b.mean()), 2) for b in bins],
                clearance=clearance_by_azimuth(inverse))


def wall_contrast(features):
    """Nearness of the LESS near outer column strip minus the centre: large only while walls frame the
    doorway on BOTH sides. A single near object (a column, the wall beside a door) keeps one edge near for
    the whole entry and must not hide the moment the other wall leaves the view."""
    return min(features['left_edge'], features['right_edge'])-features['centre']


class EntryProgress:
    """Decide from successive hover views when the drone has passed the door plane.

    While the drone approaches, the wall beside the doorway frames the view (high wall_contrast). When it
    passes the plane that wall leaves the field of view and the contrast collapses. The rule: contrast
    peak >= min_peak, then a drop to <= drop * peak. UNVALIDATED heuristic; everything is logged so the
    thresholds can be tuned. The caller only uses it to stop early, never to go farther than its cap."""

    def __init__(self, min_travel=90, margin=60, drop=.6, min_peak=.15):
        self.min_travel, self.margin, self.drop, self.min_peak = min_travel, margin, drop, min_peak
        self.peak = 0.
        self.inside_at = None

    def update(self, moved_cm, features):
        contrast = wall_contrast(features)
        self.peak = max(self.peak, contrast)
        passed = self.peak >= self.min_peak and contrast <= self.drop*self.peak
        if passed and self.inside_at is None and moved_cm >= self.min_travel:
            self.inside_at = moved_cm
        done = self.inside_at is not None and moved_cm >= self.inside_at+self.margin
        return dict(contrast=round(contrast, 3), peak=round(self.peak, 3), passed=passed,
                    inside_at_cm=self.inside_at, done=done)


LANE_HALF_DEG = 10.        # the drone plus propeller guards is about 20 cm wide: +-10 degrees at 60-110 cm
LANE_NEAR = .75


def lane_nearness(clearance, half_deg=LANE_HALF_DEG):
    """Largest nearness among the bins straight ahead (|azimuth| <= half_deg); None without data."""
    values = [n for a, n in (clearance or ()) if abs(a) <= half_deg]
    return max(values) if values else None
