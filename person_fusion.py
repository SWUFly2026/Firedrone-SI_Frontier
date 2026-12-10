"""Fail-closed camera/ToF association, NOT monocular metric depth or SLAM.

Visual range is seeded by ToF and is correlated with it: never average the two
as independent measurements. A segmentation footprint only tests consistency,
not proof that a single-beam range came from a human.
"""
from dataclasses import dataclass
import json
import math
from runtime_core import same_box


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    # Conservative normalized footprint encompassing the beam at ALL 70..120cm
    # distances, including alignment uncertainty. Not a guessed center pixel.
    beam_rect: tuple
    range_error_cm: float
    front_extent_cm: float
    max_speed_cm_s: float
    stopping_distance_cm: float
    transport_latency_s: float
    telemetry_scale_cm_s: float
    evidence: str
    verified: bool = False

    def validate(self):
        if self.verified is not True or not self.evidence.strip():
            raise ValueError('measured calibration/evidence required; template is not flight-ready')
        numbers = (self.width, self.height, *self.beam_rect, self.range_error_cm,
                   self.front_extent_cm, self.max_speed_cm_s,
                   self.stopping_distance_cm, self.transport_latency_s,self.telemetry_scale_cm_s)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in numbers):
            raise ValueError('calibration must contain finite measured numbers')
        if self.width < 100 or self.height < 100 or len(self.beam_rect) != 4:
            raise ValueError('invalid calibrated resolution/footprint')
        x1, y1, x2, y2 = self.beam_rect
        if not 0 < x1 < x2 < 1 or not 0 < y1 < y2 < 1 or min(x2-x1,y2-y1)<.02:
            raise ValueError('footprint must include beam width, not a point')
        if not (0 < self.range_error_cm <= 10 and 0 <= self.front_extent_cm <= 30
                and 0 < self.max_speed_cm_s <= 20 and 0 < self.stopping_distance_cm <= 20
                and 0 < self.transport_latency_s <= .5 and 0 < self.telemetry_scale_cm_s <= 20):
            raise ValueError('calibration outside conservative experiment envelope')
        # 50cm is body/propeller floor, NOT commanded sensor distance.
        reserve = (50+self.front_extent_cm+10+self.range_error_cm+
                   self.stopping_distance_cm+self.max_speed_cm_s*(.5+.05+self.transport_latency_s))
        if reserve > 110:
            raise ValueError('standoff reserve exceeds ToF experiment envelope')
        return self

    @property
    def target_cm(self):
        return max(80., 50+self.front_extent_cm+10+self.range_error_cm+
                   self.stopping_distance_cm+self.max_speed_cm_s*(.5+.05+self.transport_latency_s))


def default_calibration():
    """UNMEASURED conservative placeholder, used only when no file is given.

    Not a measurement: beam_rect, speeds, stopping and latency are guesses, so the
    camera/ToF association and the stopping margin are unverified. Replace with a
    measured fusion_calibration.json as soon as possible.
    """
    return Calibration(960,720,(.4,.4,.6,.6),3.,5.,20.,8.,.3,10.,
                       'UNMEASURED DEFAULT - not a measurement',True).validate()


def load_calibration(path):
    try:
        with open(path, encoding='utf-8') as stream:
            data = json.load(stream)
        return Calibration(**data).validate()
    except (OSError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError('invalid fusion calibration: '+str(exc)) from exc


@dataclass(frozen=True)
class RangeSample:
    sequence: int
    requested_at: float  # Conservative timestamp, NOT reply time.
    received_at: float
    cm: float | None


@dataclass(frozen=True)
class Decision:
    valid: bool
    reason: str
    range_cm: float | None = None
    visual_range_cm: float | None = None  # ToF-seeded consistency estimate ONLY
    yaw_error: float = 0.
    frame_sequence: int = -1
    range_sequence: int = -1


def inside(point, polygon):
    x, y = point
    odd = False
    for a, b in zip(polygon, polygon[1:]+polygon[:1]):
        if (a[1] > y) != (b[1] > y):
            crossing = a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1])
            if x < crossing:
                odd = not odd
    return odd


class PersonFusion:
    def __init__(self, calibration=None):
        self.calibration = calibration.validate() if calibration else None
        self.anchor = None
        self.previous = None
        self.last_range = None

    def assess(self, result, sample, now, after=0):
        def bad(reason):
            return Decision(False, reason)
        if result is None or not result.usable(now,after,.5):
            return bad('image_stale_or_missing')
        if len(result.people) != 1:
            return bad('need_exactly_one_person')
        if sample is None or not 0 <= now-sample.requested_at <= .3:
            return bad('tof_stale_or_missing')
        if not sample.requested_at <= sample.received_at <= now or sample.received_at-sample.requested_at > .25:
            return bad('tof_reply_late')
        if sample.cm is None or not math.isfinite(sample.cm) or not 70 <= sample.cm <= 120:
            return bad('tof_invalid_or_out_of_range')
        if abs(sample.requested_at-result.frame.decoded_at) > .35:
            return bad('camera_tof_time_skew')
        c = self.calibration
        if c is None:
            return bad('calibration_required')
        h,w = result.frame.image.shape[:2]
        if (w,h) != (c.width,c.height):
            return bad('calibration_resolution_mismatch')
        box = tuple(result.people[0])
        if len(box)!=4 or not all(math.isfinite(v) for v in box):
            return bad('invalid_person_box')
        x1,y1,x2,y2=box
        if not (2<x1<x2<w-2 and 2<y1<y2<h-2):
            return bad('person_clipped_or_invalid')
        if self.previous is not None and not same_box(self.previous,box):
            return bad('target_association_lost')
        if result.obstacles:
            return bad('other_surface_detected')
        candidates = [r for r in result.regions if r.label in ('person','people')
                      and tuple(r.box)==box and r.confidence>=.65 and len(r.polygon)>=3]
        if len(candidates)!=1:
            return bad('confident_person_mask_required')
        polygon = list(candidates[0].polygon)
        if not all(len(p)==2 and all(math.isfinite(v) for v in p) for p in polygon):
            return bad('invalid_person_mask')
        bx1,by1,bx2,by2=c.beam_rect
        # Dense footprint test reduces bbox-background false association. Still
        # a 2-D consistency gate, not 3-D proof of collision-free space.
        if not all(inside((w*(bx1+(bx2-bx1)*i/8),h*(by1+(by2-by1)*j/8)),polygon)
                   for i in range(9) for j in range(9)):
            return bad('tof_footprint_not_inside_person_mask')
        if sample.cm < 50+c.front_extent_cm+c.range_error_cm:
            return bad('hard_standoff_breach')
        area=(x2-x1)*(y2-y1)
        aspect=(x2-x1)/(y2-y1)
        if self.anchor is None:
            self.anchor=(area,aspect,sample.cm)
        area0,aspect0,range0=self.anchor
        visual=range0*math.sqrt(area0/area)
        if abs(aspect/aspect0-1)>.15:
            return bad('pose_change_invalidates_visual_scale')
        if abs(visual-sample.cm)>max(12.,sample.cm*.2):
            return bad('visual_tof_disagree')
        if self.last_range and sample.sequence != self.last_range.sequence:
            dt=sample.requested_at-self.last_range.requested_at
            if dt<=0 or abs(sample.cm-self.last_range.cm)>c.max_speed_cm_s*dt+2*c.range_error_cm+3:
                return bad('range_jump_or_moving_target')
        self.previous=box
        self.last_range=sample
        return Decision(True,'consistent_not_independent_depth',sample.cm,visual,
                        (x1+x2)/(2*w)-.5,result.frame.sequence,sample.sequence)


class ApproachPolicy:
    """Stateful small RC commands; confirmation requires distinct image/range pairs."""
    def __init__(self, calibration):
        self.c=calibration.validate()
        self.ready=0
        self.arrival=0
        self.last=(-1,-1)
        self.start_range=None

    def command(self, decision):
        if not decision.valid:
            self.ready=self.arrival=0
            return (0,0,0,0),False
        key=(decision.frame_sequence,decision.range_sequence)
        distinct=key[0]!=self.last[0] and key[1]!=self.last[1]
        if distinct:
            self.last=key
            self.ready+=1
        if self.start_range is None:
            self.start_range=decision.range_cm
        if self.start_range-decision.range_cm>60:
            raise RuntimeError('approach range-reduction budget exceeded')
        aligned=abs(decision.yaw_error)<=.04
        near=decision.range_cm<=self.c.target_cm+3
        if near and aligned:
            if distinct: self.arrival+=1
            return (0,0,0,0),self.arrival>=3
        self.arrival=0
        if self.ready<3:
            return (0,0,0,0),False
        yaw=max(-6,min(6,round(decision.yaw_error*60)))
        forward=max(0,min(12,round((decision.range_cm-self.c.target_cm)*.6)))
        if abs(decision.yaw_error)>.06:
            forward=0
        return (0,forward,0,yaw),False
