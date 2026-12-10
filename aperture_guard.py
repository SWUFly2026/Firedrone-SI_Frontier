"""Image-space doorway proposals, never metric clearance or entry authorization."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Region:
    label: str
    confidence: float
    box: tuple
    polygon: tuple = ()


@dataclass(frozen=True)
class Aperture:
    reason: str
    target: object = None
    candidate: object = None
    # Boundary and target are image coordinates, NOT free-space measurements.
    boundary: tuple = ()
    entry_allowed: bool = False


def normalize_label(label):
    return ' '.join(str(label).lower().replace('_', ' ').split())


def propose_aperture(regions, image_shape, people=(), obstacles=()):
    import cv2
    import numpy as np
    h, w = image_shape[:2]
    if h <= 0 or w <= 0:
        return Aperture('invalid_image')
    # Bounded, low-cost raster. A large clear image patch is still NOT proof
    # of a clear physical volume; glass and undetected objects may remain.
    rw, rh = 160, max(1, round(160*h/w))
    sx, sy = rw/w, rh/h

    def raster(region, require_polygon=False):
        mask = np.zeros((rh, rw), dtype=np.uint8)
        pts = region.polygon
        if len(pts) >= 3 and all(math.isfinite(v) for pt in pts for v in pt):
            arr = np.array([(x*sx,y*sy) for x,y in pts],dtype=np.float32)
            cv2.fillPoly(mask,[np.rint(arr).astype(np.int32)],255)
        elif not require_polygon:
            x1,y1,x2,y2 = region.box
            cv2.rectangle(mask,(round(x1*sx),round(y1*sy)),
                          (round(x2*sx),round(y2*sy)),255,-1)
        return mask

    doorways = [r for r in regions if r.label == 'doorway' and r.confidence >= .5]
    if not doorways:
        return Aperture('door_leaf_not_aperture' if any(r.label=='door' for r in regions)
                        else 'no_doorway')
    blocked = np.zeros((rh,rw),dtype=np.uint8)
    for region in regions:
        if region.label in ('door','window','mirror','people','person'):
            blocked |= raster(region)
    for box in (*people,*obstacles):
        blocked |= raster(Region('obstacle',1.,box))
    blocked = cv2.dilate(blocked,np.ones((3,3),np.uint8))
    proposals = []
    reason = 'doorway_mask_missing'
    for region in doorways:
        mask = raster(region,require_polygon=True)
        if not mask.any():
            continue
        # Reject clipped masks: incomplete visible boundaries cannot supply
        # even an image-space target. This is deliberately conservative.
        if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
            reason = 'doorway_boundary_clipped'
            continue
        mask[blocked > 0] = 0
        distances = cv2.distanceTransform(mask,cv2.DIST_L2,3)
        _,radius,_,location = cv2.minMaxLoc(distances)
        if radius < 4:
            reason = 'aperture_occluded_or_too_small_in_image'
            continue
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        containing = [c for c in contours if cv2.pointPolygonTest(c,location,False)>=0]
        if not containing:
            continue
        contour = max(containing,key=cv2.contourArea)
        boundary = tuple((round(float(p[0][0])/sx),round(float(p[0][1])/sy)) for p in contour)
        target = (round(location[0]/sx),round(location[1]/sy))
        proposals.append((radius,region.confidence,Aperture('metric_clearance_unverified',
                         target,region,boundary)))
    return max(proposals,key=lambda p:(p[0],p[1]))[2] if proposals else Aperture(reason)


def assess_entry(result, now, after, max_age=.5):
    if result is None or not result.usable(now,after,max_age):
        return Aperture('stale_or_pre_motion_frame')
    proposal = result.aperture
    if proposal is None:
        return Aperture('no_aperture_evidence')
    # No metric width/depth estimator has been validated in this project.
    # Neither operator Enter, a mask, nor one ToF beam can override this.
    return Aperture(proposal.reason,proposal.target,proposal.candidate,proposal.boundary)
