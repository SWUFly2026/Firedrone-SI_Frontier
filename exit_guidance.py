"""Stationary exit search adapted from feature/premain1 at 1c6739b.

DoorEntryMixin.confirm_door_alignment and MissionRuntime.refine_exit_door
distinguish uncertain perception from sensor/command failures. Keep that boundary
with this branch's single scene model and its existing operator approvals.
"""
import math
import time

from angled_cruise import wrap
from aperture_guard import normalize_label
from far_approach import HFOV_DEG, hazard_from
from runtime_core import central_doors, same_box
import depth_sense


MAX_EXIT_SEARCH_ATTEMPTS = 5
MAX_EXIT_CORRECTIONS = 5
EXIT_CENTER_TOLERANCE = .08
EXIT_DEPTH_CACHE_S = 3.     # depth openings are reused this long while the heading stays within 2 degrees


class ExitDoorSearchUncertain(RuntimeError):
    """Only perception uncertainty can start another stationary door search."""


class ExitObservationNear(RuntimeError):
    """A valid forward ToF reading under 60 cm while aligning to the exit."""


class ExitObservationStale(RuntimeError):
    """The frame is too old after the ToF query: wait for a fresh one, nothing is unsafe."""


def exit_candidates(result, include_closed=False):
    """Keep validated openings; a door leaf can focus a search, never a crossing."""
    candidates = {}
    openings = result.openings or ((result.opening,) if result.opening else ())
    for confidence, box, label in openings:
        if normalize_label(label) in ('doorway', 'open doorway'):
            candidates[tuple(box)] = (confidence, tuple(box), 'doorway')
    for region in result.regions:
        label = normalize_label(region.label)
        if region.confidence < .5:
            continue
        if label in ('doorway', 'open doorway'):
            candidates[tuple(region.box)] = (region.confidence, tuple(region.box), 'doorway')
        elif include_closed and label in ('door', 'closed door'):
            candidates.setdefault(tuple(region.box), (region.confidence, tuple(region.box), 'door'))
    return tuple(candidates.values())


def _overlap_share(a, b):
    w = min(a[2], b[2])-max(a[0], b[0])
    h = min(a[3], b[3])-max(a[1], b[1])
    return 0. if w <= 0 or h <= 0 else w*h/max(1, (a[2]-a[0])*(a[3]-a[1]))


class ExitDoorGuidance:
    def note_exit_people(self, result):
        """People in view do not stop the exit search or the alignment (turns only); the approach to the door
        keeps its ToF/avoidance checks. Logged about once a second."""
        now = time.monotonic()
        if now >= getattr(self, '_next_exit_people_log', 0):
            self._next_exit_people_log = now+1.
            self.log('exit_person_in_view_ignored', quiet=True, boxes=result.people)

    depth = None          # optional depth_sense.DepthSense, attached by the mission

    def depth_exit_candidates(self, result):
        """Openings of the depth map as doorway candidates (empty without the model).

        A depth opening is dropped if it mostly lies inside a detected window or mirror, or touches the image
        edge. The result is reused for a few seconds while the heading holds."""
        sense = self.depth
        if sense is None or not sense.available:
            return ()
        # While the drone holds still the depth openings do not change: reuse them for a few seconds instead of
        # a 1.3 s computation per frame. That computation starves the detector (stale frames reset the
        # three-frame confirmation every time), which kept a correctly found exit from ever being confirmed.
        try:
            yaw = self.tracker.snapshot()[0].yaw
        except Exception:
            yaw = None
        cache = getattr(self, '_exit_depth_cache', None)
        now = time.monotonic()
        if (cache is not None and yaw is not None and now-cache[0] <= EXIT_DEPTH_CACHE_S
                and abs(wrap(yaw-cache[1])) <= 2.):
            return cache[2]
        try:
            dmap = sense.estimate(result.frame.image, result.frame.sequence)
        except Exception as exc:       # depth is only an aid: never let it stop the exit search
            self.log('exit_depth_failed', error=repr(exc))
            sense.error = repr(exc)
            return ()
        # Only windows and mirrors veto an opening. A closed 'door' box often spans the whole frame including the
        # open leaf's doorway (last flight: box [194,0,905,720] hid the opening the depth window showed), and a
        # real shut leaf is flat, so it does not produce a far opening in the depth map in the first place.
        solid = [tuple(r.box) for r in result.regions
                 if r.confidence >= .5 and normalize_label(r.label) in ('window', 'mirror')]
        shape = result.frame.image.shape
        extra = []
        for opening in depth_sense.find_openings(depth_sense.column_profile(dmap.inverse)):
            if opening.clipped_left or opening.clipped_right:
                continue
            box = depth_sense.opening_box(opening, shape)
            if any(_overlap_share(box, other) >= .5 for other in solid):
                continue
            extra.append((opening.confidence, box, 'doorway'))
        if extra:
            self.log('exit_depth_candidates', frame_sequence=result.frame.sequence,
                     boxes=[c[1] for c in extra], inference_ms=round(dmap.inference_ms))
        self._exit_depth_cache = (time.monotonic(), yaw, tuple(extra)) if yaw is not None else None
        return tuple(extra)


    def exit_candidates_for(self, result, include_closed=False):
        """Detector candidates; when none is an open doorway, add the depth-map openings as doorway candidates."""
        found = exit_candidates(result, include_closed=include_closed)
        if any(c[2] == 'doorway' for c in found):
            return found
        return found+self.depth_exit_candidates(result)

    def seek_exit_candidate(self, seconds=2.):
        deadline = time.monotonic() + seconds
        last = None
        while time.monotonic() < deadline:
            self.check()
            result = self.results.get()
            now = time.monotonic()
            if (result is not None and result.frame.sequence != last
                    and result.usable(now, self.after, min(self.args.max_age, .5))):
                last = result.frame.sequence
                if result.people:
                    self.note_exit_people(result)       # a person in view never holds the search
                width = result.frame.image.shape[1]
                candidates = []
                motion, _, _ = self.tracker.snapshot()
                for candidate in self.exit_candidates_for(result, include_closed=True):
                    azimuth = motion.yaw + (
                        (candidate[1][0] + candidate[1][2]) / (2 * width) - .5) * HFOV_DEG
                    if abs(wrap(azimuth - self.exit_expected_heading)) <= 75:
                        candidates.append(candidate)
                    elif candidate[2] == 'doorway':
                        # Remember the best opening outside the prior (confidence, azimuth, candidate).
                        best = getattr(self, '_exit_outside', None)
                        if best is None or candidate[0] > best[1][0]:
                            self._exit_outside = (azimuth, candidate)
                # Openings take priority; equal-distance candidates remain ambiguous.
                openings = [c for c in candidates if c[2] == 'doorway']
                matches = central_doors(openings or candidates, width)
                if len(matches) == 1:
                    self.log('exit_door_candidate', doorway=matches[0], frame_sequence=last)
                    return matches[0], width
            if self.stop.wait(.03):
                raise self.stop_error('stop requested during exit search')
        return None

    def scan_exit_door(self, heading, deadline):
        """A full stationary sweep, or a small sweep around a previously seen door."""
        if heading is None:
            offsets = tuple(range(0, 360, 60))      # 66 degree field of view: 6 looks cover the circle
        else:
            motion, _, _ = self.tracker.snapshot()
            self.turn_safe(wrap(heading - motion.yaw))
            offsets = (0, 15, -15, 30, -30)
        current = 0
        for offset in offsets:
            self.check()
            if time.monotonic() >= deadline:
                break
            self.turn_safe(offset - current)
            current = offset
            self.barrier()
            self.state = f'EXIT DOOR SEARCH offset={offset}'
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            candidate = self.seek_exit_candidate(seconds=min(2., remaining))
            if candidate is not None:
                return candidate
        if heading is None and time.monotonic() < deadline:
            self.turn_safe(360-current)
        return None

    def check_exit_observation(self, result):
        """Check again after the blocking range query, before any alignment turn."""
        requested = time.monotonic()
        tof = self.tof_raw()
        now = time.monotonic()
        self.check()
        if now - requested > .6:
            raise RuntimeError('exit alignment blocked: ToF reply late')
        if tof is None or math.isnan(tof):
            raise RuntimeError('exit alignment blocked: invalid ToF')
        if tof < 60:
            raise ExitObservationNear(f'exit alignment blocked: obstacle {tof:.0f}cm ahead')
        if not result.usable(now, self.after, min(self.args.max_age, .5)):
            raise ExitObservationStale('exit alignment blocked: stale image after ToF query')
        if result.people:
            self.note_exit_people(result)               # the rescued person follows us: go around, never wait
        # The scene head may promote a door box to a validated opening. Keep
        # window/mirror hazards, but do not count that same promoted box as solid.
        openings = exit_candidates(result)
        solids = [box for box in result.obstacles
                  if not any(same_box(box, opening[1]) for opening in openings)
                  or any(r.label in ('window', 'mirror') and same_box(box, r.box)
                         for r in result.regions)]
        if hazard_from(solids, result.frame.image.shape):
            raise RuntimeError('exit alignment blocked: surface ahead')
        return self.tracker.snapshot()[0]

    def refine_exit_door(self, heading, deadline, allow_corrections=True):
        """Reacquire after each turn; three fresh centred frames are required."""
        deadline = min(deadline, time.monotonic() + 10.)
        last = None
        previous = None
        centered = corrections = 0
        while time.monotonic() < deadline:
            self.check()
            self.state = 'EXIT DOOR ALIGNMENT - HOLDING'
            result = self.results.get()
            now = time.monotonic()
            fresh = result is not None and result.usable(now, self.after, min(self.args.max_age, .5))
            if not fresh or result.frame.sequence == last:
                if not fresh:
                    centered = 0
                    previous = None
                if self.stop.wait(.03):
                    raise self.stop_error('stop requested during exit alignment')
                continue
            last = result.frame.sequence
            try:
                motion = self.check_exit_observation(result)
            except ExitObservationNear as exc:
                # Something is closer than 60 cm (last flight: a door leaf at 19 cm after the turn toward the
                # exit). Step away with the avoidance routine and search again instead of landing.
                self.log('exit_alignment_near_obstacle', reason=str(exc))
                self.drone.hover()
                self.avoid_obstacle('exit_alignment_near')
                raise ExitDoorSearchUncertain('obstacle close ahead; moved away, searching again')
            except ExitObservationStale as exc:
                self.log('exit_observation_stale', reason=str(exc))
                centered = 0
                previous = None
                self.stop.wait(.03)
                continue
            width = result.frame.image.shape[1]
            candidates = [c for c in self.exit_candidates_for(result)
                          if abs(wrap(motion.yaw + ((c[1][0]+c[1][2])/(2*width)-.5)*HFOV_DEG
                                      - heading)) <= 75]
            matches = central_doors(candidates, width)
            if len(matches) != 1:
                centered = 0
                previous = None
                self.stop.wait(.03)
                continue
            opening = matches[0]
            box = opening[1]
            if box[0] <= 2 or box[2] >= width - 2:
                raise ExitDoorSearchUncertain('exit doorway clipped; crossing stopped')
            error = (box[0]+box[2])/(2*width)-.5
            if abs(error) <= EXIT_CENTER_TOLERANCE:
                stable = previous is not None and same_box(previous, box)
                stopped = abs(motion.forward_cm_s)+abs(motion.lateral_cm_s) <= 2
                centered = centered+1 if stable and stopped else int(stopped)
                previous = box
                if centered >= 3:
                    self.exit_alignment_heading = motion.yaw
                    self.exit_alignment_source = 'visual'
                    self.exit_alignment_target = opening
                    self.log('exit_door_aligned', doorway=opening, heading_deg=motion.yaw,
                             frame_sequence=last, physical_crossing_verified=False)
                    return
            else:
                centered = 0
                previous = None
                if not allow_corrections:
                    raise ExitDoorSearchUncertain('exit alignment changed after approval; crossing stopped')
                if corrections >= MAX_EXIT_CORRECTIONS:
                    break
                angle = round(error * HFOV_DEG)
                angle = (1 if angle > 0 else -1) * max(10, min(30, abs(angle)))
                self.log('exit_alignment_correction', degrees=angle, doorway=opening)
                self.turn_safe(angle)
                self.barrier()
                corrections += 1
            self.stop.wait(.03)
        raise ExitDoorSearchUncertain('exit alignment not confirmed; crossing stopped')

    def exit_assist_look(self, heading0, seconds, tolerance=35.):
        """Look for an open doorway close to the recorded exit heading with BOTH detectors (the scene model's
        'doorway' and the depth map's far openings). Returns (azimuth_deg, source) or None.

        When a detector box and a depth opening overlap, both agree and their azimuths are averaged. Candidates
        farther than `tolerance` degrees from the recorded heading are ignored: the recorded path decides."""
        end = time.monotonic()+seconds
        last = None
        while time.monotonic() < end:
            self.check()
            result = self.results.get()
            now = time.monotonic()
            if (result is not None and result.frame.sequence != last
                    and result.usable(now, self.after, min(self.args.max_age, .5))):
                last = result.frame.sequence
                if result.people:
                    self.note_exit_people(result)
                width = result.frame.image.shape[1]
                motion, _, _ = self.tracker.snapshot()
                pool = []
                for source, candidates in (('yolo', [c for c in exit_candidates(result) if c[2] == 'doorway']),
                                           ('depth', list(self.depth_exit_candidates(result)))):
                    for candidate in candidates:
                        box = candidate[1]
                        if box[0] <= 2 or box[2] >= width-2:
                            continue
                        azimuth = motion.yaw+((box[0]+box[2])/(2*width)-.5)*HFOV_DEG
                        if abs(wrap(azimuth-heading0)) <= tolerance:
                            pool.append((source, box, azimuth))
                if pool:
                    agree = [(y, d) for y in pool if y[0] == 'yolo' for d in pool
                             if d[0] == 'depth' and same_box(y[1], d[1])]
                    if agree:
                        y, d = agree[0]
                        return wrap(y[2]+wrap(d[2]-y[2])/2), 'yolo+depth'
                    best = min(pool, key=lambda p: abs(wrap(p[2]-heading0)))
                    return best[2], best[0]
            if self.stop.wait(.03):
                raise self.stop_error('stop requested during exit assist')
        return None

    def exit_assist(self):
        """Exit by the RECORDED entry path; the doorway detectors only refine the heading.

        Turn to the recorded exit heading (entry heading + 180 degrees, corrected by the measured yaw offset), look
        for an open doorway for a few seconds (at the heading and +-20 degrees) and, when one lies within 35 degrees
        of it, adopt its azimuth. Nothing found: the recorded heading stands. No search, no approval of
        candidates; the corridor-return approval names the source of the heading."""
        self.drone.hover()
        self.alignment_phase = 'ROOM_EXIT'
        plan = self.corridor_plan
        self.exit_expected_heading = wrap(plan['entry_heading']+plan.get('yaw_offset', 0)+180)
        heading0 = self.exit_expected_heading
        self.exit_alignment_heading = heading0
        self.exit_alignment_source = 'recorded'
        motion, _, _ = self.tracker.snapshot()
        self.turn_safe(wrap(heading0-motion.yaw))
        self.barrier()
        deadline = time.monotonic()+getattr(self.args, 'exit_assist_seconds', 6)
        current, found = 0, None
        for offset in (0, 20, -20):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                break
            if offset != current:
                self.turn_safe(offset-current)
                current = offset
                self.barrier()
            self.state = f'EXIT ASSIST (recorded heading {heading0:.0f}, offset {offset})'
            found = self.exit_assist_look(heading0, min(2., remaining))
            if found:
                break
        heading = heading0
        if found:
            heading = found[0]
            self.exit_alignment_source = 'assist'
            self.log('exit_assist_adjust', recorded_deg=round(heading0, 1), door_deg=round(heading, 1),
                     adjust_deg=round(wrap(heading-heading0), 1), source=found[1])
        else:
            self.log('exit_assist_none', recorded_deg=round(heading0, 1))
        self.exit_alignment_heading = heading
        motion, _, _ = self.tracker.snapshot()
        self.turn_safe(wrap(heading-motion.yaw))
        self.barrier()

    def use_recorded_exit(self, reason):
        """No open doorway was confirmed within the assist budget: leave by the RECORDED entry heading (the way in,
        reversed, corrected by the measured yaw offset). The door search is an aid, not a gate."""
        heading = self.exit_expected_heading
        self.exit_alignment_heading = heading
        self.exit_alignment_source = 'recorded'
        self.log('exit_door_fallback_recorded_path', heading_deg=round(heading, 1), reason=reason)
        motion, _, _ = self.tracker.snapshot()
        self.turn_safe(wrap(heading-motion.yaw))
        self.barrier()

    def align_exit_door(self):
        self.drone.hover()
        self.alignment_phase = 'ROOM_EXIT'
        self.exit_alignment_heading = None
        self.exit_alignment_source = None
        plan = self.corridor_plan
        self.exit_expected_heading = wrap(plan['entry_heading'] + plan.get('yaw_offset', 0) + 180)
        motion, _, _ = self.tracker.snapshot()
        deadline = time.monotonic() + getattr(self.args, 'door_assist_seconds', 40)
        hint = getattr(self, 'exit_door_hint', None)
        self._exit_outside = None
        heading = None
        if hint is not None and time.monotonic()-hint[0] <= 90:
            # The return leg saw a doorway at this heading: look there first (small sweep), not toward a
            # dead-reckoned guess that was 45 degrees off in the last flight.
            heading = hint[1]
            self.log('exit_door_hint', heading_deg=round(heading, 1),
                     expected_deg=round(self.exit_expected_heading, 1))
        else:
            self.turn_safe(wrap(self.exit_expected_heading-motion.yaw))
        reason = 'exit doorway not found'
        for attempt in range(1, MAX_EXIT_SEARCH_ATTEMPTS+1):
            self.check()
            if time.monotonic() >= deadline:
                break
            found = self.scan_exit_door(heading, deadline)
            outside = None
            if found is None and getattr(self, '_exit_outside', None) is not None:
                # An opening the depth map or detector showed OUTSIDE the +-75 degree prior: better than landing.
                # It still needs the operator's approval and the three-frame alignment.
                outside, self._exit_outside = self._exit_outside, None
                self.log('exit_door_outside_prior', heading_deg=round(outside[0], 1), doorway=outside[1])
            if found is None and outside is None:
                heading = None
                self.log('exit_door_search_retry', attempt=attempt, reason='no_candidate')
                continue
            if outside is not None:
                heading, opening = outside[0], outside[1]
            else:
                opening, width = found
                motion, _, _ = self.tracker.snapshot()
                heading = wrap(motion.yaw + ((opening[1][0]+opening[1][2])/(2*width)-.5)*HFOV_DEG)
            self.log('exit_door_focus', attempt=attempt, heading_deg=heading, doorway=opening)
            requested = time.monotonic()
            if not self.approval('EXIT: inspect the door candidate and approve stationary alignment; '
                                 'crossing requires an OPEN centred doorway'):
                raise RuntimeError('exit doorway not approved')
            # The automatic search budget excludes time waiting for the operator.
            deadline += time.monotonic()-requested
            self.check()
            motion, _, _ = self.tracker.snapshot()
            self.turn_safe(wrap(heading-motion.yaw))
            self.barrier()
            self.after = max(self.after, time.monotonic())
            try:
                self.refine_exit_door(heading, deadline)
                return True
            except ExitDoorSearchUncertain as exc:
                reason = str(exc)
                self.drone.hover()
                self.log('exit_door_search_retry', attempt=attempt, reason=reason)
        self.log('exit_door_not_found', reason=reason)
        raise ExitDoorSearchUncertain(reason+'; exit search limit reached, crossing stopped')
