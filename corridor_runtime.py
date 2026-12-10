"""Supervised TT experiment: independent display, perception and mission workers.

Route records are COMMAND ESTIMATES, never a claim of measured localization.
Unknown clearance normally aborts motion. Optional visual approval permits
bounded corridor steps; it does not certify obstacle-free space.
"""
import argparse
import json
import math
import threading
import time
from pathlib import Path
from dataclasses import replace

from runtime_core import Latest, Frame, Detection, centered, same_box, clearance_ok, inverse_route
from runtime_core import door_alignment, central_doors
from door_alignment import DoorAlignment
from entry_distance import plan_entry_cm
from far_approach import hazard_from
import depth_sense
from person_height import box_distance_cm
from hover_lock import HoverLock

RETRY_AFTER_VIDEO_RECOVERY = 'video recovered during forward check; retry before motion'


class Runtime(DoorAlignment):
    def __init__(self, drone, models, args):
        self.drone, self.models, self.args = drone, models, args
        self.frames, self.results = Latest(), Latest()
        self.stop, self.approve, self.done = threading.Event(), threading.Event(), threading.Event()
        self.state = 'PREVIEW'
        self.error = None
        self.capture_error = None
        self.route = []
        self.entry_start = None
        self.person_hint = None      # (time, azimuth in the stage-1 yaw frame) of a person seen while entering
        self.entry_moved_cm = None   # distance actually commanded through the door, for the return plan
        self.after = time.monotonic()
        self.threads = []
        self.container = None
        self.pose = [0.0, 0.0, 0.0]
        self.journal = None
        self.diagnostics = None

    def snapshot(self, stage, result=None, **details):
        if self.diagnostics is None:
            return
        result = result if result is not None else self.results.get()
        if result is None:
            return
        self.diagnostics.submit(result, dict(
            stage=stage, time=time.time(), state=self.state,
            frame_age_ms=(time.monotonic()-result.frame.decoded_at)*1000,
            command_pose_cm_deg=list(self.pose),
            door_model=getattr(self.args, 'door_model', None),
            door_imgsz=getattr(self.args, 'door_imgsz', 320), **details))

    def log(self, event, quiet=False, **data):
        record = dict(time=time.time(), monotonic=time.monotonic(), event=event, state=self.state,
                      command_pose_cm_deg=list(self.pose), **data)
        line = json.dumps(record, ensure_ascii=False)
        if not quiet:
            print(line)
        journal = self.journal
        if journal and not journal.closed:       # a Ctrl+C closes the journal while threads still log
            try:
                journal.write(line + '\n')
                journal.flush()
            except ValueError:
                pass

    def spawn(self, target):
        thread = threading.Thread(target=target, daemon=True)
        self.threads.append(thread)
        thread.start()

    def capture(self):
        import av
        try:
            # Own the decoder so timestamps are assigned at decode, not when
            # an old frame is read. This is NOT camera exposure latency.
            with av.open(self.drone.tello.get_udp_video_address(),
                         timeout=(5.0, 2.0)) as container:
                self.container = container
                for seq, frame in enumerate(container.decode(video=0), 1):
                    if self.stop.is_set():
                        break
                    image = frame.to_ndarray(format='bgr24')
                    self.frames.put(Frame(seq, time.monotonic(), image))
        except Exception as exc:
            self.capture_error = repr(exc)
            self.stop.set()

    def inference(self):
        last = -1
        try:
            while not self.stop.is_set():
                frame = self.frames.get()
                if frame is None or frame.sequence == last:
                    self.stop.wait(.01)
                    continue
                last = frame.sequence
                start = time.monotonic()
                people, doors, diagnostic_doors = [], [], []
                for role, model in self.models.items():
                    image_size = (getattr(self.args, 'door_imgsz', 320) if role == 'door'
                                  else self.args.imgsz)
                    options = {'conf': .1} if role == 'door' else {}
                    for result in model(frame.image, imgsz=image_size, verbose=False, **options):
                        if result.boxes is None:
                            continue
                        for box in result.boxes:
                            conf = float(box.conf[0])
                            label = str(result.names[int(box.cls[0])]).lower().replace('_', ' ')
                            bbox = tuple(map(int, box.xyxy[0]))
                            if role == 'door':
                                diagnostic_doors.append((conf, bbox, label))
                            if role == 'person' and label == 'person' and conf >= .5:
                                people.append(bbox)
                            # Generic door is a candidate only; no inference
                            # that the aperture is open or wide enough.
                            if role == 'door' and label in self.args.door_labels and conf >= .5:
                                doors.append((conf, bbox, label))
                end = time.monotonic()
                door = max(doors, default=None)
                self.results.put(Detection(frame, end, (end-start)*1000, tuple(people), door,
                                           openings=tuple(doors),
                                           door_diagnostics=tuple(diagnostic_doors)))
        except Exception as exc:
            self.error = 'INFERENCE: ' + repr(exc)
            self.stop.set()

    def check(self):
        if self.stop.is_set():
            raise RuntimeError('stop requested')
        frame = self.frames.get()
        if frame is None or time.monotonic()-frame.decoded_at > self.args.max_age:
            raise RuntimeError('video missing or stale')
        if self.drone.tello.get_battery() < 30:
            raise RuntimeError('low battery')

    def observe(self, count=1, timeout=8):
        deadline, found, last = time.monotonic()+timeout, [], -1
        while time.monotonic() < deadline:
            self.check()
            result = self.results.get()
            if (result and result.frame.sequence != last and
                    result.usable(time.monotonic(), self.after, self.args.max_age)):
                found.append(result)
                last = result.frame.sequence
                if len(found) == count:
                    return found
            self.stop.wait(.02)
        raise RuntimeError('fresh inference timeout; movement inhibited')

    def barrier(self):
        # Settling margin is separate from the decode timestamp check.
        self.after = time.monotonic()+.4

    def yaw(self, degrees, record=True):
        self.check()
        command = self.drone.rotate_clockwise if degrees > 0 else self.drone.rotate_counter_clockwise
        command(abs(degrees))
        self.pose[2] = (self.pose[2]+degrees) % 360
        if record:
            self.route.append(('yaw', degrees))
        self.log('yaw_completed', degrees=degrees)
        self.barrier()

    def forward(self, distance, record=True, approaching=False, required_opening=None,
                lateral_alignment=False, entry_aligned=False):
        import math
        recovery_generation = getattr(self, '_video_recovery_generation', 0)
        if entry_aligned and (self.state != 'ROOM_ENTRY' or required_opening is None):
            raise RuntimeError('aligned entry requires the room entry stage and approved target')
        result = (self.reacquire_door(required_opening) if required_opening is not None and not entry_aligned
                  else self.observe()[0])
        if required_opening is not None and not entry_aligned:
            if (not result.opening
                    or door_alignment(result.opening[1], result.frame.image.shape[1]) != 'centered'):
                raise RuntimeError('approved doorway lost or off-center before entry')
        if result.people:
            self.note_person_hint(result)
        if result.people and not approaching and not self.people_far_ok(result):
            self.snapshot('movement_person_blocked', result)
            raise RuntimeError('person in movement view; hold and land')
        self.check()
        tof = self.drone.read_tof_cm()
        # 1 m person standoff, smaller margin only on empty-space travel.
        if not clearance_ok(tof, distance, 100 if approaching else 60):
            if (tof is None and entry_aligned and self.state == 'ROOM_ENTRY'
                    and getattr(self, '_entry_cleared_cm', 0) >= distance
                    and getattr(self.args, 'visual_clearance', False)):
                pass      # the operator approved this whole stepped entry; people/fresh-frame checks above still apply
            elif (tof is None and getattr(self.args, 'visual_clearance', False)
                    and not approaching
                    and self.state in ('CORRIDOR', 'RETURN_COMMAND_ROUTE')
                    and (record or distance <= 40)):
                distance = min(distance, 40)
                result = self.visual_clearance(distance)
            elif (tof is None and getattr(self.args, 'visual_clearance', False)
                    and not approaching
                    and ((self.state == 'ROOM_ENTRY' and required_opening is not None
                          and 20 <= distance <= 200)
                         or (self.state == 'ROOM_ALIGNMENT' and lateral_alignment and distance == 20))):
                budget = getattr(self, '_entry_budget', None) if entry_aligned else None
                result = self.visual_clearance(budget or distance, required_opening=required_opening,
                                               alignment=lateral_alignment, entry_aligned=entry_aligned)
                if budget:
                    self._entry_cleared_cm = budget
            else:
                raise RuntimeError(f'clearance unavailable/blocked: tof={tof}, step={distance}')
        self.check()
        if getattr(self, '_video_recovery_generation', 0) != recovery_generation:
            raise RuntimeError(RETRY_AFTER_VIDEO_RECOVERY)
        if time.monotonic()-result.frame.decoded_at > self.args.max_age:
            # The ToF query took long enough for the look to go stale. Nothing moved yet: take a new look
            # (people and doorway are judged again) instead of ending the mission.
            self.log('forward_look_refreshed', old_age_ms=round((time.monotonic()-result.frame.decoded_at)*1000))
            result = self.observe()[0]
            if result.people and not approaching and not self.people_far_ok(result):
                self.snapshot('movement_person_blocked', result)
                raise RuntimeError('person in movement view; hold and land')
            if time.monotonic()-result.frame.decoded_at > self.args.max_age:
                raise RuntimeError('inference expired during ToF query')
            self.check()
        self.drone.move_forward_cm(distance)
        a = math.radians(self.pose[2])
        self.pose[0] += distance*math.sin(a)
        self.pose[1] += distance*math.cos(a)
        if record:
            self.route.append(('forward', distance))
        if entry_aligned:
            self._entry_cleared_cm = max(0, getattr(self, '_entry_cleared_cm', 0)-distance)
        self.log('forward_completed', commanded_cm=distance, tof_cm=tof)
        self.barrier()
        return result

    def tof_query(self, attempts=2):
        """'EXT tof?' split into words. A read-only query that got no reply (a lost UDP packet, 7 s timeout)
        is asked once more; a motion command is never repeated this way."""
        raw = []
        for attempt in range(attempts):
            raw = self.drone.tello.send_read_command('EXT tof?').strip().split()
            if len(raw) == 2 and raw[0].lower() == 'tof':
                return raw
            self.log('tof_query_no_reply', attempt=attempt+1, reply=' '.join(raw)[:100])
            self.check()
        return raw

    def visual_clearance(self, distance, required_opening=None, alignment=False, entry_aligned=False):
        """Request human clearance, never infer free space from missing detections."""
        original_state = self.state
        if required_opening is not None:
            purpose = 'room_entry'
            prompt = (f'Alignment complete: verify clear entry for {distance}cm (ToF UNKNOWN)'
                      if entry_aligned else
                      f'Verify OPEN centered doorway and clear entry for {distance}cm (ToF UNKNOWN)')
        elif alignment:
            purpose = 'lateral_alignment'
            prompt = f'Verify clear SIDE alignment path for {distance}cm (ToF UNKNOWN)'
        else:
            purpose = 'corridor'
            prompt = f'Verify clear corridor for {distance}cm (ToF UNKNOWN)'
        self.drone.hover()

        def read_sample(timeout=None):
            self.check()
            raw = self.tof_query()
            if len(raw) != 2 or raw[0].lower() != 'tof':
                raise RuntimeError('invalid ToF response; visual step blocked')
            try:
                mm = int(raw[1])
            except ValueError as exc:
                raise RuntimeError('invalid ToF response; visual step blocked') from exc
            # Only the observed range-limit codes qualify. A timeout, arbitrary
            # large number, or a finite reading is not an operator override.
            if mm not in (8190, 8191, 8192):
                raise RuntimeError(f'ToF changed ({mm}); visual step blocked')
            result = (self.observe(timeout=timeout) if timeout is not None else self.observe())[0]
            self.check()
            now = time.monotonic()
            reasons = []
            if not result.usable(now, self.after, self.args.max_age):
                reasons.append('stale_or_unsettled_video')
            if result.people and not self.people_far_ok(result):
                reasons.append('person_detected')
            ambiguous = False
            if required_opening is not None and not entry_aligned:
                candidates = result.openings or ((result.opening,) if result.opening else ())
                matches = central_doors(candidates, result.frame.image.shape[1])
                if len(matches) > 1:
                    ambiguous = True
                result = replace(result, opening=matches[0] if len(matches) == 1 else None)
                if not matches:
                    reasons.append('approved_door_lost')
                elif not ambiguous and door_alignment(result.opening[1], result.frame.image.shape[1]) != 'centered':
                    reasons.append('approved_door_off_center')
            elif required_opening is None and result.opening and original_state != 'CORRIDOR':
                reasons.append('doorway_candidate_detected')
            if reasons:
                self.snapshot('visual_clearance_blocked', result, reasons=reasons,
                              target=required_opening)
                self.log('visual_clearance_blocked', reasons=reasons,
                         tof_raw_mm=mm, frame_sequence=result.frame.sequence,
                         frame_age_ms=round((now-result.frame.decoded_at)*1000, 1),
                         inference_ms=result.inference_ms,
                         person_count=len(result.people), person_boxes=result.people,
                         doorway=result.opening, candidates=result.openings)
                raise RuntimeError('visual step blocked: ' + ', '.join(reasons))
            return result, ambiguous

        def sample():
            result, ambiguous = read_sample()
            if not ambiguous:
                return result
            self.drone.hover()
            deadline = time.monotonic() + 10.0
            previous_state = self.state
            self.state = 'ROOM_ENTRY - ambiguous door; holding (max 10s)'
            self.log('door_ambiguity_wait_started', timeout_s=10,
                     target=required_opening, candidates=result.openings)
            last_sequence = result.frame.sequence
            consecutive = 0
            next_snapshot = 0.
            while True:
                self.check()
                now = time.monotonic()
                if now >= next_snapshot:
                    self.snapshot('door_ambiguity_wait', result, target=required_opening,
                                  ambiguous=ambiguous, consecutive=consecutive)
                    self.log('door_ambiguity_sample', frame_sequence=result.frame.sequence,
                             candidates=result.openings, ambiguous=ambiguous,
                             consecutive=consecutive)
                    next_snapshot = now + .5
                if now >= deadline:
                    self.snapshot('door_ambiguity_timeout', result, target=required_opening)
                    self.log('visual_clearance_blocked', reasons=['approved_door_ambiguous_timeout'],
                             candidates=result.openings, frame_sequence=result.frame.sequence)
                    raise RuntimeError('approved door ambiguous/unstable for 10s; visual step blocked')
                self.stop.wait(.1)
                self.check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    continue
                result, ambiguous = read_sample(timeout=min(8., remaining))
                # Never count repeated frames as evidence of a stable unique door.
                if result.frame.sequence <= last_sequence:
                    consecutive = 0
                    continue
                last_sequence = result.frame.sequence
                if ambiguous:
                    consecutive = 0
                    continue
                consecutive += 1  # Stable current centered candidate; no old-box comparison.
                if consecutive >= 3 and time.monotonic() < deadline:
                    self.snapshot('door_ambiguity_resolved', result, target=required_opening)
                    self.log('door_ambiguity_resolved', frame_sequence=result.frame.sequence,
                             doorway=result.opening, consecutive=consecutive)
                    self.state = previous_state
                    return result

        last_sequence = -1
        for _ in range(3):
            # Three DISTINCT frames are required. A slow detector (about 4 fps) may still be
            # on the same frame after the 0.2 s spacing, so give it up to 0.8 s to produce a new
            # one; a genuinely stuck video still blocks.
            give_up = time.monotonic() + 0.8
            while True:
                result = sample()
                if result.frame.sequence > last_sequence:
                    break
                if time.monotonic() >= give_up:
                    raise RuntimeError('repeated video frame; visual step blocked')
                self.stop.wait(.05)
            last_sequence = result.frame.sequence
            self.stop.wait(.2)
        self.log('visual_clearance_requested', range_status='unknown', step_cm=distance,
                 purpose=purpose)
        if not self.approval(prompt):
            raise RuntimeError('visual clearance not approved')
        # Require a newly decoded image after approval and recheck the sensor.
        self.after = time.monotonic()
        result = sample()
        self.state = original_state
        self.log('visual_clearance_approved', range_status='unknown', step_cm=distance,
                 purpose=purpose)
        return result

    def approval(self, reason):
        self.drone.hover()
        self.state = reason + ' | ENTER approve, N skip, L land'
        self.approve.clear()
        self.skip = False
        deadline = time.monotonic()+15
        with self.hold_still():
            while time.monotonic() < deadline:
                self.check()
                if self.approve.wait(.03):
                    return not self.skip
        self.log('approval_timeout')
        return False

    def replay_to(self, mark):
        self.state = 'RETURN_COMMAND_ROUTE'
        actions = list(self.route[mark:])
        for kind, value in inverse_route(actions):
            if kind == 'yaw':
                self.yaw(value, record=False)
            else:
                self.forward(value, record=False)
        del self.route[mark:]
        self.log('route_replayed', localization='unverified_command_estimate')

    def guide(self, result):
        self.state = 'PERSON_ALIGN'
        # Keep one target by bbox overlap; do not jump between people.
        target = max(result.people, key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
        for _ in range(4):
            width = result.frame.image.shape[1]
            if centered(target, width):
                break
            self.yaw(10 if (target[0]+target[2])/2 > width/2 else -10)
            result = self.observe()[0]
            matches = [b for b in result.people if same_box(target, b)]
            if not matches:
                raise RuntimeError('person association lost')
            target = matches[0]
        else:
            raise RuntimeError('person alignment failed')
        tof = self.drone.read_tof_cm()
        if tof is None:
            raise RuntimeError('cannot approach without valid range')
        if tof >= 120:
            self.forward(20, approaching=True)
        result = self.observe()[0]
        if not any(same_box(target, box) for box in result.people):
            raise RuntimeError('person lost after approach')
        self.log('person_alert', boxes=result.people, location_quality='command_estimate_only')
        self.state = 'SIGNAL_FOLLOW'
        response = self.drone.tello.send_read_command('EXT mled l r 2 FOLLOW')
        if response.strip().lower() != 'mled ok':
            raise RuntimeError('matrix acknowledgement failed: '+response)
        self.log('matrix_ack', response=response)
        if not self.approval('Confirm person understands FOLLOW'):
            raise RuntimeError('guidance not acknowledged')
        self.replay_to(0)
        self.log('returned_to_start_estimate', person_exit_verified=False)

    depth = None          # optional depth_sense.DepthSense, attached by the mission

    def hold_still(self):
        """Context for waits while hovering in the doorway area: a camera-based sideways position hold.
        A no-op outside the entry phase, with --no-hover-lock, without IMU yaw, or when already held."""
        import contextlib
        if (not getattr(self.args, 'hover_lock', False) or not getattr(self, 'hover_lock_on', False)
                or getattr(self, '_hover_locked', False)):
            return contextlib.nullcontext()
        try:
            self.drone.tello.get_yaw()
        except Exception:
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def held():
            self._hover_locked = True
            try:
                with HoverLock(self.drone.tello.send_rc_control, self.stop, self.frames,
                               self.drone.tello.get_yaw, log=self.log,
                               mask=lambda: getattr(self, 'seen_people', ())):
                    yield
            finally:
                self._hover_locked = False
        return held()

    def record_entry_view(self, phase, moved_cm):
        with self.hold_still():
            return self._record_entry_view(phase, moved_cm)

    def _record_entry_view(self, phase, moved_cm):
        """Log-only: depth features and a camera snapshot at the door (before) and after the entry move.
        Nothing here changes what the drone does; the numbers are for tuning an 'inside the room' test."""
        if self.depth is None or not self.depth.available:
            return None
        try:
            result = self.observe(timeout=3)[0]
            dmap = self.depth.estimate(result.frame.image, result.frame.sequence)
            self.snapshot('entry_depth_'+phase, result)
            try:
                tof = self.drone.read_tof_cm()
            except Exception:
                tof = None
            features = depth_sense.entry_features(dmap.inverse)
            self.log('entry_depth_'+phase, moved_cm=moved_cm, tof_cm=tof, frame_sequence=result.frame.sequence,
                     inference_ms=round(dmap.inference_ms), **features)
            return features
        except Exception as exc:
            if self.stop.is_set():
                raise
            self.log('entry_depth_record_failed', phase=phase, error=repr(exc))
            return None

    def advance_into_room(self, target, image_width=None):
        """One entry command, then panorama; passage is not measured."""
        total = getattr(self.args, 'room_entry_cm', 200)
        if getattr(self.args, 'adaptive_entry', False) and image_width:
            total, info = plan_entry_cm(target[1], image_width, fallback_cm=total,
                                        door_width_cm=getattr(self.args, 'door_width_cm', 90))
            self.log('entry_plan', entry_cm=total, **info)
        if total < 20 or total > 200 or total % 10:
            raise ValueError('room_entry_cm must be a multiple of 10 in 20..200')
        self.state = 'ROOM_ENTRY'
        self.entry_start = list(self.pose)       # the door-crossing pose, before any detour
        self.log('room_entry_travel_started', target_cm=total)
        # At the 10 cm/s cruise speed 200 cm takes ~20 s and the drone aborts a move that long
        # ('error Run timeout'), so the entry alone may use a faster speed, then back to cruise.
        cruise, entry = self.cruise_speed(), getattr(self.args, 'entry_speed_cm_s', None)
        faster = bool(entry) and entry != cruise
        if faster:
            self.drone.tello.set_speed(entry)
            self.log('speed_changed', cm_s=entry, reason='room_entry')
        try:
            if self.step_entry_enabled():
                total = self.step_entry(target, total)
            else:
                self.forward(total, required_opening=target, entry_aligned=True)
                self.record_entry_view('after', total)
        finally:
            if faster:
                try:
                    self.drone.tello.set_speed(cruise)
                    self.log('speed_changed', cm_s=cruise, reason='back_to_cruise')
                except Exception as exc:
                    self.log('speed_restore_failed', error=repr(exc))
        self.entry_moved_cm = total
        self.log('room_entry_step_completed', commanded_cm=total,
                 completed_commanded_cm=total, target_cm=total)
        self.log('room_entry_travel_completed', commanded_cm=total,
                 physical_crossing_verified=False)

    def note_person_hint(self, result):
        """Remember the bearing (stage-1 yaw frame, degrees) of the biggest person box, for the rescue stage."""
        box = max(result.people, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
        width = result.frame.image.shape[1]
        azimuth = self.pose[2]+((box[0]+box[2])/(2*width)-.5)*66.
        self.person_hint = (time.monotonic(), azimuth)

    def people_far_ok(self, result):
        """True while a stepped entry is running and every person in view is farther than --person-near-cm
        (default 60 cm, estimated from the box): the drone goes on into the room and deals with the person only
        after it is inside. A closer person, or any person outside the stepped entry, still holds the drone."""
        if not getattr(self, '_entry_far_people_ok', False):
            return False
        limit = getattr(self.args, 'person_near_cm', 60)
        distances = [box_distance_cm(box, result.frame.image.shape) for box in result.people]
        far = all(d >= limit for d in distances)
        if result.people:
            self.note_person_hint(result)
        if far:
            self.log('entry_person_far_ignored', quiet=True, boxes=result.people,
                     distance_cm=[round(d) for d in distances], frame_sequence=result.frame.sequence)
        return far

    def entry_person_in_view(self):
        """True when the latest usable detection shows a person (then the entry hands over to the rescue stage)."""
        result = self.results.get()
        return bool(result is not None and result.usable(time.monotonic(), self.after, self.args.max_age)
                    and result.people)

    def step_entry_enabled(self):
        return bool(getattr(self.args, 'step_entry', False))

    def entry_blocked(self, hop, clearance=None):
        with self.hold_still():
            return self._entry_blocked(hop, clearance)

    def _entry_blocked(self, hop, clearance=None):
        """Why the next straight hop is not safe, or None.

        Hard reasons (ToF, large solid box) always stop a hop. A 'depth' reason is softer: the nearest thing
        in the depth map lies in the drone's lane, which the narrow ToF beam can miss (a column beside the
        beam), but a relative map can also call a distant wall near, so it never aborts the mission."""
        tof = self.drone.read_tof_cm()
        if tof is not None and math.isfinite(tof) and tof < hop+60:
            return f'tof {tof:.0f}cm'
        result = self.observe(timeout=3)[0]
        if hazard_from(result.obstacles, result.frame.image.shape):
            return 'surface ahead'
        if getattr(self, '_entry_far_people_ok', False):
            limit = getattr(self.args, 'person_near_cm', 60)
            near = [box_distance_cm(box, result.frame.image.shape) for box in result.people]
            if near and min(near) < limit:
                return f'person near {min(near):.0f}cm'      # a hard reason: turn toward free space, keep entering
        if clearance is None and self.depth is not None and self.depth.available:
            try:
                clearance = depth_sense.clearance_by_azimuth(
                    self.depth.estimate(result.frame.image, result.frame.sequence).inverse)
            except Exception as exc:
                self.log('entry_lane_depth_failed', error=repr(exc))
        lane = depth_sense.lane_nearness(clearance)
        if lane is not None and lane >= depth_sense.LANE_NEAR:
            return f'depth lane near {lane:.2f}'
        return None

    def free_turn_degrees(self):
        """Turn (10..45 degrees, + = right) toward the most open part of the view, from the depth map."""
        result = self.observe(timeout=3)[0]
        clearance = depth_sense.clearance_by_azimuth(self.depth.estimate(result.frame.image).inverse)
        azimuth = depth_sense.free_heading(clearance, toward=0)
        if azimuth is None:
            return None, clearance
        if abs(azimuth) < 10:               # the open bin is straight ahead yet ToF says blocked: pick a side
            left = sum(n for a, n in clearance if a < 0)
            right = sum(n for a, n in clearance if a > 0)
            azimuth = 10 if right < left else -10
        degrees = max(10, min(45, int(round(abs(azimuth)/10.)*10)))
        return (degrees if azimuth > 0 else -degrees), clearance

    def entry_detour(self, hop, detour, clearance=None):
        """Turn toward free space until the next hop is clear. A hard block with no open direction raises;
        a depth-only block that cannot be turned away from is logged and the hop goes ahead."""
        for _ in range(3):
            reason = self.entry_blocked(hop, clearance)
            clearance = None                     # only the first look may reuse the depth view of the last hover
            if reason is None:
                return
            if detour['turns'] >= 4:
                break
            degrees, free = self.free_turn_degrees()
            self.log('entry_detour_turn', reason=reason, degrees=degrees, clearance=free)
            if degrees is None:
                break
            self.yaw(degrees)
            detour['yaw'] += degrees
            detour['turns'] += 1
        reason = self.entry_blocked(hop)
        if reason is not None:
            if not reason.startswith('depth'):
                raise RuntimeError('entry blocked and no clear direction found; hold and land')
            self.log('entry_detour_gave_up', reason=reason)

    def step_entry(self, target, fixed_cm):
        """Enter in short hops; after each one a depth view says whether the doorway wall has been passed.

        Stops 'margin' cm after that moment. Without such a moment it ends at the cap, so the worst case
        is a longer-than-needed entry, never a shorter one than the fixed distance. One operator approval
        (when the forward ToF is out of range) covers the whole cap."""
        step = max(20, min(150, getattr(self.args, 'entry_step_cm', 100)))
        have_depth = self.depth is not None and self.depth.available
        # Without depth there is no stop test: hop to the fixed distance (hops stay <= 150 cm).
        cap = max(fixed_cm, getattr(self.args, 'entry_max_cm', 270)) if have_depth else fixed_cm
        progress = depth_sense.EntryProgress(min_travel=getattr(self.args, 'entry_min_cm', 90),
                                             margin=getattr(self.args, 'entry_margin_cm', 60))
        self.log('step_entry_started', step_cm=step, cap_cm=cap, fixed_cm=fixed_cm,
                 min_cm=progress.min_travel, margin_cm=progress.margin)
        first = self.record_entry_view('before', 0)
        if first is not None:
            progress.update(0, first)
        self._entry_budget, self._entry_cleared_cm = cap, 0
        previous_far_ok = getattr(self, '_entry_far_people_ok', False)
        self._entry_far_people_ok = True
        moved = 0
        detour = dict(yaw=0, turns=0)
        self._entry_revalidate = True      # the doorway re-check is only for the first hop
        last_clearance = first['clearance'] if first else None
        try:
            while cap-moved >= 20:
                hop = min(step, cap-moved)
                self.entry_detour(hop, detour, last_clearance)
                try:
                    self.forward(hop, required_opening=target, entry_aligned=True)
                except RuntimeError as exc:
                    # A person closer than --person-near-cm stops the hop. Once the depth test has said the drone is
                    # inside the room that is the end of the entry, not of the mission: hand over and let the rescue stage approach the person.
                    if 'person in movement view' in str(exc) and progress.inside_at is not None:
                        self.log('entry_person_near_handoff', moved_cm=moved, inside_at_cm=progress.inside_at)
                        break
                    raise
                moved += hop
                self._entry_revalidate = False
                features = self.record_entry_view('step', moved)
                last_clearance = features['clearance'] if features else None
                if detour['turns']:
                    # The view is no longer the straight-on one the door test needs: finish at the fixed distance.
                    if moved >= min(cap, fixed_cm):
                        break
                    continue
                if features is None:
                    continue            # no depth reading: keep going toward the cap
                verdict = progress.update(moved, features)
                self.log('entry_progress', moved_cm=moved, **verdict)
                if verdict['done']:
                    break
            turned_back = ((detour['yaw']+180) % 360)-180
            if turned_back:
                self.log('entry_heading_restored', degrees=-turned_back)
                self.yaw(-turned_back)     # stage 2 and the exit search expect the door-crossing heading
        finally:
            self._entry_budget = None
            self._entry_far_people_ok = previous_far_ok
            self._entry_revalidate = True
        self.log('step_entry_finished', moved_cm=moved, inside_at_cm=progress.inside_at, hit_cap=moved >= cap)
        return moved

    def room(self, approved_opening):
        self.state = 'ROOM_ENTRY'
        mark = len(self.route)
        self.after = time.monotonic()  # Do not reuse pre-approval detections.
        self.log('room_entry_approved', doorway=approved_opening)
        self.snapshot('entry_approved', target=approved_opening)
        # No blind lateral motion. Face lateral direction, inspect, translate,
        # restore heading, and reacquire doorway from new frames.
        self.hover_lock_on = True       # camera-based sideways hold while waiting in the doorway area
        # A person seen through the doorway (farther than --person-near-cm) does not stop the entry: the drone goes
        # in first and looks for them afterwards. Before this the doorway re-check aborted on any person in view.
        self._entry_far_people_ok = True
        try:
            result = self.align_door(approved_opening)
            self.advance_into_room(result.opening, result.frame.image.shape[1])
        finally:
            self.hover_lock_on = False
            self._entry_far_people_ok = False
        return self.survey_room(mark)

    def cruise_speed(self):
        return getattr(self.args, 'cruise_speed_cm_s', 10)

    def survey_room(self, mark):
        """After the entry travel. Subclasses override this to hand the flight over."""
        # A 360-degree survey is NOT full room coverage (occlusions remain).
        self.state = 'ROOM_PANORAMA'
        for _ in range(8):
            result = self.observe()[0]
            if result.people:
                self.guide(result)
                return True
            self.yaw(45)
        self.log('room_survey', coverage_complete=False, reason='occlusions_not_mapped')
        self.replay_to(mark)
        return False

    def inspect_right(self):
        """Allow late detections while checking distinct settled video frames."""
        self.drone.hover()
        start = time.monotonic()
        deadline = start + getattr(self.args, 'door_scan_seconds', 3.0)
        recent, last, sample_count, total_votes = [], -1, 0, 0
        while time.monotonic() < deadline:
            self.check()
            result = self.observe(timeout=max(.01, deadline-time.monotonic()))[0]
            if (result.frame.sequence == last
                    or not result.usable(time.monotonic(), self.after, self.args.max_age)):
                self.stop.wait(.02)
                continue
            last = result.frame.sequence
            sample_count += 1
            total_votes += bool(result.opening)
            recent.append(result.opening)
            recent = recent[-3:]
            doors = [door for door in recent if door]
            if (result.opening and len(doors) >= 2
                    and same_box(doors[-1][1], doors[-2][1])):
                self.log('right_confirm', votes=len(doors), confirmed=True,
                         samples=sample_count, total_votes=total_votes,
                         duration_s=round(time.monotonic()-start, 2), doorway=result.opening)
                self.snapshot('door_selected', result)
                return result.opening
            self.stop.wait(.02)
        self.log('right_confirm', votes=sum(bool(d) for d in recent), confirmed=False,
                 samples=sample_count, total_votes=total_votes,
                 duration_s=round(time.monotonic()-start, 2))
        return None

    def set_takeoff_height(self, target):
        """Bounded correction using downward ToF, not the forward EXT sensor."""
        import math
        from statistics import median
        self.state = 'TAKEOFF_HEIGHT'
        for attempt in range(4):
            self.observe()  # Require fresh video after the last settling barrier.
            heights = []
            for _ in range(3):
                self.check()
                height = self.drone.tello.get_distance_tof()
                if (not isinstance(height, (int, float)) or not math.isfinite(height)
                        or not 20 <= height <= 200):
                    raise RuntimeError(f'invalid downward ToF height: {height}')
                heights.append(height)
                self.stop.wait(.1)
            self.check()
            if max(heights)-min(heights) > 10:
                raise RuntimeError('unstable downward ToF height; correction stopped')
            measured = median(heights)
            error = target-measured
            self.log('takeoff_height_check', target_cm=target, measured_cm=measured)
            if abs(error) <= 10:
                self.log('takeoff_height_ready', target_cm=target, measured_cm=measured,
                         tolerance_cm=10)
                return
            if attempt == 3:
                break
            # SDK translation commands require at least 20 cm.
            distance = max(20, min(getattr(self.args, 'height_step_cm', 40), round(abs(error))))
            if error > 0:
                self.drone.move_up_cm(distance)
            else:
                self.drone.tello.move_down(distance)
            self.log('height_correction_completed', direction='up' if error > 0 else 'down',
                     commanded_cm=distance)
            self.barrier()
        raise RuntimeError('target takeoff height not reached')

    def mission(self):
        airborne = False
        try:
            self.observe()
            if not self.args.arm:
                self.state = 'PREVIEW ONLY'
                self.stop.wait()
                return
            height = getattr(self.args, 'takeoff_height_cm', 150)
            if not self.approval(f'TAKEOFF then target {height}cm above floor; verify clearance'):
                return
            airborne = True  # also try landing if takeoff acknowledgement fails
            self.drone.takeoff()
            self.drone.tello.set_speed(self.cruise_speed())
            self.barrier()
            self.set_takeoff_height(height)
            completed_steps = 0
            while self.args.steps == 0 or completed_steps < self.args.steps:
                self.check()
                self.state = 'CORRIDOR'
                result = self.observe()[0]
                if result.people and self.guide(result) is not False:
                    return
                self.forward(40)
                self.state = 'RIGHT_INSPECTION'
                self.yaw(90)
                door = self.inspect_right()
                if door:
                    if self.approval('Verify OPEN aperture and full body clearance'):
                        self.log('door_entry_selected', doorway=door)
                        if self.room(door):
                            return
                    else:
                        self.log('door_skipped', reason='operator_declined_or_timeout')
                self.state = 'CORRIDOR'
                self.yaw(-90)
                completed_steps += 1
            self.replay_to(0)
        except Exception as exc:
            self.error = repr(exc)
            self.log('mission_abort', error=self.error)
        finally:
            # A handoff keeps the drone hovering for the next stage instead of landing.
            if airborne and not getattr(self, 'handoff', False):
                self.state = 'LANDING'
                try:
                    self.drone.land()
                except Exception as exc:
                    self.log('landing_unconfirmed', error=repr(exc))
            self.done.set()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='192.168.10.1')
    p.add_argument('--arm', action='store_true')
    p.add_argument('--takeoff-height-cm', type=int, default=150,
                   help='target downward-ToF height after automatic takeoff, 50..150 cm (10cm tolerance)')
    p.add_argument('--visual-clearance', action='store_true',
                   help='allow approved range-limit moves: corridor up to 40cm, single entry up to 200cm, alignment 20cm')
    p.add_argument('--room-entry-cm', type=int, default=200,
                   help='total commanded travel after door alignment, 20..200cm in multiples of 10; not verified passage')
    p.add_argument('--adaptive-entry', action='store_true',
                   help='size the entry from the doorway width (experimental: the box width is unreliable); default is the fixed --room-entry-cm')
    p.add_argument('--door-width-cm', type=int, default=90, help='real doorway width used to size the entry')
    p.add_argument('--rc-align', action='store_true', help='centre on the door with the RC visual servo')
    p.add_argument('--hover-lock', action='store_true', help='hold the sideways position by camera while waiting at the door')
    p.add_argument('--step-entry', action='store_true', help='enter in hops and stop by the depth view')
    p.add_argument('--steps', type=int, default=0,
                   help='corridor inspection cycles before return; 0 (default) continues until mission ends or is stopped')
    p.add_argument('--imgsz', type=int, default=320)
    p.add_argument('--door-imgsz', type=int, default=320,
                   help='door model inference image size')
    p.add_argument('--door-scan-seconds', type=float, default=3.0,
                   help='maximum stationary right-side inspection time')
    p.add_argument('--max-age', type=float, default=1.0)
    p.add_argument('--door-model', default='models/backup/doorway_detection.pt')
    p.add_argument('--person-model', default='models/yolov8n.pt')
    p.add_argument('--door-labels', nargs='+', default=['open doorway'])
    args = p.parse_args()
    if not 20 <= args.room_entry_cm <= 200 or args.room_entry_cm % 10:
        p.error('room-entry-cm must be a multiple of 10 in 20..200')
    if args.steps < 0 or not .2 <= args.max_age <= 1.0:
        p.error('steps must be nonnegative (0 = continuous); max-age must be .2..1.0 seconds')
    if not 50 <= args.takeoff_height_cm <= 150:
        p.error('takeoff-height-cm must be 50..150')
    if args.door_imgsz < 32 or args.door_imgsz % 32 or not 1 <= args.door_scan_seconds <= 10:
        p.error('door-imgsz must be a positive multiple of 32; door-scan-seconds must be 1..10')
    import cv2
    from ultralytics import YOLO
    from drone.controller import DroneController
    models = {}
    for role, path in [('person', args.person_model), ('door', args.door_model)]:
        if not Path(path).is_file():
            p.error('offline model missing: '+path)
        models[role] = YOLO(path)
    drone = DroneController('A', args.host)
    rt = Runtime(drone, models, args)
    from door_diagnostics import DiagnosticWriter, draw_diagnostics
    diagnostic_directory = Path('logs') / ('door_diagnostics_' + str(time.time_ns()))
    rt.diagnostics = DiagnosticWriter(diagnostic_directory)
    print('Door diagnostics:', diagnostic_directory.resolve())
    try:
        drone.connect()
        drone.tello.streamon()
        Path('logs').mkdir(exist_ok=True)
        with open(Path('logs') / ('mission_'+str(time.time_ns())+'.jsonl'), 'x', encoding='utf-8') as journal:
            rt.journal = journal
            rt.spawn(rt.capture)
            rt.spawn(rt.inference)
            # Wait for actual decode before mission startup, while window runs.
            launched, previous, count, fps, tick = False, -1, 0, 0., time.monotonic()
            while not rt.done.is_set() and not rt.stop.is_set():
                frame = rt.frames.get()
                if frame:
                    if not launched:
                        rt.spawn(rt.mission)
                        launched = True
                    if frame.sequence != previous:
                        count += 1
                        previous = frame.sequence
                    now = time.monotonic()
                    if now-tick >= 1:
                        fps, count, tick = count/(now-tick), 0, now
                    display = frame.image.copy()
                    result = rt.results.get()
                    status = f'decode FPS {fps:.1f} decode age {(now-frame.decoded_at)*1000:.0f}ms'
                    if result:
                        age = now-result.frame.decoded_at
                        status += f' | AI {result.inference_ms:.0f}ms result age {age*1000:.0f}ms'
                        # Boxes are explicitly stale and hidden after yaw/expiry.
                        if result.usable(now, rt.after, args.max_age):
                            draw_diagnostics(display, result.door_diagnostics)
                            for box in result.people:
                                cv2.rectangle(display, box[:2], box[2:], (0,255,0), 2)
                            if result.opening:
                                box = result.opening[1]
                                cv2.rectangle(display, box[:2], box[2:], (0,165,255), 2)
                    cv2.putText(display, status, (10,25), 0, .42, (255,255,255), 1)
                    cv2.putText(display, rt.state, (10,50), 0, .45, (0,255,255), 1)
                    cv2.imshow('TT v2 - latest decoded video', display)
                key = cv2.waitKey(1) & 255
                if key in (ord('q'), ord('l')):
                    rt.stop.set()
                elif key in (10,13,ord('n')):
                    rt.skip = key == ord('n')
                    rt.approve.set()
                time.sleep(.01)
            rt.stop.set()
            for thread in rt.threads:
                thread.join(timeout=35)
            rt.journal = None
        if rt.error or rt.capture_error:
            print('STOP:', rt.error, rt.capture_error)
    finally:
        rt.stop.set()
        try:
            drone.close()
        finally:
            rt.diagnostics.close()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
