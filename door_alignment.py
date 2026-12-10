"""Shared image-based doorway alignment; side translations always require approval."""
import time
from dataclasses import replace
from runtime_core import central_doors, door_alignment


class DoorAlignment:
    def people_blocking(self, result):
        """A person in view that must stop the doorway work: none while the person is still far (see
        Runtime.people_far_ok, active from the start of the room entry). Without that method (the exit stage)
        any person blocks, as before."""
        far_ok = getattr(self, 'people_far_ok', None)
        return bool(result.people) and not (far_ok(result) if far_ok else False)

    def alignment_state(self):
        return getattr(self, 'alignment_phase', 'ROOM_ENTRY')

    def alignment_motion_state(self):
        return 'ROOM_EXIT_ALIGNMENT' if self.alignment_state() == 'ROOM_EXIT' else 'ROOM_ALIGNMENT'

    def alignment_snapshot(self, stage, result=None, **details):
        snapshot = getattr(self, 'snapshot', None)
        if snapshot:
            snapshot(stage, result, **details)

    def shift_alignment(self, direction):
        self.yaw(direction)
        self.state = self.alignment_motion_state()
        self.forward(20, lateral_alignment=True)
        self.yaw(-direction)

    def reacquire_door(self, target, timeout=10.0, lateral_direction=0, alignment_check=False):
        """Confirm current visible door direction; target is diagnostic metadata only."""
        self.state = self.alignment_state() + ' - checking current door center'
        self.drone.hover()
        self.log('door_reacquire_started', target=target, lateral_direction=lateral_direction)
        deadline = time.monotonic() + timeout
        last = -1
        votes = []
        rejected = {}
        next_snapshot = 0.
        last_result = None
        while time.monotonic() < deadline:
            self.check()
            result = self.observe(timeout=max(.01, deadline-time.monotonic()))[0]
            if (result.frame.sequence == last
                    or not result.usable(time.monotonic(), self.after, self.args.max_age)):
                self.stop.wait(.03)
                continue
            last = result.frame.sequence
            last_result = result
            if self.people_blocking(result):
                raise RuntimeError('person in doorway reacquisition view')
            candidates = result.openings or ((result.opening,) if result.opening else ())
            height, width = result.frame.image.shape[:2]
            matches = central_doors(candidates, width)
            # Do not pick the highest confidence when two doors are plausible.
            selected = matches[0] if len(matches) == 1 else None
            reason = ('accepted' if selected else 'ambiguous' if len(matches) > 1
                      else 'no_detection' if not candidates else 'geometry_mismatch')
            rejected[reason] = rejected.get(reason, 0) + 1
            if time.monotonic() >= next_snapshot:
                self.alignment_snapshot('reacquire_after_alignment' if lateral_direction else 'reacquire_before_alignment',
                              result, reason=reason, target=target, lateral_direction=lateral_direction)
                next_snapshot = time.monotonic() + .5
            self.log('door_reacquire_sample', reason=reason, candidates=candidates,
                     frame_sequence=result.frame.sequence, lateral_direction=lateral_direction)
            votes.append(selected)
            votes = votes[-3:]
            consistent = [door for door in votes if door and selected
                          and door_alignment(door[1], width) == door_alignment(selected[1], width)]
            ready = selected and len(consistent) >= 2
            if alignment_check:
                # Three distinct consecutive detections must agree on direction.
                # Missing detections and inconsistent boxes reset confirmation.
                decision = door_alignment(selected[1], width) if selected else None
                accepted = ('left', 'right', 'centered')
                if self.aim_alignment():
                    accepted += ('small_error',)
                ready = (selected and len(consistent) == 3
                         and all(door_alignment(door[1], width) == decision for door in consistent)
                         and decision in accepted)
                if self.aim_alignment():
                    # A box centre near the 10%/15% limits flips the label from frame to frame, so
                    # three equal LABELS never happen. Three consecutive detections are enough; the
                    # decision comes from the MEDIAN box of those three.
                    recent = [door for door in votes if door]
                    median = lambda i: sorted(door[1][i] for door in recent)[len(recent)//2]
                    if len(votes) == 3 and len(recent) == 3:
                        box = tuple(median(i) for i in range(4))
                        judged = door_alignment(box, width)
                        if judged in accepted and all(door_alignment(d[1], width) in accepted + ('small_error',)
                                                       for d in recent):
                            selected = (max(door[0] for door in recent), box, selected[2])
                            ready = True
                        else:
                            ready = False
                    else:
                        ready = False
            if ready:
                self.state = self.alignment_state()
                self.log('door_reacquired', doorway=selected, lateral_direction=lateral_direction)
                self.alignment_snapshot('door_reacquired', result, selected=selected,
                              lateral_direction=lateral_direction)
                return replace(result, opening=selected)
            self.stop.wait(.03)
        if last_result is not None:
            self.alignment_snapshot('reacquire_failed', last_result, target=target,
                          observations=rejected, lateral_direction=lateral_direction)
        if alignment_check:
            decision = (door_alignment(last_result.opening[1], last_result.frame.image.shape[1])
                        if last_result is not None and last_result.opening else 'no_detection')
            self.log('alignment_blocked', reason='no_stable_alignment_direction_or_center', last_decision=decision)
            raise RuntimeError('alignment uncertain (clipped, small error or unstable); no lateral move or entry')
        self.log('room_entry_blocked', reason='approved_door_not_reacquired', observations=rejected)
        raise RuntimeError('approved door not reacquired; room entry stopped')

    def align_door(self, target):
        """Stationary confirmation and bounded corrections shared by entry and exit."""
        lateral_direction = 0
        for attempt in range(4):
            result = self.reacquire_door(target, lateral_direction=lateral_direction,
                                         alignment_check=True)
            target = result.opening
            box = result.opening[1]
            decision = door_alignment(box, result.frame.image.shape[1])
            width = result.frame.image.shape[1]
            self.log('alignment_confirmed', decision=decision, doorway=result.opening,
                     horizontal_edges_visible=box[0] > 2 and box[2] < width-2,
                     evidence='visible_interval_direction' if box[0] <= 2 or box[2] >= width-2
                     else 'box_center')
            aim = self.aim_alignment()
            if self.strafe_alignment() and decision in ('centered', 'small_error', 'left', 'right'):
                # Position first: slide until the drone is in front of the doorway centre. The 10-15 %
                # dead band alone would leave up to ~30 cm of sideways error and a skewed view.
                offset = self.lateral_offset_cm(box, width)
                if offset is not None and offset >= 20:
                    if attempt == 3:
                        raise RuntimeError('approved doorway alignment failed; room entry stopped')
                    sign = 1 if (box[0]+box[2])/(2*width) > .5 else -1
                    self.alignment_snapshot('before_alignment', result, target=target, yaw_direction='strafe')
                    self.slide_to_door(sign, offset)
                    lateral_direction = sign
                    continue
                if decision in ('centered', 'small_error'):
                    break
            if decision == 'centered' or (aim and decision == 'small_error'):
                break
            if decision not in ('left', 'right'):
                raise RuntimeError('alignment uncertain; no lateral move or entry')
            if attempt == 3:
                raise RuntimeError('approved doorway alignment failed; room entry stopped')
            if aim:
                self.alignment_snapshot('before_alignment', result, target=target, yaw_direction='aim')
                sign = 1 if decision == 'right' else -1
                offset = self.lateral_offset_cm(box, width) if self.strafe_alignment() else None
                if offset is not None and offset >= 20:
                    self.slide_to_door(sign, offset)   # move the drone itself to the door centre ...
                else:
                    self.aim_at_door(box, width)       # ... or, when that cannot be measured, turn toward it
                lateral_direction = sign
                continue
            direction = 90 if decision == 'right' else -90
            if lateral_direction and (1 if direction > 0 else -1) != lateral_direction:
                self.alignment_snapshot('alignment_reversal_blocked', result)
                self.log('alignment_blocked', reason='direction_reversal_requires_review')
                raise RuntimeError('alignment would reverse direction; no automatic oscillation')
            self.alignment_snapshot('before_alignment', result, target=target, yaw_direction=direction)
            self.shift_alignment(direction)
            lateral_direction = 1 if direction > 0 else -1
        else:
            raise RuntimeError('approved doorway alignment failed; room entry stopped')
        if (self.strafe_alignment() and getattr(self.args, 'square_door', False)
                and getattr(self, 'depth', None) is not None):
            result = self.square_to_door(result)
        return result

    def square_to_door(self, result, max_turns=2):
        """After the position is centred, turn in place until the wall around the doorway looks symmetric
        (the doorway seen face-on). Depth gives only a relative left/right nearness, so only clear skews
        are corrected; a failed re-check undoes the turn and keeps the centred result."""
        import depth_sense
        for _ in range(max_turns):
            box, width = result.opening[1], result.frame.image.shape[1]
            try:
                dmap = self.depth.estimate(result.frame.image, result.frame.sequence)
            except Exception as exc:
                self.log('square_depth_failed', error=repr(exc))
                break
            skew = depth_sense.flank_asymmetry(dmap.inverse, box)
            self.log('square_check', skew=None if skew is None else round(skew, 3), doorway=box)
            if skew is None or abs(skew) < depth_sense.SQUARE_TOLERANCE:
                break
            degrees = (10 if abs(skew) < 2*depth_sense.SQUARE_TOLERANCE else 20) * (1 if skew > 0 else -1)
            self.state = self.alignment_motion_state()
            self.log('square_turn', degrees=degrees, skew=round(skew, 3))
            self.yaw(degrees)
            try:
                result = self.reacquire_door(result.opening, lateral_direction=0, alignment_check=True)
                offset = self.lateral_offset_cm(result.opening[1], result.frame.image.shape[1])
                if offset is not None and offset >= 20:
                    sign = 1 if (result.opening[1][0]+result.opening[1][2])/(2*result.frame.image.shape[1]) > .5 else -1
                    self.strafe(sign, offset)
                    result = self.reacquire_door(result.opening, lateral_direction=sign, alignment_check=True)
            except RuntimeError as exc:
                self.log('square_turn_undone', reason=str(exc))
                self.yaw(-degrees)
                return self.reacquire_door(result.opening, alignment_check=True)
        return result

    def aim_alignment(self):
        """True when the door is centred by turning toward it (align_mode 'aim') instead of the
        turn-90, step-20, turn-back shift. Turning keeps the doorway in view and avoids the heading
        error that six 90-degree turns add up."""
        return getattr(self.args, 'align_mode', 'shift') in ('aim', 'strafe')

    def strafe_alignment(self):
        """True when the drone also slides sideways toward the doorway centre (align_mode 'strafe')."""
        return getattr(self.args, 'align_mode', 'shift') == 'strafe'

    def lateral_offset_cm(self, box, width, door_width_cm=80.):
        """Sideways distance to the doorway centre, from how wide the doorway looks (a door is about
        90 cm). None when the frame cuts the box off: its width then says nothing about the distance."""
        if box[2] <= box[0] or box[0] <= 2 or box[2] >= width-2:
            return None
        error = (box[0]+box[2])/(2*width) - .5
        return min(100., abs(error)*width*door_width_cm/(box[2]-box[0]))

    def slide_to_door(self, sign, offset_cm):
        """Sideways move toward the doorway centre: RC visual servo, or the stepped SDK slide with --no-rc-align."""
        if getattr(self.args, 'rc_align', False):
            return self.rc_center_door(sign, offset_cm)
        return self.strafe_gradual(sign, offset_cm)

    def rc_center_door(self, sign, offset_cm, tolerance_cm=5., limit_s=20., max_units=8, unit_cm_s=.83):
        """Close the loop on the camera: slide sideways with RC speed, slower as the doorway centre nears.

        Every fresh detection sets the speed (proportional to the measured sideways offset, 3..12 RC units);
        a command is repeated for at most .3 s after its frame, so a stalled video or detector stops the
        drone within the lease time. Done after three fresh frames inside the tolerance. The distance moved
        is dead-reckoned from the commanded speed (about .83 cm/s per RC unit) and is an estimate."""
        import math
        from fusion_control import RcLease
        side = 'right' if sign > 0 else 'left'
        self.state = self.alignment_motion_state()
        if self.people_blocking(self.observe()[0]):
            raise RuntimeError('person in the way of the sideways move; hold and land')
        if not self.approval(f'Verify clear SIDE path: RC slide {side} to centre on the door, stops by itself '
                             f'(no ToF to the side, max {int(limit_s)}s)'):
            raise RuntimeError('visual clearance not approved')
        self.after = time.monotonic()
        lease = RcLease(self.drone.tello.send_rc_control, self.stop).start()
        began = last_t = last_seen = time.monotonic()
        last_seq, command, command_at, travelled, stable = -1, 0, 0., 0., 0
        self.log('rc_center_started', side=side, offset_cm=round(offset_cm), tolerance_cm=tolerance_cm)
        try:
            while True:
                self.check()
                now = time.monotonic()
                if now-began > limit_s:
                    raise RuntimeError('RC door centring timed out')
                if lease.error:
                    raise RuntimeError(lease.error)
                travelled += command*unit_cm_s*(now-last_t)
                last_t = now
                result = self.results.get()
                if (result is not None and result.frame.sequence != last_seq
                        and result.usable(now, self.after, min(self.args.max_age, .5))):
                    last_seq = result.frame.sequence
                    if self.people_blocking(result):
                        raise RuntimeError('person in the way of the sideways move; hold and land')
                    width = result.frame.image.shape[1]
                    matches = central_doors(result.openings or ((result.opening,) if result.opening else ()), width)
                    if len(matches) == 1:
                        last_seen = now
                        box = matches[0][1]
                        error = (box[0]+box[2])/(2*width)-.5
                        offset = self.lateral_offset_cm(box, width)
                        direction = 1 if error > 0 else -1
                        if offset is None:                  # frame cuts the box: only the direction is known
                            command, stable = 4*direction, 0
                        elif offset <= tolerance_cm:
                            command, stable = 0, stable+1
                        else:
                            command = direction*max(3, min(max_units, int(round(offset*.5))))
                            stable = 0
                        command_at = now
                        self.log('rc_center_sample', error=round(error, 3),
                                 offset_cm=None if offset is None else round(offset), command=command,
                                 frame_sequence=last_seq)
                        if stable >= 3:
                            break
                    else:
                        command, stable = 0, 0
                        if now-last_seen > 1.0:
                            # Blur or a closed-door reading while moving: stop here and let the stationary
                            # re-check in align_door decide, instead of aborting the mission.
                            self.log('rc_center_door_lost', seconds=round(now-last_seen, 1))
                            break
                if command and now-command_at < .3:
                    lease.update((int(command), 0, 0, 0), now+.12)
                else:
                    command = 0
                    lease.update((0, 0, 0, 0), now+.12)
                if self.stop.wait(.03):
                    raise RuntimeError('stop requested')
        finally:
            try:
                lease.update((0, 0, 0, 0), time.monotonic())
                lease.close()
            finally:
                self.drone.hover()
        cm = abs(travelled)
        direction = 1 if travelled > 0 else -1
        a = math.radians(self.pose[2])
        self.pose[0] += direction*cm*math.cos(a)
        self.pose[1] -= direction*cm*math.sin(a)
        if cm >= 20:                  # the SDK replay cannot move less than 20 cm; smaller slides stay in pose only
            moved = int(min(100, round(cm/10.)*10))
            self.route += [('yaw', 90*direction), ('forward', moved), ('yaw', -90*direction)]
        self.log('rc_center_done', estimated_cm=round(cm, 1), side='right' if direction > 0 else 'left',
                 physical_position='estimate_from_commanded_speed')
        self.barrier()
        return cm

    def strafe_gradual(self, sign, offset_cm, step=20):
        """Slide toward the doorway centre in the smallest SDK steps (20 cm), re-measuring after each one.

        One operator approval covers the slide (offset plus one step of slack). A re-measure that fails or
        shows the drone has passed the centre just ends the slide; align_door's own check decides what next."""
        side = 'right' if sign > 0 else 'left'
        budget = int(min(100, max(step, round(offset_cm/10.)*10)+step))
        self.state = self.alignment_motion_state()
        if self.people_blocking(self.observe()[0]):
            raise RuntimeError('person in the way of the sideways move; hold and land')
        if not self.approval(f'Verify clear SIDE path: slide {side} up to {budget}cm in {step}cm steps to centre '
                             'on the door (no ToF to the side)'):
            raise RuntimeError('visual clearance not approved')
        moved, remaining = 0, offset_cm
        while moved+step <= budget and remaining is not None and remaining >= step:
            self.strafe(sign, step, approved=True)
            moved += step
            try:
                result = self.reacquire_door(None, lateral_direction=sign, alignment_check=True)
            except RuntimeError as exc:
                self.log('strafe_gradual_remeasure_failed', error=str(exc))
                break
            box, width = result.opening[1], result.frame.image.shape[1]
            remaining = self.lateral_offset_cm(box, width)
            if ((box[0]+box[2])/(2*width) > .5) != (sign > 0):
                break                      # passed the centre
        self.log('strafe_gradual_done', moved_cm=moved, budget_cm=budget, remaining_offset_cm=remaining)
        return moved

    def strafe(self, sign, cm, approved=False):
        """Slide toward the doorway centre without turning, so the camera keeps looking at the door.
        sign +1 = right, -1 = left. There is no ToF to the side: the operator approves each slide."""
        import math
        cm = int(min(100, max(20, round(cm))))
        side = 'right' if sign > 0 else 'left'
        self.state = self.alignment_motion_state()
        if self.people_blocking(self.observe()[0]):
            raise RuntimeError('person in the way of the sideways move; hold and land')
        if not approved and not self.approval(f'Verify clear SIDE path: move {side} {cm}cm to centre on the door '
                                              '(no ToF to the side)'):
            raise RuntimeError('visual clearance not approved')
        self.after = time.monotonic()
        if self.people_blocking(self.observe()[0]):
            raise RuntimeError('person in the way of the sideways move; hold and land')
        recovery_generation = getattr(self, '_video_recovery_generation', 0)
        self.check()
        if getattr(self, '_video_recovery_generation', 0) != recovery_generation:
            raise RuntimeError('video recovered after side-path check; alignment stopped')
        (self.drone.move_right_cm if sign > 0 else self.drone.move_left_cm)(cm)
        a = math.radians(self.pose[2])
        self.pose[0] += sign*cm*math.cos(a)
        self.pose[1] -= sign*cm*math.sin(a)
        # Recorded as turn, step, turn back: the same displacement, which the route replay can reverse.
        self.route += [('yaw', 90*sign), ('forward', cm), ('yaw', -90*sign)]
        self.log('strafe_completed', side=side, commanded_cm=cm)
        self.barrier()

    def aim_at_door(self, box, width, hfov_deg=66.):
        """One in-place turn toward the doorway centre, 10..45 degrees (SDK minimum is 10)."""
        error = (box[0]+box[2])/(2*width) - .5
        degrees = max(10, min(45, round(abs(error)*hfov_deg)))
        self.state = self.alignment_motion_state()
        self.log('align_aim', error_fraction=round(error, 3), yaw_deg=degrees if error > 0 else -degrees)
        self.yaw(degrees if error > 0 else -degrees)
