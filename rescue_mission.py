"""Full supervised mission with one fine-tuned scene model (people + door + doorway).

Stage 1  corridor: take off, find an OPEN doorway on the right, align to its centre and fly
         the single 200 cm entry (corridor_runtime.Runtime logic, unchanged).
Stage 2  classroom: lower to the search height, scan for a person, approach to ~30 cm, show
         EXIT, return to ~1 m in front of the door (classroom_fusion_runtime logic), then fly through
         the doorway and along the corridor back to the takeoff point and land.

Both stages share one drone connection, one video decoder and one model. The door-state head
of the fine-tuned model is a second opinion: a 'doorway' it calls closed is never an opening.
Positions are command/telemetry estimates; nothing here certifies free space or a crossing.

Approvals are manual by default. --auto-approve advances without Enter after the runtime
check; L or Q still requests stop/landing. Manual requests time out after 15 seconds.
"""
# <드론정보>
# 드론 가드 포함 17cm(좌우), 높이는 8.5cm
#
# <서울여자대학교 제2과학관 303호>
# 복도 너비 230cm
# 한쪽 문 너비 80cm

import argparse
import math
import threading
import time
from pathlib import Path

from aperture_guard import normalize_label
from angled_cruise import wrap
from classroom_fusion_runtime import FusionRuntime
from door_state import (head_vetoes_doorway, open_doorway_candidates, DEFAULT_VETO_CONFIDENCE,
                        HEAD_MIN_DETECTOR_CONFIDENCE, HEAD_OPEN_CONFIDENCE, trim_to_open_part)
from corridor_runtime import Runtime, RETRY_AFTER_VIDEO_RECOVERY
from runtime_core import Latest, Frame, Detection, same_box, door_alignment
from safe_commands import install as install_safe_commands
from terminal_controls import ApprovalGate, TerminalControls

# Fine-tuned model (default). The previous models stay in models/backup/ for fallback:
#   models/backup/doorway_seg_yolo26n.pt   previous 5-class scene model (people/door/doorway/...)
#   models/backup/doorway_detection.pt     previous 2-class door model (closed_door/open_doorway)
DEFAULT_MODEL = 'models/best_scene_door_state.pt'
# A person seen THROUGH an open doorway (inside the room) is not an obstacle in the corridor
# unless the box is at least this tall (fraction of the frame), i.e. standing in the doorway.
# A person NOT inside a doorway box is in the corridor and starts the rescue.
PERSON_BLOCK_HEIGHT_FRACTION = .7
RANGE_LIMIT_MM = (8190, 8191, 8192)   # forward ToF 'nothing within range'
TOF_RECHECK_SECONDS = 4.0
HEADING_TOLERANCE_DEG = 6.0
VIDEO_RECOVERY_SECONDS = 3.0
VIDEO_RECOVERY_MAX_ATTEMPTS = 3
# A doorway box seen in the last few seconds still counts as "the room" for a person standing in it:
# the box comes and goes between frames while the person behind it stays.
DOOR_MEMORY_SECONDS = 2.0
# DEFAULT_MODEL = 'models/backup/doorway_seg_yolo26n.pt'


class CorridorRuntime(Runtime):
    """Stage 1 with the scene model instead of the two older detectors."""

    def __init__(self, drone, models, args):
        super().__init__(drone, models, args)
        self.approvals = ApprovalGate()
        self._video_recovery_generation = 0
        self._video_recovery_attempts = 0

    def check(self):
        try:
            return super().check()
        except RuntimeError as exc:
            if str(exc) != 'video missing or stale':
                raise
            self.wait_for_video_recovery()

    def wait_for_video_recovery(self, timeout=VIDEO_RECOVERY_SECONDS):
        """Hover only after a video stall; require a new decoded frame and AI result."""
        if self._video_recovery_attempts >= VIDEO_RECOVERY_MAX_ATTEMPTS:
            self.log('video_recovery_exhausted', attempts=self._video_recovery_attempts)
            raise RuntimeError('video repeatedly stale; movement inhibited')
        self._video_recovery_attempts += 1
        self.drone.hover()
        started = time.monotonic()
        deadline = started + timeout
        last_frame = self.frames.get()
        last_sequence = last_frame.sequence if last_frame else -1
        self.log('video_recovery_started', timeout_s=timeout, attempt=self._video_recovery_attempts,
                 last_frame_sequence=last_sequence)
        while time.monotonic() < deadline:
            if self.stop.is_set():
                raise RuntimeError('stop requested')
            if self.drone.tello.get_battery() < 30:
                raise RuntimeError('low battery')
            now = time.monotonic()
            frame, result = self.frames.get(), self.results.get()
            if (frame is not None and result is not None and frame.sequence > last_sequence
                    and frame.decoded_at > self.after
                    and 0 <= now-frame.decoded_at <= self.args.max_age
                    and result.frame.sequence > last_sequence
                    and result.usable(now, self.after, self.args.max_age)):
                super().check()
                self._video_recovery_generation += 1
                self.log('video_recovered', frame_sequence=result.frame.sequence,
                         inference_ms=round(result.inference_ms, 1),
                         waited_s=round(now-started, 2))
                return result
            self.stop.wait(.03)
        frame, result = self.frames.get(), self.results.get()
        self.log('video_recovery_timeout',
                 video_age_s=round(time.monotonic()-frame.decoded_at, 2) if frame else None,
                 inference_frame_sequence=result.frame.sequence if result else None)
        raise RuntimeError('video/AI did not recover within 3s; movement inhibited')

    def inference(self):
        last = -1
        scene = self.models['scene']
        door_conf = getattr(self.args, 'door_conf', .5)
        veto = getattr(self.args, 'door_state_veto', DEFAULT_VETO_CONFIDENCE)
        head_min = getattr(self.args, 'door_head_conf', HEAD_MIN_DETECTOR_CONFIDENCE)
        head_open = getattr(self.args, 'door_head_open', HEAD_OPEN_CONFIDENCE)
        close_fraction = getattr(self.args, 'person_block_fraction', PERSON_BLOCK_HEIGHT_FRACTION)
        next_note = next_far = next_trim = 0.
        remembered = []        # (time, box) of recent doorway candidates: the detection flickers frame to frame
        try:
            while not self.stop.is_set():
                frame = self.frames.get()
                if frame is None or frame.sequence == last:
                    self.stop.wait(.01)
                    continue
                last = frame.sequence
                start = time.monotonic()
                people, doors, diagnostics, seen, items, solids = [], [], [], [], [], []
                for result in scene(frame.image, imgsz=self.args.imgsz, verbose=False, conf=.1):
                    if result.boxes is None:
                        continue
                    states = getattr(result, 'door_states', None) or {}
                    for index, box in enumerate(result.boxes):
                        conf = float(box.conf[0])
                        name = normalize_label(result.names[int(box.cls[0])])
                        bbox = tuple(map(int, box.xyxy[0]))
                        if name in ('person', 'people'):
                            if conf >= .5:
                                seen.append(bbox)
                        elif name in ('window', 'mirror') and conf >= .5:
                            solids.append(bbox)
                        elif name in ('doorway', 'door'):
                            state = states.get(index)
                            if (name == 'door' and conf >= .5
                                    and not (state is not None and state[0] == 'open_doorway' and state[1] >= head_open)):
                                solids.append(bbox)          # a shut door leaf: not passable
                            diagnostics.append((conf, bbox, 'open doorway' if name == 'doorway' else 'closed door'))
                            items.append((name, conf, bbox, states.get(index)))
                            if (name == 'doorway' and conf >= door_conf
                                    and head_vetoes_doorway(name, states.get(index), veto)
                                    and time.monotonic() >= next_note):
                                self.log('door_state_veto', box=bbox, detector_conf=round(conf, 2),
                                         head=states.get(index))
                                next_note = time.monotonic() + 1.
                if 'open doorway' in self.args.door_labels:
                    doors = [(c, b, 'open doorway') for c, b in
                             open_doorway_candidates(items, door_conf, veto, head_min, head_open)]
                trimmed = []
                for conf, box, label in doors:
                    narrow = trim_to_open_part(box, solids)
                    if narrow != box and time.monotonic() >= next_trim:
                        self.log('open_part_trimmed', box=box, open_part=narrow, solids=solids)
                        next_trim = time.monotonic()+1.
                    trimmed.append((conf, narrow, label))
                doors = trimmed
                self.seen_people = tuple(seen)       # all confident person boxes, also those inside a doorway box
                now = time.monotonic()
                remembered = [(t, b) for t, b in remembered if now - t <= DOOR_MEMORY_SECONDS]
                remembered += [(now, door[1]) for door in doors]
                for bbox in seen:
                    inside = any(inside_box(bbox, box) for _, box in remembered)
                    tall = (bbox[3]-bbox[1]) >= close_fraction * frame.image.shape[0]
                    if inside and not tall:
                        if time.monotonic() >= next_far:
                            self.log('person_through_doorway_not_blocking', box=bbox)
                            next_far = time.monotonic() + 2.
                        continue
                    people.append(bbox)
                end = time.monotonic()
                self.results.put(Detection(frame, end, (end-start)*1000, tuple(people),
                                           max(doors, default=None), openings=tuple(doors),
                                           door_diagnostics=tuple(diagnostics)))
        except Exception as exc:
            self.error = 'INFERENCE: ' + repr(exc)
            self.stop.set()

    def telemetry_yaw(self):
        """The drone's own IMU heading in degrees (the state packet), or None."""
        read = getattr(getattr(self.drone, 'tello', None), 'get_current_state', None)
        try:
            value = read().get('yaw') if read else None
        except Exception:
            return None
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None

    def set_takeoff_height(self, target):
        if getattr(self, 'yaw0', None) is None:
            self.yaw0 = self.telemetry_yaw()      # IMU heading at takeoff = the corridor heading
        return super().set_takeoff_height(target)

    def heading_fix(self, tolerance=HEADING_TOLERANCE_DEG):
        """Turn back to the commanded heading when the IMU says the drone has wandered off it.
        Hovering drifts in yaw by itself; every 90 degree turn adds its own error. Returns degrees fixed."""
        yaw0, now = getattr(self, 'yaw0', None), self.telemetry_yaw()
        if yaw0 is None or now is None:
            return 0
        error = wrap((yaw0 + self.pose[2]) - now)      # positive: turn clockwise
        if abs(error) < tolerance:
            return 0
        degrees = int(round(abs(error)))
        (self.drone.tello.rotate_clockwise if error > 0 else self.drone.tello.rotate_counter_clockwise)(degrees)
        self.log('heading_fixed', error_deg=round(error, 1))
        self.barrier()
        return error

    def yaw(self, degrees, record=True):
        super().yaw(degrees, record)
        self.heading_fix()

    def revalidate_entry_door(self, opening):
        result = self.reacquire_door(opening, alignment_check=True)
        decision = door_alignment(result.opening[1], result.frame.image.shape[1])
        if decision != 'centered' and not (self.aim_alignment() and decision == 'small_error'):
            raise RuntimeError('door alignment changed after video/heading recovery; entry stopped')
        self.log('entry_heading_reconfirmed', decision=decision,
                 frame_sequence=result.frame.sequence)
        return result.opening

    def forward(self, distance, *args, **kwargs):
        original_state = self.state
        generation = self._video_recovery_generation
        corrected = self.heading_fix()
        # Only the FIRST hop of the entry needs the doorway to be centred in view: after that the drone is on its
        # way through and the door box is clipped or beside the view (the last flight aborted on the third hop after
        # a 6 degree heading fix: 'door alignment changed ...', 200 cm inside the room).
        revalidate = getattr(self, '_entry_revalidate', True)
        if kwargs.get('entry_aligned') and revalidate and (corrected or self._video_recovery_generation != generation):
            kwargs['required_opening'] = self.revalidate_entry_door(kwargs['required_opening'])
        for attempt in range(2):
            try:
                return super().forward(distance, *args, **kwargs)
            except RuntimeError as exc:
                text = str(exc)
                if text == RETRY_AFTER_VIDEO_RECOVERY and attempt == 0:
                    self.state = original_state
                    if kwargs.get('entry_aligned') and revalidate:
                        kwargs['required_opening'] = self.revalidate_entry_door(kwargs['required_opening'])
                    continue
                # A short reading with a known value: the heading may have wandered onto a wall, or someone
                # stepped in front. Look again for a few seconds before giving up on the corridor step.
                if (self.state != 'CORRIDOR' or not text.startswith('clearance unavailable/blocked')
                        or 'tof=None' in text or kwargs.get('approaching')):
                    raise
                self.log('corridor_front_short', error=text)
                if not self.front_cleared(distance):
                    raise
                self.heading_fix()
                return super().forward(distance, *args, **kwargs)

    def raw_tof_mm(self):
        """One forward ToF reading in mm, None when the reply is invalid."""
        parts = self.drone.tello.send_read_command('EXT tof?').strip().split()
        if len(parts) != 2 or parts[0].lower() != 'tof':
            return None
        try:
            return int(parts[1])
        except ValueError:
            return None

    def front_cleared(self, distance, seconds=TOF_RECHECK_SECONDS):
        """The forward ToF changed after the approval. A person walking past or a one-off reading
        should not end the flight: hover and re-read for a few seconds.
        Returns 'limit' (nothing in range again, 3 reads in a row), 'finite' (a real reading with
        room for the step plus the 60 cm margin) or None (still blocked)."""
        self.drone.hover()
        deadline = time.monotonic() + seconds
        streak, last = 0, None
        while time.monotonic() < deadline:
            self.check()
            last = self.raw_tof_mm()
            if last in RANGE_LIMIT_MM:
                streak += 1
                if streak >= 3:
                    return 'limit'
            else:
                streak = 0
                if last is not None and last/10 >= distance + 60:
                    return 'finite'
            self.stop.wait(.3)
        self.log('front_blocked', last_tof_mm=last, step_cm=distance, waited_s=seconds)
        return None

    def visual_clearance(self, distance, **options):
        try:
            return super().visual_clearance(distance, **options)
        except RuntimeError as exc:
            if not str(exc).startswith('ToF changed'):
                raise
            self.log('tof_changed_after_approval', error=str(exc))
            status = self.front_cleared(distance)
            if status is None:
                raise RuntimeError(f'front blocked: ToF stayed under {distance+60}cm for '
                                   f'{TOF_RECHECK_SECONDS:.0f}s after approval ({exc})') from exc
            self.after = time.monotonic()
            if status == 'finite':
                return self.observe()[0]            # real reading with room: the normal ToF path
            return super().visual_clearance(distance, **options)   # fresh checks and a new approval

    def approval(self, reason):
        """Stage-1 approval from the terminal (Enter / n / l) or the video window (Enter / N / L)."""
        self.drone.hover()
        if getattr(self.args, 'auto_approve', False):
            self.state = reason + ' | AUTO approval'
            self.check()
            self.log('approval_automatic', reason=reason)
            print(f'\n[AUTO APPROVAL] {reason}', flush=True)
            return True
        self.state = reason + ' | ENTER approve, N skip, L land'
        self.approve.clear()
        self.skip = False
        self.approvals.begin()
        print('\a\n[APPROVAL] ' + reason + '\n'
              'Press ENTER to approve | n+ENTER skip | l+ENTER stop (15s) - in this terminal or the video window\n> ',
              end='', flush=True)
        deadline = time.monotonic()+15
        try:
            while time.monotonic() < deadline:
                self.check()
                if self.approve.wait(.03):
                    return not self.skip
                if self.approvals.event.is_set():
                    self.check()  # a simultaneous stop overrides approval
                    return self.approvals.answer
            self.log('approval_timeout')
            return False
        finally:
            self.approvals.cancel()

    def guide(self, result):
        """A person in the CORRIDOR: hand over to the rescue flow (approach, EXIT, lead back).
        Returns False when the sighting is not confirmed, so the corridor patrol goes on."""
        previous = self.state
        self.state = 'PERSON IN CORRIDOR - confirming'
        target = max(result.people, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
        for again in self.observe(count=3):
            if not any(same_box(target, box) for box in again.people):
                self.log('corridor_person_unconfirmed', box=target)
                # Patrol goes on: the corridor-step safety checks only accept the CORRIDOR state.
                self.state = previous
                return False
        return self.hand_off(corridor_person=target)

    def hand_off(self, corridor_person=None):
        height = getattr(self.args, 'search_height_cm', 0)
        if height:
            self.set_takeoff_height(height)
        # Where the corridor start (and, after a room entry, the spot in front of the door) is,
        # seen from here (x east, y north, yaw clockwise from the takeoff heading; command estimates).
        x, y, yaw = self.pose
        plan = dict(start=(-x, -y), door_front=None, entry_heading=yaw, entry_cm=0)
        entry = getattr(self, 'entry_moved_cm', None) or getattr(self.args, 'room_entry_cm', 200)
        if corridor_person is None:
            a = math.radians(yaw)
            door_front = (-entry*math.sin(a), -entry*math.cos(a))
            start = getattr(self, 'entry_start', None)
            if start is not None:             # the real crossing point, also after a detour around an obstacle
                door_front = (start[0]-x, start[1]-y)
                entry = round(math.hypot(*door_front))
            plan.update(door_front=door_front, entry_cm=entry)
        hint = getattr(self, 'person_hint', None)
        if hint is not None and time.monotonic()-hint[0] <= 30:
            plan['person_hint'] = round(hint[1], 1)       # where a person was seen while entering (stage-1 yaw frame)
        self.plan = plan
        self.handoff = True
        self.log('stage1_complete_handoff', plan=plan, search_height_cm=height or None,
                 reason='person_in_corridor' if corridor_person else 'room_entered',
                 person_box=corridor_person, physical_crossing_verified=False)
        return True

    def survey_room(self, mark):
        """Entry travel done: settle at the search height and hand the flight to stage 2."""
        self.state = 'HANDOFF'
        return self.hand_off()


def inside_box(person, doorway, share=.5):
    """True when at least `share` of the person box lies inside the doorway box."""
    width = min(person[2], doorway[2]) - max(person[0], doorway[0])
    height = min(person[3], doorway[3]) - max(person[1], doorway[1])
    area = max(1, (person[2]-person[0])*(person[3]-person[1]))
    return width > 0 and height > 0 and width*height/area >= share


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', default='192.168.10.1')
    p.add_argument('--arm', action='store_true', help='without it: video and detections only, no takeoff')
    p.add_argument('--auto-approve', action='store_true',
                   help='advance both mission stages without Enter; live safety checks and L/Q stop remain active')
    p.add_argument('--model', default=DEFAULT_MODEL,
                   help='fine-tuned scene model (people, door, doorway, window, mirror + door-state head)')
    p.add_argument('--no-door-state', dest='door_state', action='store_false',
                   help='ignore the door-state head (detector classes only)')
    p.add_argument('--door-state-veto', type=float, default=DEFAULT_VETO_CONFIDENCE,
                   help='head confidence at which a "doorway" it calls closed is rejected')
    p.add_argument('--imgsz', type=int, default=416)
    p.add_argument('--max-age', type=float, default=1.0)
    p.add_argument('--door-conf', type=float, default=.5, help='doorway confidence to become an entry candidate')
    g = p.add_argument_group('stage 1: corridor and door entry')
    g.add_argument('--takeoff-height-cm', type=int, default=150, help='height after takeoff, 50..150')
    g.add_argument('--visual-clearance', action='store_true',
                   help='allow approved range-limit moves (corridor 40cm, entry up to 200cm, alignment 20cm)')
    p.add_argument('--ai-window', action='store_true',
                   help='classroom stage: also open the separate (slower) AI analysis window; '
                        'by default one video window shows the detections')
    g.add_argument('--align-mode', choices=['strafe', 'aim', 'shift'], default='strafe',
                   help='strafe: slide sideways by the distance to the doorway centre (turns toward it only '
                        'when that cannot be measured); aim: only turn toward it; shift: the old turn-90, '
                        'step-20cm, turn-back sidestep along the corridor')
    g.add_argument('--takeoff-step-cm', type=int, default=100, dest='height_step_cm',
                   help='largest single up/down move when setting the height: 100 climbs from ~80 to 150 cm in '
                        'one command (the old code used 40 cm steps)')
    g.add_argument('--entry-speed-cm-s', type=int, default=30,
                   help='speed for the single room-entry move only (10..100); 200 cm at 10 cm/s times out')
    g.add_argument('--cruise-speed-cm-s', type=int, default=10,
                   help='speed for every other corridor move (10..100)')
    g.add_argument('--no-depth', dest='depth', action='store_false',
                   help='do not use Depth Anything V2 openings as exit-door candidates')
    g.add_argument('--depth-model', default=None, help='folder with the Depth Anything V2 Small weights')
    g.add_argument('--depth-height', type=int, default=266, help='depth input height, multiple of 14')
    g.add_argument('--adaptive-entry', action='store_true',
                   help='size the entry from the doorway width (experimental: the box width is unreliable); default is the fixed --room-entry-cm')
    g.add_argument('--no-step-entry', dest='step_entry', action='store_false',
                   help='enter with one fixed move of --room-entry-cm instead of depth-checked hops')
    g.add_argument('--entry-step-cm', type=int, default=100, help='hop length of the stepped entry in cm (multiple of 10, 20..150)')
    g.add_argument('--entry-min-cm', type=int, default=90, help='no early stop before this much travel')
    g.add_argument('--entry-margin-cm', type=int, default=60, help='extra travel after the doorway wall is passed')
    g.add_argument('--entry-max-cm', type=int, default=270, help='hard cap of the stepped entry')
    g.add_argument('--rc-align', action='store_true',
                   help='centre on the door with the RC visual servo instead of the default 20 cm SDK slides')
    g.add_argument('--no-hover-lock', dest='hover_lock', action='store_false',
                   help='do not hold the sideways position by camera while waiting at the door')
    g.add_argument('--person-near-cm', type=int, default=60,
                   help='during the stepped entry a person farther than this (estimated from the box) does not stop it')
    g.add_argument('--square-door', action='store_true',
                   help='experimental: after centring, turn to face the door square-on using the depth map')
    g.add_argument('--door-width-cm', type=int, default=80, help='real doorway width (cm): sizes the entry and the sideways error while crossing')
    g.add_argument('--room-entry-cm', type=int, default=200, help='travel after alignment, 20..200 in tens')
    g.add_argument('--door-head-conf', type=float, default=HEAD_MIN_DETECTOR_CONFIDENCE,
                   help='detector confidence a door/doorway box needs when the door-state head is sure it is open')
    g.add_argument('--door-head-open', type=float, default=HEAD_OPEN_CONFIDENCE,
                   help='head confidence that counts as sure (open_doorway)')
    g.add_argument('--person-block-fraction', type=float, default=PERSON_BLOCK_HEIGHT_FRACTION,
                   help='corridor stage: a person seen through an open doorway (inside the room) is ignored unless '
                        'taller than this fraction of the frame; a person outside any doorway is a corridor rescue')
    g.add_argument('--steps', type=int, default=0, help='corridor cycles before giving up; 0 = until stopped')
    g.add_argument('--door-scan-seconds', type=float, default=3.0)
    g.add_argument('--no-corridor-return', dest='corridor_return', action='store_false',
                   help='land at the doorway (about 1 m in front of it) instead of flying back to the takeoff point')
    g.add_argument('--search-height-cm', type=int, default=0,
                   help='height to settle at inside the room before the person search (0 = keep the corridor '
                        'height, the default; else 50..150). Lowering it needs three steady downward ToF readings')
    FusionRuntime.configure_parser(p)
    for action in p._actions:  # classroom-only options that do nothing in the combined flight
        if action.dest in ('extra_up_cm', 'ground_first'):
            action.help = argparse.SUPPRESS
    return p


def validate(p, args):
    if args.corridor_return and not args.door_return:
        p.error('--no-door-return requires --no-corridor-return: exiting needs visual doorway alignment')
    if args.ground_first:
        p.error('--ground-first belongs to the classroom-only test; use classroom_fusion_runtime.py')
    if not 20 <= args.room_entry_cm <= 200 or args.room_entry_cm % 10:
        p.error('--room-entry-cm must be a multiple of 10 in 20..200')
    if args.steps < 0 or not .2 <= args.max_age <= 1.0:
        p.error('--steps must be >= 0 and --max-age .2..1.0')
    if not 50 <= args.takeoff_height_cm <= 150:
        p.error('--takeoff-height-cm must be 50..150')
    if not 20 <= args.height_step_cm <= 150:
        p.error('--takeoff-step-cm must be 20..150')
    if args.search_height_cm != 0 and not 50 <= args.search_height_cm <= 150:
        p.error('--search-height-cm must be 0 or 50..150')
    if args.imgsz < 32 or args.imgsz % 32 or not 1 <= args.door_scan_seconds <= 10:
        p.error('--imgsz must be a multiple of 32 and --door-scan-seconds 1..10')
    if not 0 < args.door_head_conf <= 1 or not 0 < args.door_head_open <= 1:
        p.error('--door-head-conf and --door-head-open must be in (0, 1]')
    if not 0 <= args.person_block_fraction <= 1:
        p.error('--person-block-fraction must be 0..1')
    if not 10 <= args.entry_speed_cm_s <= 100 or not 10 <= args.cruise_speed_cm_s <= 100:
        p.error('--entry-speed-cm-s and --cruise-speed-cm-s must be 10..100')
    if not 0 < args.door_conf <= 1 or not 0 < args.door_state_veto <= 1:
        p.error('--door-conf and --door-state-veto must be in (0, 1]')
    args.diagnostics = False
    args.door_labels = ['open doorway']
    args.door_model, args.door_imgsz = args.model, args.imgsz  # for the stage-1 diagnostics metadata
    FusionRuntime.validate_args(p, args)


def parse_args(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    validate(p, args)
    return args


def check_battery(p, args, level):
    """Refuse to take off on a battery that cannot last the whole mission (the run ends at 30%)."""
    if args.arm and isinstance(level, (int, float)) and level < args.min_battery:
        p.error(f'battery {level}% < required {args.min_battery}%: charge before flight '
                '(corridor + room + return takes most of a battery)')


def capture(drone, frames, stop, fail):
    """The single video decoder both stages read from."""
    import av
    try:
        with av.open(drone.tello.get_udp_video_address(), timeout=(5.0, 2.0)) as container:
            for seq, frame in enumerate(container.decode(video=0), 1):
                if stop.is_set():
                    break
                frames.put(Frame(seq, time.monotonic(), frame.to_ndarray(format='bgr24')))
    except Exception as exc:
        fail(repr(exc))


def answer(rt, stage, key):
    """Window keys -> the active stage's approval mechanism."""
    if key in (ord('q'), ord('l')):
        log = getattr(rt, 'log', None)
        if log:
            log('stop_requested', source='video window key', key=chr(key))
        rt.stop.set()
    elif key in (10, 13, ord('n')):
        approved = key != ord('n')
        if stage == 1:
            rt.skip = not approved
            rt.approve.set()
        else:
            token = rt.approvals.current()
            if token:
                rt.approvals.submit(token, approved)


REGION_COLORS = {'people': (0, 255, 0), 'person': (0, 255, 0), 'doorway': (0, 165, 255),
                 'door': (200, 160, 0), 'window': (255, 100, 180), 'mirror': (200, 200, 0)}


def draw_regions(cv2, display, result):
    """Cheap overlay on the live frame: boxes and labels only, no masks, no second window."""
    for region in result.regions:
        x1, y1, x2, y2 = region.box
        color = REGION_COLORS.get(region.label, (255, 255, 255))
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, f'{region.label} {region.confidence:.2f}', (x1, max(14, y1-5)), 0, .45, color, 1)


TELEMETRY_FIELDS = ('yaw', 'pitch', 'roll', 'vgx', 'vgy', 'vgz', 'agx', 'agy', 'agz', 'h', 'tof', 'baro', 'bat')


def log_telemetry(rt):
    """One 'telemetry' journal line (not printed) from the drone's state packet: the IMU heading, tilt,
    velocities and accelerations, height, downward ToF, barometer and battery. Drift can then be told apart
    from a command in the logs afterwards."""
    read = getattr(getattr(rt.drone, 'tello', None), 'get_current_state', None)
    if read is None:
        return
    try:
        state = read()
    except Exception:
        return
    if hasattr(state, 'get'):
        rt.log('telemetry', quiet=True, **{k: state.get(k) for k in TELEMETRY_FIELDS})


def run_stage(cv2, rt, stage, target, args, shared_stop, capture_error):
    """Display loop for one stage; returns when its mission ends or something stops it."""
    from door_diagnostics import draw_diagnostics
    from scene_runtime import ai_result_view
    launched, previous, count, fps, tick = False, -1, 0, 0., time.monotonic()
    next_telemetry = 0.
    while not rt.done.is_set() and not rt.stop.is_set() and not shared_stop.is_set():
        frame = rt.frames.get()
        if frame:
            if not launched:
                rt.spawn(target)
                launched = True
            if frame.sequence != previous:
                count += 1
                previous = frame.sequence
            now = time.monotonic()
            if launched and now >= next_telemetry:
                next_telemetry = now+.5
                log_telemetry(rt)
            if now-tick >= 1:
                fps, count, tick = count/(now-tick), 0, now
            display = frame.image.copy()
            result = rt.results.get()
            status = f'stage {stage} | decode FPS {fps:.1f} age {(now-frame.decoded_at)*1000:.0f}ms'
            if result:
                status += f' | AI {result.inference_ms:.0f}ms result age {(now-result.frame.decoded_at)*1000:.0f}ms'
                if stage == 1:
                    if result.usable(now, rt.after, args.max_age):
                        draw_diagnostics(display, result.door_diagnostics)
                        for box in result.people:
                            cv2.rectangle(display, box[:2], box[2:], (0, 255, 0), 2)
                        if result.opening:
                            box = result.opening[1]
                            cv2.rectangle(display, box[:2], box[2:], (0, 165, 255), 2)
                elif getattr(args, 'ai_window', False):
                    cv2.imshow('TT premain - AI source frame (delayed)',
                               ai_result_view(cv2, result, now, rt.after, args.max_age))
                elif result.usable(now, rt.after, args.max_age):
                    draw_regions(cv2, display, result)
            cv2.putText(display, status, (10, 25), 0, .42, (255, 255, 255), 1)
            cv2.putText(display, rt.state, (10, 50), 0, .45, (0, 255, 255), 1)
            cv2.imshow('TT premain - latest decoded video', display)
            sense = getattr(rt, 'depth', None)
            last = sense.last if sense is not None else None
            if last is not None:            # last computed map only: the model runs while hovering, never here
                import depth_sense
                if getattr(rt, '_depth_shown', (None,))[0] is not last:
                    rt._depth_shown = (last, depth_sense.render(last))
                view = rt._depth_shown[1].copy()
                cv2.putText(view, f'depth (not live) {now-last.finished_at:.0f}s old | green = far opening', (6, 20),
                            0, .5, (255, 255, 255), 1)
                cv2.imshow('TT depth - last computed', view)
        answer(rt, stage, cv2.waitKey(1) & 255)
        time.sleep(.01)
    rt.stop.set()
    for thread in rt.threads:
        thread.join(timeout=35)


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    validate(p, args)
    import cv2
    from ultralytics import YOLO
    from drone.controller import DroneController
    from door_diagnostics import DiagnosticWriter
    from door_state import load_door_state_scene
    try:
        scene = load_door_state_scene(args.model, YOLO, use_head=args.door_state)
    except ValueError as exc:
        p.error(str(exc))
    print('Scene model:', args.model, '| classes:', scene.names)
    print('Door-state head:', 'ON' if scene.has_head else 'OFF (detector classes only)')
    drone = DroneController('A', args.host)
    rt1, rt2 = CorridorRuntime(drone, {'scene': scene}, args), FusionRuntime(drone, {'scene': scene}, args)
    frames, shared_stop, capture_error = Latest(), threading.Event(), []
    rt1.frames = rt2.frames = frames
    if args.depth:
        try:
            import depth_sense
            sense = depth_sense.DepthSense(args.depth_model or depth_sense.DEFAULT_MODEL_DIR, args.depth_height)
            if not sense.available:
                raise FileNotFoundError('weights missing; run python download_depth_model.py')
            sense.load()
            rt1.depth = rt2.depth = sense
            print('Depth Anything V2: ON (exit-door fallback)')
        except Exception as exc:
            print('!' * 70)
            print('Depth Anything V2: OFF -> no depth window, no depth-based entry stop/exit fallback.')
            print('  reason:', exc)
            print('  fix: git lfs install && git lfs pull   (or: python download_depth_model.py)')
            print('!' * 70)
    rt2.approvals = rt1.approvals          # one gate: the terminal answers whichever stage is asking
    active = [rt1]
    # A motion command with no reply may already have run: log it, never send it twice.
    install_safe_commands(drone.tello, lambda command: active[0].log('command_ack_lost', command=command,
                                                                      repeated=False))

    class ActiveStop:                       # terminal 'l' / Ctrl+C stops the stage that is flying
        def set(self):
            active[0].log('stop_requested', source='terminal (l, q or Ctrl+C)')
            active[0].stop.set()

        def is_set(self):
            return shared_stop.is_set()

        def wait(self, seconds):
            return shared_stop.wait(seconds)

    def fail(error):
        capture_error.append(error)
        shared_stop.set()
        rt1.stop.set()
        rt2.stop.set()

    Path('logs').mkdir(exist_ok=True)
    diagnostic_directory = Path('logs') / ('door_diagnostics_' + str(time.time_ns()))
    rt1.diagnostics = DiagnosticWriter(diagnostic_directory)
    try:
        drone.connect()
        try:
            level = drone.tello.get_battery()
        except Exception:
            level = None
        check_battery(p, args, level)
        drone.tello.streamon()
        with open(Path('logs') / ('mission_'+str(time.time_ns())+'.jsonl'), 'x', encoding='utf-8') as journal:
            rt1.journal = rt2.journal = journal
            threading.Thread(target=capture, args=(drone, frames, shared_stop, fail), daemon=True).start()
            rt1.spawn(rt1.inference)
            terminal = TerminalControls(rt1.approvals, ActiveStop(), shared_stop,
                                        stop_on_eof=not args.auto_approve)
            threading.Thread(target=terminal.run, daemon=True).start()
            if args.auto_approve:
                print('Automatic stage approval ON; L/Q=stop+land (terminal or video window)')
            else:
                print('Approvals: ENTER=approve  N=skip  L/Q=stop+land  (terminal or video window)')
            run_stage(cv2, rt1, 1, rt1.mission, args, shared_stop, capture_error)
            if getattr(rt1, 'handoff', False) and not rt1.error and not shared_stop.is_set():
                rt1.log('stage2_start')
                rt2.after = time.monotonic()
                rt2.corridor_plan = getattr(rt1, 'plan', None)
                active[0] = rt2
                rt2.spawn(rt2.inference)
                run_stage(cv2, rt2, 2, rt2.mission_from_entry, args, shared_stop, capture_error)
            shared_stop.set()
            rt1.journal = rt2.journal = None
        for rt in (rt1, rt2):
            if rt.error:
                print('STOP:', rt.error)
        if capture_error:
            print('CAPTURE:', capture_error[0])
    finally:
        shared_stop.set()
        rt1.stop.set()
        rt2.stop.set()
        try:
            drone.close()
        finally:
            rt1.diagnostics.close()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
