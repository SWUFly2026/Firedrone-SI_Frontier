"""Supervised TT experiment: independent display, perception and mission workers.

Route records are COMMAND ESTIMATES, never a claim of measured localization.
Unknown clearance aborts motion. No monocular-image-only obstacle detours.
"""
import argparse
import json
import threading
import time
from pathlib import Path

from runtime_core import Latest, Frame, Detection, centered, same_box, clearance_ok, inverse_route
from terminal_controls import ApprovalGate, TerminalControls
from angled_cruise import AngledCruise, VelocityMeter, distance_budget, wrap
from aperture_guard import assess_entry
from single_scene_model import load_scene_model, infer_scene
from matrix_protocol import matrix_ack_ok

TAKEOFF_EXTRA_UP_CM = 45
MOTION_MAX_AGE = .5


def draw_aperture_overlay(cv2, display, result, now, after, max_age):
    import numpy as np
    for region in result.regions:
        if region.label not in ('door','doorway','window','mirror'):
            continue
        color = (0,165,255) if region.label=='door' else (255,255,0) if region.label=='doorway' else (180,100,255)
        box = region.box
        cv2.rectangle(display,box[:2],box[2:],color,2)
        text = f'{region.label} {region.confidence:.2f} - NOT CLEARED'
        cv2.putText(display,text,(box[0],max(90,box[1]-8)),0,.45,color,1)
    assessment = assess_entry(result,now,after,min(max_age,MOTION_MAX_AGE))
    if assessment.target and assessment.boundary:
        contour = np.array(assessment.boundary,dtype=np.int32).reshape(-1,1,2)
        cv2.polylines(display,[contour],True,(255,255,0),2)
        cv2.drawMarker(display,assessment.target,(255,255,0),cv2.MARKER_CROSS,16,2)
    cv2.putText(display,'ENTRY BLOCKED: '+assessment.reason,(10,75),0,.43,(0,165,255),1)


def ai_result_view(cv2, result, now, after, max_age):
    # Never paint old coordinates onto the latest camera image.
    display = result.frame.image.copy()
    age = now-result.frame.decoded_at
    status = f'AI source #{result.frame.sequence} | compute {result.inference_ms:.0f}ms | age {age*1000:.0f}ms'
    cv2.putText(display,status,(10,25),0,.42,(255,255,255),1)
    cv2.putText(display,'DELAYED ANALYSIS VIEW - NOT LIVE VIDEO',(10,50),0,.45,(0,255,255),1)
    if result.usable(now,after,min(max_age,MOTION_MAX_AGE)):
        for box in result.people:
            cv2.rectangle(display,box[:2],box[2:],(0,255,0),2)
            cv2.putText(display,'person',(box[0],max(90,box[1]-8)),0,.45,(0,255,0),1)
        draw_aperture_overlay(cv2,display,result,now,after,max_age)
    else:
        cv2.putText(display,'STALE AI - boxes hidden / motion blocked',(10,75),0,.43,(0,0,255),1)
    return display


class Runtime:
    def __init__(self, drone, models, args):
        self.drone, self.models, self.args = drone, models, args
        self.frames, self.results = Latest(), Latest()
        self.stop, self.done = threading.Event(), threading.Event()
        self.approvals = ApprovalGate()
        self.state = 'PREVIEW'
        self.error = None
        self.capture_error = None
        self.route = []
        self.after = time.monotonic()
        self.threads = []
        self.container = None
        self.pose = [0.0, 0.0, 0.0]
        self.journal = None
        self.log_lock = threading.Lock()
        self.measurement = None
        self.measurement_counter = 0
        self.range_status = 'ToF waiting'
        self.snapshots = None

    def request_snapshot(self):
        if self.snapshots is None:
            print('[SNAPSHOT] not enabled; use --snapshot-dir without --arm')
            return
        print('[SNAPSHOT] '+self.snapshots.request(self.frames.get(),armed=self.args.arm))

    def log(self, event, quiet=False, **data):
        record = dict(time=time.time(), monotonic=time.monotonic(), event=event, state=self.state,
                      command_pose_cm_deg=list(self.pose), **data)
        line = json.dumps(record, ensure_ascii=False)
        if not quiet:
            print(line)
        with self.log_lock:
            if self.journal and not self.journal.closed:
                self.journal.write(line + '\n')
                self.journal.flush()

    def mark_measurement(self, command):
        if command == 'b' and self.measurement is None:
            self.measurement_counter += 1
            self.measurement = self.measurement_counter
            self.log('measurement_begin', measurement=self.measurement)
        elif command == 'e' and self.measurement is not None:
            self.log('measurement_end', measurement=self.measurement)
            self.measurement = None
        else:
            print('[MEASUREMENT] b=begin (once), e=end; no flight command sent.')

    def spawn(self, target, *args):
        def run_worker():
            try:
                target(*args)
            except Exception as exc:
                self.error = f'WORKER {target.__name__}: {exc!r}'
                self.stop.set()
                self.log('worker_abort',error=self.error)
        thread = threading.Thread(target=run_worker, daemon=True)
        self.threads.append(thread)
        thread.start()

    def start_sensor_monitor(self):
        from sensor_diagnostics import monitor
        self.spawn(monitor,self)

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
            if set(self.models) != {'scene'}:
                raise ValueError('inference requires exactly one scene model')
            while not self.stop.is_set():
                frame = self.frames.get()
                if frame is None or frame.sequence == last:
                    self.stop.wait(.01)
                    continue
                last = frame.sequence
                result = infer_scene(self.models['scene'],frame,self.args.imgsz)
                self.results.put(result)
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
                    result.usable(time.monotonic(), self.after, min(self.args.max_age,MOTION_MAX_AGE))):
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

    def forward(self, distance, record=True, approaching=False):
        import math
        result = self.observe()[0]
        if result.people and not approaching:
            raise RuntimeError('person in movement view; hold and land')
        self.check()
        tof = self.drone.read_tof_cm()
        # 1 m person standoff, smaller margin only on empty-space travel.
        if not clearance_ok(tof, distance, 100 if approaching else 60):
            raise RuntimeError(f'clearance unavailable/blocked: tof={tof}, step={distance}')
        self.check()
        if not result.usable(time.monotonic(),self.after,min(self.args.max_age,MOTION_MAX_AGE)):
            raise RuntimeError('inference expired during ToF query')
        self.drone.move_forward_cm(distance)
        a = math.radians(self.pose[2])
        self.pose[0] += distance*math.sin(a)
        self.pose[1] += distance*math.cos(a)
        if record:
            self.route.append(('forward', distance))
        self.log('forward_completed', commanded_cm=distance, tof_cm=tof)
        self.barrier()

    def approval(self, reason):
        self.drone.hover()
        if getattr(self.args, 'auto_approve', False):
            self.state = reason + ' | AUTO approval'
            self.check()
            self.log('approval_automatic', reason=reason)
            print(f'\n[AUTO APPROVAL] {reason}', flush=True)
            return True
        self.state = reason + ' | approve in TERMINAL'
        self.approvals.begin()
        print(f'\n[APPROVAL] {reason}\n'
              'TERMINAL: Enter=approve | n+Enter=skip | l/q+Enter=stop (15s)\n> ',
              end='', flush=True)
        deadline = time.monotonic()+15
        try:
            while time.monotonic() < deadline:
                self.check()
                if self.approvals.event.wait(.03):
                    self.check()  # a simultaneous stop overrides approval
                    return self.approvals.answer
            self.log('approval_timeout')
            return False
        finally:
            self.approvals.cancel()

    def replay_to(self, mark):
        self.state = 'RETURN_COMMAND_ROUTE'
        actions = list(self.route[mark:])
        for kind, value in inverse_route(actions):
            if kind == 'yaw':
                self.yaw(value, record=False)
            elif kind == 'rc_forward':
                self.rc_translation(value, bearing=0, record=False, detect_doors=False)
            else:
                self.forward(value, record=False)
        del self.route[mark:]
        self.log('route_replayed', localization='unverified_command_estimate')

    def cruise_guard(self, detect_doors=True):
        self.check()
        result = self.results.get()
        if not result or not result.usable(time.monotonic(), self.after,
                                          min(self.args.max_age, .5)):
            raise RuntimeError('cruise vision stale; stop RC')
        if result.people:
            return 'person'
        # Detection absence is NOT free-space proof; this is an extra veto.
        if result.obstacles:
            return 'object'
        if detect_doors and result.opening:
            width = result.frame.image.shape[1]
            box = result.opening[1]
            if (box[0]+box[2])/2 >= width*.5:
                return 'door'
        if detect_doors:
            # A door leaf may stop the experiment, but never becomes an entry
            # goal. Do not silently drive on just because it is not a doorway.
            width = result.frame.image.shape[1]
            if any(r.label=='door' and (r.box[0]+r.box[2])/2 >= width*.5
                   for r in result.regions):
                return 'door'
        return None

    def rc_translation(self, distance, bearing=-45, record=True, detect_doors=True,
                       heading=None):
        import math
        self.observe()
        meter = VelocityMeter(self.drone.tello)
        yaw, _ = meter.prime()
        if heading is None:
            heading = yaw
        cruise = AngledCruise(
            self.drone.tello.send_rc_control, meter.sample,
            lambda: self.cruise_guard(detect_doors), self.drone.read_tof_cm)
        self.state = 'ANGLED_CRUISE' if bearing else 'RC_RETURN'
        try:
            reason = cruise.run(distance, heading, bearing)
        except Exception:
            self.log('rc_motion_uncertain', estimated_path_cm=cruise.travelled)
            raise  # partial motion cannot authorize autonomous route replay
        if cruise.travelled > 0:
            if record:
                self.route.append(('rc', (bearing, cruise.travelled)))
            a = math.radians(self.pose[2]+bearing)
            self.pose[0] += cruise.travelled*math.sin(a)
            self.pose[1] += cruise.travelled*math.cos(a)
        self.log('rc_segment_stopped', reason=reason,
                 estimated_path_cm=cruise.travelled, max_budget_cm=distance,
                 distance_quality='velocity_norm_estimate_not_position')
        self.barrier()
        if not detect_doors and reason != 'distance_limit':
            raise RuntimeError('return interrupted: '+reason)
        return reason

    def angled_segment(self):
        self.state = 'FRONT_CHECK'
        result = self.observe()[0]
        if result.people:
            self.guide(result)
            return True
        if result.obstacles:
            raise RuntimeError('object in frontal view; angled segment blocked')
        budget = distance_budget(self.drone.read_tof_cm())
        base_yaw, _ = VelocityMeter(self.drone.tello).prime()
        self.log('front_budget', maximum_cm=budget, requested_maximum_cm=100)
        self.yaw(45)
        reason = self.rc_translation(budget, heading=wrap(base_yaw+45))
        if reason == 'object':
            raise RuntimeError('object observed while cruising')
        if reason == 'person':
            current = self.observe()[0]
            if not current.people:
                raise RuntimeError('person lost after cruise stop')
            self.guide(current)
            return True
        if reason == 'door':
            self.room()  # stationary assessment only; no bbox-based steering
            raise RuntimeError('doorway entry unverified; end experiment without blind transit')
        delta = (self.pose[2]-self.corridor_heading+180) % 360-180
        while abs(delta) >= 10:
            turn = min(90, abs(delta))
            self.yaw(-turn if delta > 0 else turn)
            delta = (self.pose[2]-self.corridor_heading+180) % 360-180
        return False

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
        if not matrix_ack_ok(response):
            raise RuntimeError('matrix acknowledgement failed: '+repr(response))
        self.log('matrix_ack', response=response)
        if not self.approval('Confirm person understands FOLLOW'):
            raise RuntimeError('guidance not acknowledged')
        self.replay_to(0)
        self.log('returned_to_start_estimate', person_exit_verified=False)

    def room(self):
        self.state = 'APERTURE_CHECK - ENTRY DISABLED'
        self.drone.hover()
        self.barrier()  # discard every result captured before settling
        samples = self.observe(count=3)
        assessment = assess_entry(samples[-1],time.monotonic(),self.after,
                                  min(self.args.max_age,MOTION_MAX_AGE))
        self.log('room_entry_blocked',reason=assessment.reason,
                 image_target=assessment.target,metric_clearance_verified=False)
        return False

    def mission(self):
        airborne = False
        try:
            if not self.args.arm:
                self.state = 'PREVIEW ONLY'
                self.stop.wait()
                return
            self.observe()
            if not self.approval('TAKEOFF then +45cm ascent; verify overhead clearance'):
                return
            airborne = True  # also try landing if takeoff acknowledgement fails
            self.drone.takeoff()
            self.drone.tello.set_speed(10)
            self.state = 'TAKEOFF_ASCENT'
            self.check()
            self.drone.move_up_cm(TAKEOFF_EXTRA_UP_CM)
            self.log('takeoff_ascent_completed', extra_up_cm=TAKEOFF_EXTRA_UP_CM)
            self.barrier()
            self.corridor_heading = self.pose[2]
            for _ in range(self.args.steps):
                if self.args.corridor_mode == 'angled':
                    if self.angled_segment():
                        return
                    continue
                self.state = 'CORRIDOR'
                result = self.observe()[0]
                if result.people:
                    self.guide(result)
                    return
                self.forward(40)
                self.state = 'RIGHT_INSPECTION'
                self.yaw(90)
                samples = self.observe(count=3)
                doors = [r.opening for r in samples if r.opening]
                confirmed = (len(doors) >= 2 and same_box(doors[-1][1], doors[-2][1]))
                # All three samples belong to THIS stationary right heading.
                self.log('right_confirm', votes=len(doors), confirmed=confirmed)
                if confirmed:
                    self.room()
                    raise RuntimeError('doorway entry unverified; end experiment without blind transit')
                self.yaw(-90)
            self.replay_to(0)
        except Exception as exc:
            self.error = repr(exc)
            self.log('mission_abort', error=self.error)
        finally:
            if airborne:
                self.state = 'LANDING'
                try:
                    self.drone.land()
                except Exception as exc:
                    self.log('landing_unconfirmed', error=repr(exc))
            self.done.set()


def main(runtime_type=Runtime):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='192.168.10.1')
    p.add_argument('--arm', action='store_true')
    p.add_argument('--diagnostics', action='store_true', help='grounded sensors/video only; no AI or flight')
    p.add_argument('--snapshot-dir', type=Path, help='opt-in raw PNG collection using terminal s+Enter; grounded only')
    p.add_argument('--steps', type=int, default=3, help='maximum corridor segments')
    p.add_argument('--corridor-mode', choices=['angled', 'step-scan'], default='angled',
                   help='angled: face right 45 degrees while translating along corridor')
    p.add_argument('--imgsz', type=int, default=320)
    p.add_argument('--max-age', type=float, default=1.0)
    p.add_argument('--model','--door-model', dest='scene_model', default='models/best_scene_door_state.pt',  # previous: models/backup/doorway_seg_yolo26n.pt
                   help='single local people + door + doorway segmentation model')
    p.add_argument('--door-labels', nargs='+', default=['doorway'],
                   help='legacy option; only doorway is accepted, never door/window/mirror')
    if hasattr(runtime_type,'configure_parser'):
        runtime_type.configure_parser(p)
    args = p.parse_args()
    if hasattr(runtime_type,'validate_args'):
        runtime_type.validate_args(p,args)
    if args.diagnostics and args.arm:
        p.error('--diagnostics cannot be combined with --arm')
    if args.snapshot_dir is not None and args.arm:
        p.error('--snapshot-dir cannot be combined with --arm; grounded collection only')
    if args.door_labels != ['doorway']:
        p.error('--door-labels must be doorway; door leaves cannot authorize entry')
    if not 1 <= args.steps <= 20 or not .2 <= args.max_age <= 1.0:
        p.error('steps must be 1..20; max-age must be .2..1.0 seconds')
    import cv2
    from drone.controller import DroneController
    models = {}
    if not args.diagnostics:
        from ultralytics import YOLO
        try:
            models['scene'] = load_scene_model(args.scene_model,YOLO)
        except ValueError as exc:
            p.error(str(exc))
        print('Single scene model:',args.scene_model,'classes:',models['scene'].names)
        print('No separate YOLOv8 person model. Furniture detection is not provided by the 5-class model.')
    drone = DroneController('A', args.host)
    rt = runtime_type(drone, models, args)
    try:
        drone.connect()
        drone.tello.streamon()
        Path('logs').mkdir(exist_ok=True)
        log_path = Path('logs') / ('mission_'+str(time.time_ns())+'.jsonl')
        print('Measurement log:', log_path.resolve())
        with open(log_path, 'x', encoding='utf-8') as journal:
            rt.journal = journal
            rt.log('session_begin', diagnostics=args.diagnostics, armed=args.arm,
                   runtime=runtime_type.__name__,
                   inference_mode='single_scene' if models else 'no_ai',
                   timestamp_basis='local decode/state observation; not exposure/hardware timestamps')
            rt.spawn(rt.capture)
            from sensor_diagnostics import grounded_ranges
            rt.start_sensor_monitor()
            if args.diagnostics:
                rt.state = 'GROUNDED DIAGNOSTICS - NO FLIGHT / NO AI'
                rt.spawn(lambda: grounded_ranges(rt))
            else:
                rt.spawn(rt.inference)
            if args.snapshot_dir is not None:
                from preview_snapshots import PreviewSnapshots
                rt.snapshots = PreviewSnapshots(args.snapshot_dir,rt.stop)
                rt.spawn(rt.snapshots.run)
                print('Opt-in raw snapshots:',args.snapshot_dir.resolve(), '| s+Enter saves ONE image. No uploads.')
            terminal = TerminalControls(rt.approvals, rt.stop, rt.done, rt.mark_measurement,rt.request_snapshot)
            threading.Thread(target=terminal.run, daemon=True).start()
            print('Approvals are in the TERMINAL. Type l or q then Enter to stop.', flush=True)
            print('Measurement: b+Enter begins a numbered interval; e+Enter ends it. No video is saved.')
            # Wait for actual decode before mission startup, while window runs.
            launched, previous, count, fps, tick = False, -1, 0, 0., time.monotonic()
            while not rt.done.is_set() and not rt.stop.is_set():
                frame = rt.frames.get()
                if frame:
                    if not launched and not args.diagnostics:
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
                        cv2.imshow('TT v2 - AI source frame (delayed)',
                                   ai_result_view(cv2,result,now,rt.after,args.max_age))
                    cv2.putText(display, status, (10,25), 0, .42, (255,255,255), 1)
                    cv2.putText(display, rt.state, (10,50), 0, .45, (0,255,255), 1)
                    if args.diagnostics:
                        cv2.putText(display, rt.range_status, (10,75), 0, .45, (0,255,255), 1)
                    else:
                        cv2.putText(display,'LIVE VIDEO - detections in separate AI window',
                                    (10,75),0,.43,(0,255,255),1)
                    cv2.imshow('TT v2 - latest decoded video', display)
                key = cv2.waitKey(1) & 255
                if key in (ord('q'), ord('l')):
                    rt.stop.set()
                time.sleep(.01)
            rt.stop.set()
            for thread in rt.threads:
                thread.join(timeout=35)
            with rt.log_lock:
                rt.journal = None
        if rt.error or rt.capture_error:
            print('STOP:', rt.error, rt.capture_error)
    finally:
        rt.stop.set()
        drone.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
