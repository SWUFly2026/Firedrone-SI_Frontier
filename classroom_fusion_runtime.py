"""Opt-in calibrated camera/ToF + RC approach experiment; never blind replay.

Default: grounded diagnostic, no takeoff / RC / EXIT commands. Armed mode needs
measured calibration, stationary participant, cleared space, terminal approvals.
Return uses calibrated velocity/heading dead reckoning, not timed RC replay.
An uncertain return aborts and attempts landing in the cleared current area.
"""
from pathlib import Path
import math
import time
from classroom_person_runtime import ClassroomRuntime
from scene_runtime import main, MOTION_MAX_AGE
from person_readiness import PersonReadiness
from far_approach import FarApproachPolicy, AimController, HANDOFF_CM, HFOV_DEG, pick_target, hazard_from
from runtime_core import same_box
from door_alignment import DoorAlignment
from exit_guidance import ExitDoorGuidance, ExitDoorSearchUncertain
from angled_cruise import wrap
from person_fusion import PersonFusion,ApproachPolicy,load_calibration,default_calibration
from person_height import focal_px
import depth_sense
from fusion_control import ToFPoller,RcLease
from fusion_route import RouteTracker
from final_approach import FinalApproachPolicy,hard_min_cm
from person_height import (ud_command, box_distance_cm, target_height_cm, ud_for_target,
                           CLIMB_ABOVE_START_CM)


RETURN_CLEARANCE_CM=75     # was 60: the drone still coasts ~15 cm after the stop command (ToF 57 -> 42 cm in a flight)
MAX_AVOIDS=3
STALL_FORWARD_UNITS=8     # a forward command of at least this many RC units ...
STALL_SPEED_CM_S=2.       # ... that the telemetry shows as no motion ...
STALL_SECONDS=2.5         # ... for this long (summed) means the drone is pressing against something
FINAL_LOST_BEAM_CM=40     # ToF lost the person within this many cm of the standoff (30+40=70 cm) while standing still and with the person in view: signal from here
VIDEO_STALL_LIMIT_S=4.0     # the global check tolerates a video stall this long; the RC loops hold still meanwhile
DOOR_ASSIST_MIN_BATTERY=40   # the doorway camera is optional: spend no battery on it below this
WALL_AT_GOAL_CM=30       # FINAL goal (takeoff point): a wall under 60cm ahead only counts as 'arrived' this close; farther away the
                         # drone detours around it toward the goal (run_with_avoidance)
WALL_AT_DOOR_CM=30       # the door-crossing leg: same strict limit as the final goal (an intermediate spot, but no looser)
AVOID_CLEAR_CM=100        # a side counts as free when the front ToF reads at least this
AVOID_HOP_CM=50
AVOID_SPAN_DEG=60        # scan +-60 deg ...
AVOID_STEP_DEG=20        # ... every 20 deg (SDK rotation needs >=10)
AVOID_WIDE_SPAN_DEG=100  # when the goal's direction is known: also look sideways (the way along a corridor)
AVOID_SINGLE_CLEAR_CM=200  # a lone free reading counts only when wide open
AVOID_CLIMB_CM=30       # at most ONE climb: there is no ceiling sensor
DOOR_STOP_WIDTH_FRACTION=.6   # doorway box this wide ~ 1.1m from a 90cm door (66 deg HFOV)
DOOR_PRIOR_TOLERANCE_DEG=75


class ReturnBlocked(RuntimeError):
    def __init__(self,reason,toward=None):
        super().__init__('return blocked: '+reason)
        self.reason=reason
        self.toward=toward     # direction of the goal relative to the current heading, degrees (clockwise +)


def near_obstacle(sample):
    """A real reading closer than the return clearance (not None/NaN/out-of-range)."""
    return (sample is not None and sample.cm is not None and math.isfinite(sample.cm)
            and sample.cm<RETURN_CLEARANCE_CM)


def doorway_boxes(result,min_conf=.5):
    """Confident 'doorway' (opening, not the door leaf) boxes, largest first."""
    found=[(r.confidence,tuple(r.box)) for r in result.regions
           if r.label=='doorway' and r.confidence>=min_conf]
    return sorted(found,key=lambda f:-(f[1][2]-f[1][0])*(f[1][3]-f[1][1]))


def open_cm(cm):
    """How open a ToF reading is: inf (nothing in range) is the widest; invalid readings count as blocked."""
    return -1. if cm is None else 1e9 if not math.isfinite(cm) else float(cm)


def fmt_cm(cm):
    """ToF samples may be None (invalid reply) or inf (out of range): never format them blindly."""
    if cm is None: return 'n/a'
    if not math.isfinite(cm): return 'inf'
    return f'{cm:.0f}'


class FusionRuntime(ExitDoorGuidance, DoorAlignment, ClassroomRuntime):
    def check(self):
        # Report the tracker's real error first: it also sets the shared stop event, which
        # used to surface only as a generic 'stop requested'.
        tracker=getattr(self,'tracker',None)
        if tracker and tracker.error: raise RuntimeError('route tracker: '+tracker.error)
        # The base check ends the flight when the newest video frame is older than --max-age (1 s). Every
        # RC loop here already refuses to MOVE on a stale image (it holds at zero and gives up after a
        # few seconds), so one short stall of the video link must not land the drone on its own.
        if self.stop.is_set(): raise self.stop_error('stop requested')
        frame=self.frames.get()
        age=None if frame is None else time.monotonic()-frame.decoded_at
        if age is None or age>max(self.args.max_age,VIDEO_STALL_LIMIT_S): raise RuntimeError('video missing or stale')
        if age>self.args.max_age and time.monotonic()>=getattr(self,'_next_stall_log',0):
            self._next_stall_log=time.monotonic()+2.
            self.log('video_stall',quiet=True,age_s=round(age,2))
        level=self.battery_level()
        if level is not None and level<30: raise RuntimeError('low battery')
        self.altitude_guard()

    def track(self,worker):
        """Remember the helper threads (ToF poller, RC sender) so a stop can be explained."""
        self.workers=(getattr(self,'workers',[])+[worker])[-6:]
        return worker

    def stop_error(self,default):
        """Why the stop flag is up. The route tracker, the RC sender and the other workers raise it on their
        own when they fail; the plain 'operator stop' text used to hide which one it was."""
        for name,worker in [('route tracker',getattr(self,'tracker',None))]+[('helper',w) for w in getattr(self,'workers',[])]:
            error=getattr(worker,'error',None)
            if error: return RuntimeError(f'stopped by {name} error: {error}')
        error=getattr(self,'error',None)
        if error: return RuntimeError(f'stopped after worker error: {error}')
        return RuntimeError(default)

    def with_person_height(self,command,box,image_shape,tof_cm=None,hold_forward=True):
        """Up/down channel that brings the drone to the person's upper-chest height (RC units, + = up).

        The target is an absolute height in cm computed from the person's box (head top, distance, camera tilt),
        smoothed over the last frames and compared with the telemetry height; without a telemetry height or a
        usable box top it falls back to the image-row servo."""
        now=time.monotonic()
        if box is None or command[2] or not getattr(self.args,'person_height',True):
            if now-getattr(self,'_height_seen_at',now)>3:
                self._height_ceiling=None; self._height_target=None; self._height_hold_used=0.
            self._height_hold_since=None
            return command
        self._height_seen_at=now
        try: height=self.drone.tello.get_current_state().get('h')
        except Exception: height=None
        height=height if isinstance(height,(int,float)) else None
        if height is not None and getattr(self,'_height_ceiling',None) is None:
            self._height_ceiling=height+CLIMB_ABOVE_START_CM
        raw=target_height_cm(box,image_shape,height,tof_cm)
        if raw is not None:
            old=getattr(self,'_height_target',None)
            self._height_target=raw if old is None else .6*old+.4*raw        # smoothing: the distance is +-40 %
            ud=ud_for_target(self._height_target,height,getattr(self,'_height_ceiling',None))
        elif height is not None and getattr(self,'_height_target',None) is not None:
            # The head is out of the top of the frame (person close): keep flying to the last target. The image
            # fallback would read 'head not visible' as 'climb', which lifted the drone away from a target below it.
            ud=ud_for_target(self._height_target,height,getattr(self,'_height_ceiling',None))
        elif height is None:
            ud=ud_command(box,image_shape[0],image_shape[1],height,tof_cm)
        else:
            ud=0
        # The forward ToF beam passes over a seated person (it only read at 66 cm in a real flight): while the
        # ToF is blind the box distance limits the forward speed, and inside 110 cm the drone does not close in at
        # all until the height has come down and the beam reads the person (no time limit: that is the point).
        blind=tof_cm is None or not math.isfinite(tof_cm)
        seen_cm=box_distance_cm(box,image_shape)
        blind_near=blind and seen_cm<=110
        forward=command[1]
        if blind and forward:
            # No ToF: the box distance caps the speed, but never below 10 units: rc 5 did not move the drone at all
            # in the last flight (travelled 0 cm in 26 s).
            forward=min(forward,16 if seen_cm<=150 else 20 if seen_cm<=250 else forward)
            if seen_cm<=70:
                # The box says the person is within 70 cm and the beam still does not read: wait for the height to
                # bring the beam onto them, but never longer than 4 s (the estimate is +-40 %), then creep on.
                since=getattr(self,'_blind_close_since',None)
                if since is None: self._blind_close_since=since=now
                forward=0 if now-since<4. else 10
            else:
                self._blind_close_since=None
        if not ud and not blind_near:
            self._height_hold_since=None
            return (command[0],forward,command[2],command[3])
        last=getattr(self,'_height_last_call',now)
        self._height_last_call=now
        dt=min(.3,max(0.,now-last))
        # Height first, then the approach, but only for a few seconds. In the last flight the drone hovered 50 s
        # because the height was already at the target while the ToF beam still did not read the person; the
        # hold now only lasts while the height is actually being corrected, 12 s per approach in total, and a
        # drone that is still blind afterwards creeps toward the person (5 units) until the beam reads.
        used=getattr(self,'_height_hold_used',0.)
        correcting=bool(ud) and (blind_near or seen_cm<=150)
        held=correcting and used<6. and hold_forward
        if held: self._height_hold_used=used+dt
        target=getattr(self,'_height_target',None)
        self.log('person_height_ud',quiet=True,units=ud,height_cm=height,target_cm=None if target is None else round(target),
                 tof_cm=tof_cm,box=list(box),forward_held=held,blind_tof=blind_near,seen_cm=round(seen_cm),
                 hold_used_s=round(getattr(self,'_height_hold_used',0.),1))
        return (command[0],0 if held else forward,ud,command[3])

    def altitude_guard(self):
        """Log the height about once a second and stop when it passes --max-height-cm. The RC
        commands never ask for a climb, so a rise comes from the drone's own height control (e.g. it
        follows a desk top under the downward sensor); the ceiling must never be the way we find out."""
        read=getattr(getattr(self.drone,'tello',None),'get_current_state',None)
        if read is None: return
        try: state=read()
        except Exception: return
        if not hasattr(state,'get'): return
        height=state.get('h')
        now=time.monotonic()
        if now>=getattr(self,'_next_altitude_log',0):
            self._next_altitude_log=now+1.
            self.log('altitude',quiet=True,height_cm=height,tof_down_cm=state.get('tof'),baro=state.get('baro'),
                     vgz=state.get('vgz'),battery_pct=state.get('bat'))
        limit=getattr(self.args,'max_height_cm',0)
        if limit and isinstance(height,(int,float)) and height>limit:
            raise RuntimeError(f'altitude {height}cm is above the {limit}cm limit although no climb was '
                               'commanded: stopping and landing')

    @staticmethod
    def configure_parser(p):
        p.add_argument('--fusion-calibration',type=Path,
                       help='measured/verified camera-ToF and stopping envelope JSON')
        p.add_argument('--extra-up-cm',type=int,default=20,
                       help='climb after takeoff so the camera/ToF clear desk height (0 or 20..60)')
        p.add_argument('--ground-first',action='store_true',
                       help='old flow: require the person 70..120cm ahead on the ground before takeoff')
        p.add_argument('--search-hops',type=int,default=2,help='extra scan positions if nobody is found (0..4)')
        p.add_argument('--no-door-return',dest='door_return',action='store_false',
                       help='skip vision door guidance; use the recorded path only')
        p.add_argument('--no-avoid',dest='avoid_obstacles',action='store_false',
                       help='do not try to go around obstacles during the return')
        p.add_argument('--hop-cm',type=int,default=100,help='forward distance per search hop (60..150)')
        p.add_argument('--min-battery',type=int,default=70,help='refuse takeoff below this battery %% (search mode)')
        p.add_argument('--person-wait-seconds',type=int,default=30)
        p.add_argument('--final-standoff-cm',type=int,default=30,
                       help='ToF creep distance after the fused approach; 0 keeps the calibrated target only')
        p.add_argument('--exit-seconds',type=int,default=3,help='EXIT matrix display time, 2..10')
        p.add_argument('--exit-assist-seconds',type=int,default=6,
                       help='how long the open-door detectors may look to refine the recorded exit heading (2..20)')
        p.add_argument('--exit-visual-required',action='store_true',
                       help='stop instead of leaving by the recorded entry path when no open doorway is confirmed')
        p.add_argument('--door-assist-seconds',type=int,default=15,
                       help='time the optional doorway search may take after the recorded-path return (5..90)')
        p.add_argument('--person-retries',type=int,default=2,
                       help='re-scans when the person is lost during the approach, before giving up and returning (0..4)')
        p.add_argument('--no-person-height',dest='person_height',action='store_false',
                       help='do not climb/descend to the person\'s chest line while approaching')
        p.add_argument('--max-height-cm',type=int,default=200,
                       help='stop and land when the reported height exceeds this (0 = no limit); keep it well under the ceiling')

    @staticmethod
    def validate_args(p,args):
        if args.diagnostics:
            p.error('fusion diagnostic is the default; do not pass --diagnostics')
        if args.extra_up_cm!=0 and not 20<=args.extra_up_cm<=60:
            p.error('--extra-up-cm must be 0 or 20..60')
        if not 5<=args.person_wait_seconds<=60:
            p.error('--person-wait-seconds must be 5..60')
        if getattr(args,'final_standoff_cm',0)!=0 and not 25<=args.final_standoff_cm<=70:
            p.error('--final-standoff-cm must be 0 or 25..70')
        if not 0<=getattr(args,'search_hops',2)<=4 or not 60<=getattr(args,'hop_cm',100)<=150:
            p.error('--search-hops must be 0..4 and --hop-cm 60..150')
        if not getattr(args,'ground_first',False) and getattr(args,'final_standoff_cm',30)==0:
            p.error('search mode needs --final-standoff-cm 25..70 (or use --ground-first)')
        if not 2<=getattr(args,'exit_seconds',3)<=10:
            p.error('--exit-seconds must be 2..10')
        if not 5<=getattr(args,'door_assist_seconds',40)<=90:
            p.error('--door-assist-seconds must be 5..90')
        if not 0<=getattr(args,'person_retries',2)<=4:
            p.error('--person-retries must be 0..4')
        if getattr(args,'max_height_cm',0)!=0 and not 100<=args.max_height_cm<=300:
            p.error('--max-height-cm must be 0 or 100..300')
        args.calibration=None
        if args.fusion_calibration:
            try: args.calibration=load_calibration(args.fusion_calibration)
            except (ValueError,TypeError) as exc: p.error(str(exc))
        if args.arm and args.calibration is None:
            args.calibration=default_calibration()
            print('[WARNING] no --fusion-calibration: using UNMEASURED default envelope '
                  f'(sensor target {args.calibration.target_cm:.0f}cm). Camera/ToF alignment, '
                  'speed and stopping distance are guesses; fly only with guards, a clear area '
                  'and an operator ready to stop.',flush=True)

    def report(self,decision,sample,quiet=False):
        self.state=('FUSION ' if self.args.arm else 'GROUNDED FUSION ')+decision.reason
        self.log('person_fusion',quiet=quiet,valid=decision.valid,reason=decision.reason,
                 tof_cm=sample.cm if sample else None,
                 visual_tof_seeded_cm=decision.visual_range_cm,
                 independent_visual_depth=False,
                 target_sensor_cm=self.args.calibration.target_cm if self.args.calibration else None)

    def preview(self):
        fusion=PersonFusion(self.args.calibration)
        poller=self.track(ToFPoller(self.drone.tello).start())
        try:
            while not self.stop.is_set():
                self.check()
                if poller.error: raise RuntimeError(poller.error)
                sample=poller.latest.get()
                result=self.results.get()
                decision=fusion.assess(result,sample,time.monotonic(),self.after)
                self.report(decision,sample)
                self.stop.wait(.5)
        finally:
            poller.close()

    def approach_fused(self):
        c=self.args.calibration
        fusion,policy=PersonFusion(c),ApproachPolicy(c)
        # Tracker has been running since the post-takeoff reference point.
        motion,_,base_distance=self.tracker.snapshot()
        heading=motion.yaw
        poller=self.track(ToFPoller(self.drone.tello).start())
        lease=self.track(RcLease(self.drone.tello.send_rc_control,self.stop).start())
        began=last=time.monotonic()
        next_log=0.
        active=False
        travelled_bound=0.
        previous_command=(0,0,0,0)
        stopped_since=None
        try:
            while True:
                self.check()
                now=time.monotonic()
                if now-began>20: raise RuntimeError('fusion approach deadline')
                if poller.error or lease.error: raise RuntimeError(poller.error or lease.error)
                motion,_,route_distance=self.tracker.snapshot()
                speed=abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)
                if route_distance-base_distance>60: raise RuntimeError('outbound route length limit')
                if speed>c.max_speed_cm_s or abs(wrap(motion.yaw-heading))>15:
                    raise RuntimeError('measured speed/heading outside calibrated envelope')
                # Upper bound, NOT odometry and NOT a return route estimate.
                if previous_command[1]: travelled_bound+=(now-last)*c.max_speed_cm_s
                last=now
                if travelled_bound>60: raise RuntimeError('bounded RC approach travel budget')
                sample=poller.latest.get()
                result=self.results.get()
                decision=fusion.assess(result,sample,now,self.after)
                if not decision.valid:
                    lease.update((0,0,0,0),now)
                    previous_command=(0,0,0,0)
                    stopped_since=None
                    policy.command(decision)
                    # Warm up on the ground/at zero; no silent resumption after loss.
                    if active or now-began>4:
                        raise RuntimeError('fusion blocked: '+decision.reason)
                else:
                    command,arrived=policy.command(decision)
                    if any(command):
                        active=True
                        stopped_since=None
                    elif speed<=2:
                        if stopped_since is None: stopped_since=now
                    else:
                        stopped_since=None
                    # Stale data kills the lease even if this loop stalls.
                    valid_until=min(result.frame.decoded_at+.5,sample.requested_at+.3)
                    lease.update(command,valid_until)
                    previous_command=command
                    if arrived and stopped_since is not None and now-stopped_since>=.5:
                        self.arrival_evidence=(fusion,sample)
                        self.log('fusion_arrival',sensor_cm=decision.range_cm,
                                 target_sensor_cm=c.target_cm,physical_distance_verified=False,
                                 conservative_travel_bound_cm=travelled_bound)
                        return
                if now>=next_log:
                    self.report(decision,sample)
                    next_log=now+.5
                if self.stop.wait(.05): raise self.stop_error('operator stop')
        finally:
            # Cancel motion FIRST, before waiting for any response command.
            try: lease.close()
            finally: poller.close()

    def approach_final(self):
        """ToF-only creep to the close standoff; heading held from telemetry."""
        standoff=self.args.final_standoff_cm
        motion,_,start_distance=self.tracker.snapshot()
        heading=motion.yaw
        policy=FinalApproachPolicy(standoff,heading)
        c=self.args.calibration
        poller=self.track(ToFPoller(self.drone.tello).start())
        lease=self.track(RcLease(self.drone.tello.send_rc_control,self.stop).start())
        began=time.monotonic()
        next_log=0.
        last_seq=-1
        allowed=None
        start_cm=None
        stopped_since=None
        stale_since=None
        last_good=None          # (cm, time) of the last valid ToF reading
        seen_at=None            # when the person was last seen by the camera
        try:
            while True:
                self.check()
                now=time.monotonic()
                if now-began>45: raise RuntimeError('final approach deadline')
                if poller.error or lease.error: raise RuntimeError(poller.error or lease.error)
                motion,_,distance=self.tracker.snapshot()
                self.final_extra_cm=distance-start_distance
                if allowed is not None and self.final_extra_cm>allowed:
                    raise RuntimeError('final approach travel budget exceeded')
                speed=abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)
                # Turning toward the person is expected, so the heading limit is wide (45 deg from
                # where the creep began); a 15 deg limit aborted a correct vision correction.
                if speed>1.75*c.max_speed_cm_s or abs(wrap(motion.yaw-heading))>45:
                    raise RuntimeError('measured speed/heading outside calibrated envelope')
                sample=poller.latest.get()
                # ToF replies arrive every ~0.2-0.5s here. Hold at zero while a sample is
                # stale/late and only give up after 1.5s of that (creep is ~7 cm/s).
                if (sample is None or not 0<=now-sample.requested_at<=.6
                        or sample.received_at-sample.requested_at>.6
                        or sample.cm is None or not math.isfinite(sample.cm)):
                    aim=(0,0,0,0)
                    shown=self.results.get()
                    if shown is not None and shown.usable(now,self.after,.5) and shown.people:
                        # The beam left the person (it passes over a seated one): bring the height down to the
                        # chest line so it hits again, standing still, instead of giving up after 1.5 s.
                        self.final_target=pick_target(shown.people,getattr(self,'final_target',None))
                        aim=self.with_person_height(aim,self.final_target,shown.frame.image.shape,None)
                    lease.update(aim,now)
                    stale_since=stale_since or now
                    if now-stale_since>(6. if aim[2] else 1.5) or now-began>8 and sample is None:
                        if (sample is not None and last_good is not None and now-last_good[1]<=6
                                and last_good[0]<=standoff+FINAL_LOST_BEAM_CM and speed<=2
                                and seen_at is not None and now-seen_at<=3):
                            # Replies keep coming but the beam no longer hits the person (it often slips off a
                            # body this close). We are standing still within reach of the standoff and the
                            # camera still sees them: no further motion is needed, show EXIT from here.
                            if start_cm is not None and start_cm>last_good[0]:
                                self.tracker.add_straight(start_cm-last_good[0],motion.yaw)
                            self.final_fallback_range=last_good[0]
                            self.log('final_arrival_last_range',last_range_cm=last_good[0],standoff_cm=standoff,
                                     physical_distance_verified=False)
                            return
                        raise RuntimeError('final approach: ToF stale/late/invalid for 1.5s; stop')
                    if self.stop.wait(.05): raise self.stop_error('operator stop')
                    continue
                stale_since=None
                last_good=(sample.cm,now)
                if allowed is None and sample.cm is not None and math.isfinite(sample.cm):
                    allowed=max(0.,sample.cm-standoff)+30
                    start_cm=sample.cm
                vision=None
                shown=self.results.get()
                if shown is not None and shown.usable(now,self.after,.5) and shown.people:
                    box=pick_target(shown.people,getattr(self,'final_target',None))
                    self.final_target=box
                    vision=(box[0]+box[2])/(2*shown.frame.image.shape[1])-.5
                    seen_at=now
                if vision is not None:
                    # Hold the orientation we last SAW the person at. A fixed start heading made the
                    # heading-hold (-4) fight the vision correction (+15) whenever a frame missed.
                    policy.heading=motion.yaw
                command,arrived=policy.command(sample.cm,sample.sequence,motion.yaw,vision)
                if vision is not None:
                    command=self.with_person_height(command,getattr(self,'final_target',None),
                                                    shown.frame.image.shape,sample.cm,hold_forward=False)
                if any(command): stopped_since=None
                elif speed<=2:
                    if stopped_since is None: stopped_since=now
                else: stopped_since=None
                lease.update(command,sample.requested_at+.6)
                if now>=next_log:
                    self.state=f'FINAL APPROACH tof={fmt_cm(sample.cm)}cm -> {standoff}cm'
                    self.log('final_approach',tof_cm=sample.cm,command=list(command),vision_err=vision,
                             extra_travel_cm=round(self.final_extra_cm,1),physical_distance_verified=False)
                    next_log=now+.5
                if arrived and stopped_since is not None and now-stopped_since>=.5:
                    if start_cm is not None and math.isfinite(sample.cm) and start_cm>sample.cm:
                        # Creep speed (<10 cm/s) is below the telemetry step: add it to the
                        # route estimate from the ToF change so the return is not ~60cm short.
                        self.tracker.add_straight(start_cm-sample.cm,motion.yaw)
                    self.log('final_arrival',sensor_cm=sample.cm,standoff_cm=standoff,
                             physical_distance_verified=False)
                    return
                if self.stop.wait(.05): raise self.stop_error('operator stop')
        finally:
            try: lease.close()
            finally: poller.close()

    def preflight_fusion(self):
        """Require live sensor association BEFORE takeoff; no motion command."""
        fusion=PersonFusion(self.args.calibration)
        poller=self.track(ToFPoller(self.drone.tello).start())
        deadline=time.monotonic()+6
        last=(-1,-1)
        count=0
        reason='waiting'
        try:
            while time.monotonic()<deadline:
                self.check()
                if poller.error: raise RuntimeError(poller.error)
                decision=fusion.assess(self.results.get(),poller.latest.get(),time.monotonic(),self.after)
                reason=decision.reason
                if decision.valid:
                    key=(decision.frame_sequence,decision.range_sequence)
                    if key[0]!=last[0] and key[1]!=last[1]:
                        count+=1
                        last=key
                    if count>=3:
                        self.log('fusion_preflight_ready',distinct_pairs=count)
                        return
                else: count=0
                if self.stop.wait(.05): raise RuntimeError('preflight cancelled')
            raise RuntimeError('preflight fusion failed: '+reason)
        finally:
            poller.close()

    def verify_signal(self):
        fallback=getattr(self,'final_fallback_range',None)
        if fallback is not None:
            # The final approach ended because the ToF beam lost the person; a new ToF read would fail the
            # same way. We have not moved since the last good reading, so use that.
            self.final_fallback_range=None
            self.drone.hover()
            self.log('signal_on_last_range',last_range_cm=fallback,physical_distance_verified=False)
            return
        if getattr(self.args,'final_standoff_cm',0):
            # Fusion cannot assess a person this close; use a fresh direct ToF read.
            # The ToF worker is joined, so the response channel is free.
            self.drone.hover()
            tof=self.drone.read_tof_cm()
            limit=self.args.final_standoff_cm+6
            if tof is None or not hard_min_cm(self.args.final_standoff_cm)<=tof<=limit:
                raise RuntimeError(f'signal evidence expired or participant moved (tof={tof})')
            return
        # Do not display EXIT using evidence that expired while joining a worker.
        fusion,sample=self.arrival_evidence
        decision=fusion.assess(self.results.get(),sample,time.monotonic(),self.after)
        if not decision.valid or abs(decision.yaw_error)>.04 or decision.range_cm>self.args.calibration.target_cm+3:
            raise RuntimeError('signal evidence expired or participant moved')

    def return_fused(self,initial_turn=True):
        goals=self.tracker.begin_return()
        if not goals: return
        _,_,outbound=self.tracker.snapshot()
        limit=2.4*outbound+60
        deadline=40+outbound/5
        self.state='FUSION RETURN - ESTIMATED ROUTE'
        # Read-only tracker stays active across acknowledged SDK yaw commands.
        # No ToF query worker owns the response channel yet.
        if initial_turn:
            self.yaw(90,record=False)
            self.yaw(90,record=False)
        began=time.monotonic()
        progress={'index':0}
        self.returning_to_exit=bool(getattr(self,'exit_alignment_required',False))
        try:
            self.run_with_avoidance(lambda:self._return_loop(goals,progress,began,limit,deadline))
        finally:
            self.returning_to_exit=False

    def crossing_door_aid(self,command,result,motion):
        """While crossing toward the door by the recorded path, bring the drone onto the centre of an open doorway
        in view: yaw toward it when it is far off the image centre, slide sideways (RC left/right) for the fine
        part, and hold the forward motion while the sideways error is large, so the drone centres first and then
        advances. The recorded path is off by about 25 cm and the doorway is only 80 cm wide for a 17 cm drone: a
        path that is a little off ends at the wall beside the door, where the last flight stopped.

        The sideways error comes from the box width (door width --door-width-cm, default 80 cm). No backward move:
        there is no rear sensor. Returns (lr, forward, ud, yaw)."""
        width=result.frame.image.shape[1]
        reference=getattr(self,'exit_alignment_heading',None)
        best=None
        for _,box in doorway_boxes(result):
            if box[0]<=2 or box[2]>=width-2 or box[2]-box[0]<.12*width:
                continue                              # clipped by the frame, or too small to be the door ahead
            error=(box[0]+box[2])/(2*width)-.5
            azimuth=motion.yaw+error*HFOV_DEG
            if reference is not None and abs(wrap(azimuth-reference))>40:
                continue
            if best is None or abs(error)<abs(best[0]): best=(error,box)
        if best is None: return command
        error,box=best
        door_cm=getattr(self.args,'door_width_cm',80)
        offset_cm=error*width*door_cm/(box[2]-box[0])          # + = the doorway centre is to the right
        distance_cm=focal_px(width)*door_cm/(box[2]-box[0])
        lr,forward,yaw=command[0],command[1],0
        if abs(error)>.10:                                      # coarse: turn toward it
            yaw=(1 if error>0 else -1)*max(12,min(20,round(abs(error)*HFOV_DEG*.8)))
        if abs(offset_cm)>8 and distance_cm>=60:                # fine: slide sideways (about 0.8 cm/s per unit)
            lr=(1 if offset_cm>0 else -1)*max(4,min(10,round(abs(offset_cm)*.3)))
        if abs(offset_cm)>25:
            forward=0                                           # centre first, then advance
        self.log('crossing_door_aid',quiet=True,error=round(error,3),offset_cm=round(offset_cm),
                 distance_cm=round(distance_cm),lr=lr,yaw=yaw,forward=forward,box=list(box))
        return (lr,forward,command[2],yaw)

    def _return_loop(self,goals,progress,began,limit,deadline):
        c=self.args.calibration
        poller=self.track(ToFPoller(self.drone.tello).start())
        lease=self.track(RcLease(self.drone.tello.send_rc_control,self.stop).start())
        active=False
        settled=None
        blocked_since=None
        next_log=0.
        stalled,last_loop=0.,time.monotonic()
        try:
            while True:
                self.check()
                now=time.monotonic()
                dt,last_loop=min(now-last_loop,.3),now
                if now-began>deadline: raise RuntimeError('return deadline; no blind continuation')
                if poller.error or lease.error: raise RuntimeError(poller.error or lease.error)
                motion,position,distance=self.tracker.snapshot()
                if distance>limit: raise RuntimeError('round-trip route budget exceeded')
                index=progress['index']
                # Intermediate waypoints are only a breadcrumb trail: pass within 15cm; the
                # final one (takeoff area) within 12cm. Dead reckoning is worse than that anyway.
                # Cruise (rc 20 ~ 17 cm/s, registered by telemetry) while the ORIGIN is still far;
                # the per-waypoint distance is only ~8cm and used to force the slow rc 12.
                far_home=math.hypot(position[0]-goals[-1][0],position[1]-goals[-1][1])>40
                command,reached=self.tracker.steering(goals[index],15 if index<len(goals)-1 else 12,far_home)
                if reached and index<len(goals)-1:
                    progress['index']=index+1
                    continue
                result,sample=self.results.get(),poller.latest.get()
                # Inference runs ~4 fps with ~0.4s latency and ToF replies every 0.2-0.5s, so
                # single stale/late samples are normal: hold at zero and only give up after
                # 2.5s of continuous blocking.
                # Vision no longer blocks the return (only a close ToF reading does), so the image only has to be
                # recent enough to show the loop is alive: 3 s, not the 1 s that held the drone 7 times in 37 cycles.
                reason=return_block_reason(result,sample,now,self.after,c,image_age=3.0,tof_age=.6)
                # Hand over from the final breadcrumb cluster, even when one or
                # two short waypoints remain. The old last-index condition sent
                # a run 28cm from home into a 100-degree obstacle scan instead.
                staging=(getattr(self,'returning_to_exit',False)
                         and math.dist(position,goals[-1])<=WALL_AT_GOAL_CM
                         and all(math.dist(goal,goals[-1])<=WALL_AT_GOAL_CM for goal in goals[index:]))
                if staging and (reason is None or
                                reason=='clearance_unknown_or_short' and near_obstacle(sample)):
                    lease.update((0,0,0,0),now)
                    speed=abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)
                    settled=(settled if settled is not None else now) if speed<=2 else None
                    if settled is not None and now-settled>=.5:
                        self.log('exit_room_side_reached',estimated_xy_cm=list(position),
                                 remaining_waypoints=len(goals)-index,
                                 wall_ahead_cm=sample.cm,exact_position_verified=False)
                        return
                    if self.stop.wait(.05): raise self.stop_error('operator stop before exit search')
                    continue
                if reason:
                    lease.update((0,0,0,0),now)
                    wall_limit=WALL_AT_DOOR_CM if getattr(self,'crossing_exit',False) else WALL_AT_GOAL_CM
                    if (reason=='clearance_unknown_or_short'
                            and index==len(goals)-1 and near_obstacle(sample)
                            and math.hypot(position[0]-goals[-1][0],position[1]-goals[-1][1])<=wall_limit):
                        # The wall is right behind the goal: stop here instead of pushing on or detouring. This
                        # also ends the door-crossing leg (its goal is the corridor spot in front of the door, often
                        # a short way from the opposite wall); the corridor leg then finishes the same way.
                        self.log('fusion_return_complete',estimated_xy_cm=list(position),wall_ahead_cm=sample.cm,
                                 exact_position_verified=False,person_exit_verified=False,
                                 reference='post_takeoff_telemetry_origin')
                        return
                    blocked_since=blocked_since or now
                    held=now-blocked_since
                    if (reason=='clearance_unknown_or_short' and held>1.0 and near_obstacle(sample)
                            and getattr(self.args,'avoid_obstacles',False)):
                        dx,dy=goals[index][0]-position[0],goals[index][1]-position[1]
                        raise ReturnBlocked(reason,wrap(math.degrees(math.atan2(dx,dy))-motion.yaw))   # try to go around it
                    if held>2.5: raise RuntimeError('return blocked: '+reason)
                else:
                    blocked_since=None
                    if reached:
                        command=(0,0,0,0)
                        if abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)<=2:
                            if settled is None: settled=now
                        else: settled=None
                        if settled is not None and now-settled>=.5:
                            self.log('fusion_return_complete',estimated_xy_cm=list(position),
                                     exact_position_verified=False,person_exit_verified=False,
                                     reference='post_takeoff_telemetry_origin')
                            return
                    else: settled=None
                    if (getattr(self,'crossing_exit',False) and not reached and result is not None
                            and result.usable(now,self.after,1.0)):
                        command=self.crossing_door_aid(command,result,motion)
                    # Pushing forward without moving: a wall the ToF cannot read (it returns 8190/8191 = 'inf' when too
                    # close or at a steep angle) - in a real flight the drone pushed on for 5 s and crashed.
                    if command[1]>=STALL_FORWARD_UNITS:
                        speed=abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)
                        stalled=stalled+dt if speed<=STALL_SPEED_CM_S else 0.
                    if stalled>=STALL_SECONDS:
                        lease.update((0,0,0,0),now)
                        self.log('return_stalled',estimated_xy_cm=list(position),tof_cm=fmt_cm(sample.cm if sample is not None else None))
                        dx,dy=goals[index][0]-position[0],goals[index][1]-position[1]
                        raise ReturnBlocked('stalled_against_obstacle',wrap(math.degrees(math.atan2(dx,dy))-motion.yaw))
                    lease.update(command,min(result.frame.decoded_at+1.0,sample.requested_at+.6))
                    active=active or any(command)
                if result is not None and result.usable(now,self.after,1.0):
                    seen=doorway_boxes(result)
                    if seen:                      # the exit search starts by looking here, not 45 degrees to the side
                        box=seen[0][1]
                        self.exit_door_hint=(now,wrap(motion.yaw+((box[0]+box[2])/(2*result.frame.image.shape[1])-.5)*HFOV_DEG))
                if now>=next_log:
                    # Which object blocked the way? Keep front ToF and what the model saw.
                    self.log('fusion_return_progress',waypoint=progress['index']+1,total=len(goals),
                             estimated_xy_cm=list(position),blocked=reason,
                             tof_cm=fmt_cm(sample.cm if sample is not None else None),
                             people=len(result.people) if result is not None else None,
                             labels=sorted({r.label for r in result.regions}) if result is not None else [],
                             surfaces=len(result.obstacles) if result is not None else None,
                             position_quality='velocity_heading_dead_reckoning_not_SLAM')
                    next_log=now+.5
                if self.stop.wait(.05): raise self.stop_error('operator stop during return')
        finally:
            try: lease.close()
            finally: poller.close()

    # ---- obstacle avoidance (bounded, best effort) ----
    def run_with_avoidance(self,leg):
        """Run a return leg; when a near obstacle stops it, go around it and resume."""
        while True:
            try:
                return leg()
            except ReturnBlocked as blocked:
                self.avoid_count=getattr(self,'avoid_count',0)
                if self.avoid_count>=MAX_AVOIDS:
                    raise RuntimeError(str(blocked)+f' (gave up after {MAX_AVOIDS} detours)')
                self.avoid_count+=1
                self.avoid_toward=getattr(blocked,'toward',None)
                self.avoid_obstacle(blocked.reason)

    def turn_safe(self,degrees):
        """SDK rotation accepts 10..90 per command; split larger turns, skip tiny ones."""
        degrees=int(round(degrees))
        if abs(degrees)<10: return
        parts=-(-abs(degrees)//90)
        step=int(round(degrees/parts))
        for _ in range(parts): self.yaw(step,record=False)

    def sweep_ranges(self,span=AVOID_SPAN_DEG):
        """Front ToF at every AVOID_STEP_DEG from -span to +span (relative to the heading when
        blocked). Ends facing +span. Returns [(angle, cm|inf|None)]."""
        readings=[]
        self.turn_safe(-span)
        angle=-span
        while True:
            self.barrier()
            self.stop.wait(.25)                      # let the rotation settle before ranging
            readings.append((angle,self.tof_raw()))
            if angle>=span: return readings
            self.turn_safe(AVOID_STEP_DEG)
            angle+=AVOID_STEP_DEG

    def widest_gap(self,readings,toward=None):
        """Centre angle of the widest run of free readings, or None.

        Free = ToF >= AVOID_CLEAR_CM (inf = nothing in range). A run needs >=2 neighbouring free
        readings (>= one step of margin each side of the drone at ~1m); a single free reading only
        counts when it is wide open (>= AVOID_SINGLE_CLEAR_CM). Ties go to the run nearest ahead."""
        runs,cur=[],[]
        for angle,cm in readings:
            if cm is not None and cm>=AVOID_CLEAR_CM: cur.append((angle,cm))
            elif cur: runs.append(cur); cur=[]
        if cur: runs.append(cur)
        usable=[r for r in runs if len(r)>=2 or r[0][1]>=AVOID_SINGLE_CLEAR_CM]
        if not usable: return None
        if toward is not None:
            # The goal's direction is known: take the free run closest to it (wider breaks ties).
            best=min(usable,key=lambda r:(abs(sum(a for a,_ in r)/len(r)-toward),-len(r)))
        else:
            best=max(usable,key=lambda r:(len(r),-abs(sum(a for a,_ in r)/len(r))))
        return sum(a for a,_ in best)/len(best)

    def settle_before_sdk(self,seconds=1.0):
        """Neutral RC, then quiet: the drone refused or ignored SDK turns sent right after an RC stream
        (two 'ccw 50' unanswered for 7 s, then 'cw 20' error Run timeout, in a real flight)."""
        try: self.drone.tello.send_rc_control(0,0,0,0)
        except Exception: pass
        self.stop.wait(seconds)

    def avoid_obstacle(self,reason='clearance'):
        """Scan the ToF across +-60 deg in 20 deg steps, hop toward the middle of the widest free
        gap; if there is none, climb once. Not a planner: it cannot see low, side or glass
        obstacles, and the model has no desk/chair class, so the only evidence is the ToF."""
        self.state='AVOID OBSTACLE'
        self.settle_before_sdk()      # leave RC mode and stop coasting before the first SDK turn
        toward=getattr(self,'avoid_toward',None)
        self.avoid_toward=None
        span=AVOID_WIDE_SPAN_DEG if toward is not None else AVOID_SPAN_DEG
        readings=self.sweep_ranges(span) if span!=AVOID_SPAN_DEG else self.sweep_ranges()
        centre=self.widest_gap(readings,toward)
        self.log('avoid_scan',reason=reason,detour=getattr(self,'avoid_count',0),
                 scan=[[a,fmt_cm(cm)] for a,cm in readings],gap_centre_deg=centre,goal_direction_deg=toward)
        if centre is not None:
            self.turn_safe(round(centre)-span)        # we stand at +span
            self.barrier()
            moved=self.hop_forward(AVOID_HOP_CM,min_clear=70,speed=12)
            self.log('avoid_hop_done',heading_offset_deg=round(centre),moved_cm=round(moved,1))
            return
        self.turn_safe(-span)                         # face the way we were going again
        self.barrier()
        if not getattr(self,'climbed',False):
            self.climbed=True
            self.drone.move_up_cm(AVOID_CLIMB_CM)
            self.barrier()
            up=self.tof_raw()
            self.log('avoid_climb',climb_cm=AVOID_CLIMB_CM,front_cm=fmt_cm(up))
            if up is not None and up>=AVOID_CLEAR_CM: return
        raise RuntimeError('return blocked: no clear way around the obstacle')

    # ---- door-guided return: find the doorway again and fly toward it ----
    def seek_doorway(self,seconds=3.0,min_conf=.5):
        """(box, frame_width) once the same doorway box is seen twice, else None."""
        end=time.monotonic()+seconds
        prev=None
        hits=0
        last=None
        while time.monotonic()<end:
            self.check()
            now=time.monotonic()
            result=self.results.get()
            if (result is not None and result.frame.sequence!=last
                    and result.usable(now,self.after,min(self.args.max_age,1.0))):
                last=result.frame.sequence
                boxes=doorway_boxes(result,min_conf)
                if boxes:
                    box=pick_target([b for _,b in boxes],prev)
                    hits=hits+1 if prev is not None and same_box(prev,box) else 1
                    prev=box
                    if hits>=2: return box,result.frame.image.shape[1]
            if self.stop.wait(.03): raise self.stop_error('stop requested during door search')
        return None

    def plan_door_point(self):
        """Where the corridor stage put the spot just outside the doorway, in this tracker's frame (or None)."""
        plan=getattr(self,'corridor_plan',None)
        if not plan or plan.get('door_front') is None: return None
        offset=math.radians(plan.get('yaw_offset',0))
        x,y=plan['door_front']
        return (x*math.cos(offset)+y*math.sin(offset),-x*math.sin(offset)+y*math.cos(offset))

    def shift_alignment(self, direction):
        # The classroom tracker observes a direct side-step, including its drift.
        # Keep the same 20cm correction for legacy shift mode without turning away.
        self.strafe(1 if direction > 0 else -1, 20)

    def door_assist(self):
        """The camera as a SECONDARY aid once the recorded path has brought the drone back: face the
        doorway's estimated direction, look for it and centre on it. True when it got there."""
        level=self.battery_level()
        if level is not None and level<DOOR_ASSIST_MIN_BATTERY:
            self.log('door_assist_skipped',reason='battery',battery_pct=level)
            return False
        deadline=time.monotonic()+getattr(self.args,'door_assist_seconds',40)
        door=self.plan_door_point()
        if door is None: return self.door_return(deadline=deadline)
        _,(x,y),_=self.tracker.snapshot()
        return self.door_return(bearing=math.degrees(math.atan2(door[0]-x,door[1]-y)),deadline=deadline)

    def battery_level(self):
        read=getattr(getattr(self.drone,'tello',None),'get_battery',None)
        try: level=read() if read else None
        except Exception: return None
        return level if isinstance(level,(int,float)) else None

    def door_return(self,bearing=None,deadline=None):
        """Face the bearing (default: the dead-reckoned way to the start), look for the doorway, fly to
        ~1m in front of it. True when there, False when the doorway cannot be found/kept. Passing
        THROUGH the door is not attempted."""
        motion,(x,y),_=self.tracker.snapshot()
        self.door_arrival=False
        if bearing is None:
            home=math.hypot(x,y)
            if home<60:
                self.log('door_return_skip',reason='already within 60cm of the start')
                return True
            bearing=math.degrees(math.atan2(-x,-y))
            self.log('door_return_start',home_cm=round(home),bearing_deg=round(bearing))
        else:
            self.log('door_assist_start',bearing_deg=round(bearing))
        self.state='DOOR RETURN: turning toward the start'
        self.turn_safe(wrap(bearing-motion.yaw))
        self.barrier()
        current=0
        for offset in (0,30,-30,60,-60):
            if deadline is not None and time.monotonic()>deadline:
                self.log('door_assist_time_up',offset_deg=offset)
                break
            self.turn_safe(offset-current)
            current=offset
            self.barrier()
            self.state=f'DOOR SEARCH offset={offset}'
            found=self.seek_doorway()
            if not found: continue
            box,width=found
            motion,_,_=self.tracker.snapshot()
            azimuth=motion.yaw+((box[0]+box[2])/(2*width)-.5)*HFOV_DEG
            if abs(wrap(azimuth-bearing))>DOOR_PRIOR_TOLERANCE_DEG:
                self.log('door_candidate_rejected',azimuth_deg=round(azimuth),expected_deg=round(bearing))
                continue
            self.log('door_found',offset_deg=offset,box=list(box),azimuth_deg=round(azimuth))
            # Face the doorway with ONE measured SDK turn before the visual servo takes over. Chasing a doorway
            # at the edge of the frame with fast RC yaw (-44) lost it in 3 s in a real run.
            turn=wrap(azimuth-motion.yaw)
            if abs(turn)>=10:
                self.turn_safe(turn)
                self.barrier()
            return self.run_with_avoidance(self.approach_door)
        self.log('door_not_found',bearing_deg=round(bearing))
        return False

    def approach_door(self):
        c=self.args.calibration
        aim=AimController()
        _,_,start=self.tracker.snapshot()
        poller=self.track(ToFPoller(self.drone.tello).start())
        lease=self.track(RcLease(self.drone.tello.send_rc_control,self.stop).start())
        began=time.monotonic()
        lost_since=blocked_since=stopped_since=target=None
        next_log=0.
        try:
            while True:
                self.check()
                now=time.monotonic()
                if now-began>90: raise RuntimeError('door approach deadline')
                if poller.error or lease.error: raise RuntimeError(poller.error or lease.error)
                motion,position,distance=self.tracker.snapshot()
                if distance-start>600: raise RuntimeError('door approach travel limit')
                speed=abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)
                if speed>1.75*c.max_speed_cm_s: raise RuntimeError('measured speed outside envelope')
                sample,result=poller.latest.get(),self.results.get()
                if (sample is None or not 0<=now-sample.requested_at<=.6
                        or result is None or not result.usable(now,self.after,1.0)):
                    lease.update((0,0,0,0),now)
                    lost_since=lost_since or now
                    if now-lost_since>3:
                        self.log('door_sensors_stale'); return False
                    if self.stop.wait(.05): raise self.stop_error('operator stop')
                    continue
                boxes=doorway_boxes(result)
                if not boxes:
                    lease.update((0,0,0,0),now)
                    lost_since=lost_since or now
                    if now-lost_since>3:
                        self.log('door_lost'); return False
                    if self.stop.wait(.05): raise self.stop_error('operator stop')
                    continue
                lost_since=None
                box=target=pick_target([b for _,b in boxes],target)
                width=result.frame.image.shape[1]
                err=(box[0]+box[2])/(2*width)-.5
                wfrac=(box[2]-box[0])/width
                yaw_cmd,_=aim.step(now,result.frame.sequence,result.frame.decoded_at,err,motion.yaw)
                if near_obstacle(sample):
                    lease.update((0,0,0,0),now)
                    blocked_since=blocked_since or now
                    if now-blocked_since>1.0 and getattr(self.args,'avoid_obstacles',False):
                        raise ReturnBlocked('clearance_unknown_or_short')
                    if now-blocked_since>2.5: raise RuntimeError('door approach blocked: obstacle ahead')
                    if self.stop.wait(.05): raise self.stop_error('operator stop')
                    continue
                blocked_since=None
                if wfrac>=DOOR_STOP_WIDTH_FRACTION and abs(err)<=.12 and not yaw_cmd:
                    command=(0,0,0,0)
                    if speed<=2:
                        stopped_since=stopped_since or now
                        if now-stopped_since>=.5:
                            self.door_arrival=True
                            self.log('door_return_arrival',width_fraction=round(wfrac,2),
                                     tof_cm=fmt_cm(sample.cm),estimated_xy_cm=list(position),
                                     distance_estimate='assumes a ~90cm wide doorway')
                            return True
                    else: stopped_since=None
                else:
                    stopped_since=None
                    forward=0 if (abs(err)>.12 or yaw_cmd) else (20 if wfrac<.3 else 12 if wfrac<.45 else 8)
                    command=(0,forward,0,yaw_cmd)
                lease.update(command,min(result.frame.decoded_at+1.0,sample.requested_at+.6))
                if now>=next_log:
                    self.state=f'DOOR APPROACH width={wfrac:.2f} err={err:+.2f}'
                    self.log('door_approach',width_fraction=round(wfrac,2),err=round(err,3),
                             tof_cm=fmt_cm(sample.cm),command=list(command))
                    next_log=now+.5
                if self.stop.wait(.05): raise self.stop_error('operator stop')
        finally:
            try: lease.close()
            finally: poller.close()

    # ---- search mode: take off near the door, find the person, approach ----
    def tof_raw(self):
        """cm, math.inf when out of range (free), None when invalid. No poller may run."""
        try: parts=self.drone.tello.send_read_command('EXT tof?').split()
        except Exception: return None
        if len(parts)!=2 or parts[0]!='tof': return None
        try: mm=int(parts[1])
        except ValueError: return None
        return None if mm<=0 else math.inf if mm>=8190 else mm/10

    def note_person_seen(self,box,image_width):
        """Remember the bearing (IMU yaw frame, degrees) of the last person box: a re-search looks there first."""
        try: motion,_,_=self.tracker.snapshot()
        except Exception: return
        self.person_seen=(time.monotonic(),wrap(motion.yaw+((box[0]+box[2])/(2*image_width)-.5)*HFOV_DEG))

    def look_for_person(self,seconds=4.0,label=''):
        # Inference runs ~4 fps with ~0.4s latency on this laptop, so a short window
        # can never collect enough fresh frames. Two consistent single-person frames
        # suffice here; the approach re-checks continuously.
        # Several people may be visible (bystanders): lock onto the largest box and
        # accept two consistent sightings, tolerating flicker between them.
        end=time.monotonic()+seconds
        fresh=seen=most=hits=0
        last=prev=None
        extended=False
        while time.monotonic()<end:
            self.check()
            now=time.monotonic()
            result=self.results.get()
            if result is not None and result.frame.sequence!=last:
                last=result.frame.sequence
                if result.usable(now,self.after,min(self.args.max_age,MOTION_MAX_AGE)):
                    fresh+=1
                    seen+=bool(result.people)
                    most=max(most,len(result.people))
                    if result.people:
                        box=pick_target(result.people,prev)
                        hits=hits+1 if prev is not None and same_box(prev,box) else 1
                        prev=box
                        self.note_person_seen(box,result.frame.image.shape[1])
                        if hits==1 and not extended:
                            # One sighting is not enough, but it is no reason to turn away: wait for a second frame.
                            extended=True
                            end=max(end,time.monotonic()+1.5)
                        if hits>=2:
                            self.log('person_found',hits=hits,people_in_frame=len(result.people),look=label)
                            return True
            if self.stop.wait(.03): raise self.stop_error('stop requested during search')
        self.log('search_look_none',look=label,fresh_results=fresh,results_with_people=seen,
                 max_people_in_frame=most)
        return False

    def turn(self,degrees):
        while degrees:
            step=max(-90,min(90,degrees))
            self.yaw(step,record=False)
            degrees-=step

    def hop_forward(self,cm,min_clear=150,speed=10):
        """Short guarded RC hop toward open space. Returns centimetres estimated moved."""
        _,_,start=self.tracker.snapshot()
        poller=self.track(ToFPoller(self.drone.tello).start())
        lease=self.track(RcLease(self.drone.tello.send_rc_control,self.stop).start())
        began=time.monotonic()
        stale_since=began
        moved=0.
        moving_since=moving_until=None
        try:
            while moved<cm-5:
                self.check()
                now=time.monotonic()
                if now-began>cm/4+8: raise RuntimeError('search hop deadline')
                if poller.error or lease.error: raise RuntimeError(poller.error or lease.error)
                motion,_,distance=self.tracker.snapshot()
                moved=distance-start
                if abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)>self.args.calibration.max_speed_cm_s:
                    raise RuntimeError('hop speed outside envelope')
                sample,result=poller.latest.get(),self.results.get()
                fresh=(sample is not None and 0<=now-sample.requested_at<=.3 and result is not None
                       and result.usable(now,self.after,.5))
                if not fresh:
                    lease.update((0,0,0,0),now)
                    stale_since=stale_since if stale_since is not None else now
                    if now-stale_since>4:
                        self.log('hop_sensors_stale',
                                 tof_age_s=None if sample is None else round(now-sample.requested_at,2),
                                 image_age_s=None if result is None else round(now-result.frame.decoded_at,2),
                                 image_after_barrier=result is not None and result.frame.decoded_at>self.after)
                        raise RuntimeError('hop sensors stale')
                elif sample.cm is None or not sample.cm>=min_clear or result.people:
                    stale_since=None
                    lease.update((0,0,0,0),now)
                    break
                else:
                    stale_since=None
                    lease.update((0,speed,0,0),min(result.frame.decoded_at+.5,sample.requested_at+.3))
                    moving_since=moving_since or now
                    moving_until=now
                if self.stop.wait(.05): raise self.stop_error('operator stop')
        finally:
            try: lease.close()
            finally: poller.close()
        self.stop.wait(.6)
        self.barrier()
        if moving_since is not None and hasattr(self.tracker,'add_straight'):
            # Slow RC (<10 cm/s) is invisible to the 10 cm/s telemetry step: add the shortfall
            # (rc units ~0.83 cm/s each) so the breadcrumb/return estimate keeps this detour.
            expected=(moving_until-moving_since)*0.83*speed
            motion,_,_=self.tracker.snapshot()
            if expected>moved: self.tracker.add_straight(expected-moved,motion.yaw)
            moved=max(moved,expected)
        return moved

    def depth_view(self):
        """Depth-map openness of the current view: (left, centre, right), each 0 (near) .. 1 (open), or None.

        Relative values from one frame (about 1.3 s of CPU): used only to rank headings against each other."""
        sense=getattr(self,'depth',None)
        if sense is None or not sense.available: return None
        result=self.results.get()
        if result is None or not result.usable(time.monotonic(),self.after,1.0): return None
        try: clearance=depth_sense.clearance_by_azimuth(sense.estimate(result.frame.image,result.frame.sequence).inverse)
        except Exception as exc:
            self.log('search_depth_failed',error=repr(exc))
            return None
        mean=lambda values: sum(values)/len(values) if values else 1.
        left=[n for a,n in clearance if a<-10]
        centre=[n for a,n in clearance if abs(a)<=10]
        right=[n for a,n in clearance if a>10]
        return tuple(round(1.-mean(v),3) for v in (left,centre,right))

    def find_person(self):
        """Look for a person all around, the most open directions first, then hop and repeat.

        Pass 1 turns once around in 45 degree steps, glancing for a person and measuring the front ToF at
        every heading. It starts toward the side the depth map shows more open (left or right of the first
        view), and at headings where the ToF sees nothing (inf) the depth map ranks the view. Pass 2 revisits
        the headings in order of how far the ToF could see (inf = nothing in range = the widest open space),
        depth openness breaking the ties, taking the shortest turn between them."""
        heading=0                      # index of the 45 degree heading we face; 0 = where this hop began

        def face(k):
            nonlocal heading
            delta=(45*(k-heading)+180)%360-180
            if delta:
                self.turn(delta)
                self.barrier()
            heading=k

        seen=getattr(self,'person_seen',None)
        if seen is not None and time.monotonic()-seen[0]<=90:
            # A person was seen before (earlier look, or lost during the approach): look that way before sweeping.
            motion,_,_=self.tracker.snapshot()
            relative=round(wrap(seen[1]-motion.yaw))
            self.log('search_last_seen_bearing',bearing_deg=relative,age_s=round(time.monotonic()-seen[0],1))
            if abs(relative)>=10:
                self.state='SEARCH toward where the person was last seen'
                self.turn(relative)
                self.barrier()
            if self.look_for_person(seconds=3.0,label='last-seen'): return True
            if abs(relative)>=10:
                self.turn(-relative)
                self.barrier()
        plan=getattr(self,'corridor_plan',None) or {}
        if seen is None and plan.get('person_hint') is not None:
            # A person was already seen from the doorway: look that way before sweeping all around.
            relative=round(wrap(plan['person_hint']-plan['entry_heading']))
            self.log('search_person_hint',bearing_deg=relative)
            if abs(relative)>=10:
                self.state='SEARCH toward the person seen at the door'
                self.turn(relative)
                self.barrier()
            if self.look_for_person(seconds=3.0,label='hint'): return True
            if abs(relative)>=10:
                self.turn(-relative)
                self.barrier()
        for hop in range(self.args.search_hops+1):
            ranges={}
            openness={}                 # heading index -> depth openness of the centre of that view
            direction=1                 # +1 = clockwise, -1 = counter-clockwise
            for i in range(8):
                k=(i*direction)%8
                self.state=f'SEARCH hop={hop} look={i+1}/8 (ranging)'
                if self.look_for_person(seconds=1.5,label=f'hop{hop}-scan{i}'): return True
                ranges[k]=self.tof_raw()
                if i==0 or open_cm(ranges[k])==open_cm(float('inf')) or ranges[k] is None:
                    view=self.depth_view()         # after the look, so it never starves the detector
                    if view is not None:
                        openness[k]=view[1]
                        if i==0:
                            direction=-1 if view[0] > view[2]+.08 else 1
                            self.log('search_turn_direction',direction='ccw' if direction<0 else 'cw',
                                     depth_left=view[0],depth_centre=view[1],depth_right=view[2])
                face(((i+1)*direction)%8)           # the 8th turn restores the heading this hop began at
            order=sorted(range(8),key=lambda k:(-open_cm(ranges[k]),-openness.get(k,-1.),min(k,8-k)))
            self.log('search_order',hop=hop,order=[45*k for k in order],
                     ranges=[[45*k,fmt_cm(ranges[k])] for k in range(8)],
                     depth_open=[[45*k,openness.get(k)] for k in range(8)])
            for n,k in enumerate(order):
                self.state=f'SEARCH hop={hop} heading {45*k} deg ({n+1}/8, most open first)'
                face(k)
                if self.look_for_person(seconds=3.0,label=f'hop{hop}-open{n}'): return True
            if hop==self.args.search_hops: break
            # Entry side faces into the room: only consider headings within +-90 deg of it.
            options=[(k,t) for k,t in ranges.items() if k in (0,1,2,6,7) and t is not None and t>=150]
            if not options:
                self.log('search_no_open_heading',looks=sorted(ranges.items()))
                break
            k=max(options,key=lambda o:(open_cm(o[1]),-min(o[0],8-o[0])))[0]
            face(k)
            offset=45*k if k<=4 else -45*(8-k)
            self.log('search_hop',heading_offset_deg=offset,tof_cm=ranges[k])
            moved=self.hop_forward(self.args.hop_cm)
            self.log('search_hop_done',moved_cm=round(moved,1))
            heading=0                  # indexes restart relative to the new facing
        return False

    def approach_far(self):
        """Vision-steered RC approach until aligned at ToF<=HANDOFF_CM. False if person lost."""
        c=self.args.calibration
        policy=FarApproachPolicy()
        aim=AimController()
        last_people=()
        last_seen=0.
        _,_,start=self.tracker.snapshot()
        poller=self.track(ToFPoller(self.drone.tello).start())
        lease=self.track(RcLease(self.drone.tello.send_rc_control,self.stop).start())
        began=time.monotonic()
        lost_since=None
        stopped_since=None
        next_log=0.
        try:
            while True:
                self.check()
                now=time.monotonic()
                if now-began>150: raise RuntimeError('far approach deadline')
                if poller.error or lease.error: raise RuntimeError(poller.error or lease.error)
                motion,_,distance=self.tracker.snapshot()
                if distance-start>900: raise RuntimeError('far approach travel limit')
                speed=abs(motion.forward_cm_s)+abs(motion.lateral_cm_s)
                if speed>1.75*c.max_speed_cm_s: raise RuntimeError('measured speed outside envelope')
                sample,result=poller.latest.get(),self.results.get()
                # Far phase: nothing within ~1.2m, so a ~1s-old ToF/vision is still safe
                # at ~10cm/s; require fresher ToF once something is in range.
                tof_limit=1.0 if sample is not None and sample.cm is not None and sample.cm>=250 else .4
                if (sample is None or not 0<=now-sample.requested_at<=tof_limit
                        or result is None or not result.usable(now,self.after,1.0)):
                    lease.update((0,0,0,0),now)
                    if now-began>2:
                        lost_since=lost_since or now
                        if now-lost_since>3:
                            self.log('far_sensors_stale')
                            return False
                    if self.stop.wait(.05): raise self.stop_error('operator stop')
                    continue
                hazard=hazard_from(result.obstacles,result.frame.image.shape)  # big surface ahead: hold
                people=result.people
                if people: last_people,last_seen=people,now
                elif now-last_seen<.8: people=last_people     # bridge detector flicker
                yaw_cmd=None
                target_box=None
                if people:
                    box=pick_target(people,policy.target)
                    target_box=box
                    self.note_person_seen(box,result.frame.image.shape[1])
                    err=(box[0]+box[2])/(2*result.frame.image.shape[1])-.5
                    yaw_cmd,_=aim.step(now,result.frame.sequence,result.frame.decoded_at,err,motion.yaw)
                command,state=policy.command(people,result.frame.image.shape[1],
                                             sample.cm,sample.sequence,hazard,yaw_cmd)
                if state in ('moving','handoff'):
                    command=self.with_person_height(command,target_box,result.frame.image.shape,sample.cm)
                if state=='hold':
                    lost_since=lost_since or now
                    if now-lost_since>3:
                        self.log('far_person_lost',hazard=hazard)
                        lease.update((0,0,0,0),now)
                        return False
                else: lost_since=None
                lease.update(command,min(result.frame.decoded_at+1.0,sample.requested_at+tof_limit))
                if state=='handoff' and speed<=2:
                    stopped_since=stopped_since or now
                    if now-stopped_since>=.5:
                        self.log('far_handoff',tof_cm=sample.cm,handoff_cm=HANDOFF_CM)
                        return True
                else: stopped_since=None
                if now>=next_log:
                    self.state=f'FAR APPROACH {state} tof={fmt_cm(sample.cm)}cm'
                    self.log('far_approach',phase=state,tof_cm=sample.cm,command=list(command),
                             travelled_cm=round(distance-start,1),speed_cm_s=round(speed,1),
                             yaw=round(motion.yaw,1))
                    next_log=now+.5
                if self.stop.wait(.05): raise self.stop_error('operator stop')
        finally:
            try: lease.close()
            finally: poller.close()

    def tracker_calibration(self):
        """Telemetry speed is quantised in 10 cm/s steps (vgx/vgy in dm/s) and cruise is
        ~17-20 cm/s, so a 2,1 dm/s sample (22 cm/s) must not abort the mission."""
        import dataclasses
        c=self.args.calibration
        return dataclasses.replace(c,max_speed_cm_s=max(c.max_speed_cm_s*2,40.))

    def return_to_corridor_start(self,vision_centered):
        """Fly on through the doorway and along the corridor back to where the mission took
        off. Needs self.corridor_plan from the corridor stage (positions in this tracker's
        frame, derived from the commanded corridor/entry moves). A mandatory visual exit uses
        its aligned bearing without snapping the estimated position. Distances remain estimates."""
        plan=self.corridor_plan
        # The corridor stage counts yaw from its takeoff heading; telemetry yaw may use another
        # reference. The difference was measured at the handoff: turn the plan into telemetry frame.
        offset=math.radians(plan.get('yaw_offset',0))
        def to_telemetry(point):
            return (point[0]*math.cos(offset)+point[1]*math.sin(offset),
                    -point[0]*math.sin(offset)+point[1]*math.cos(offset))
        start=to_telemetry(plan['start'])
        door=to_telemetry(plan['door_front']) if plan.get('door_front') is not None else None
        heading=math.radians(plan['entry_heading']+plan.get('yaw_offset',0))
        axis=(math.sin(heading),math.cos(heading))
        _,(x,y),traveled=self.tracker.snapshot()
        along=(x-door[0])*axis[0]+(y-door[1])*axis[1] if door else 0
        exit_heading=getattr(self,'exit_alignment_heading',None)
        if getattr(self,'exit_alignment_required',False) and exit_heading is None:
            raise RuntimeError('exit alignment missing; corridor crossing stopped')
        if door is not None and exit_heading is not None:
            # Visual centring by turning does not measure lateral position. Keep the
            # tracker position and project the planned exit distance onto the actual
            # aligned bearing, so the next leg does not turn away toward an old XY.
            angle=math.radians(exit_heading)
            direction=(math.sin(angle),math.cos(angle))
            distance=(door[0]-x)*direction[0]+(door[1]-y)*direction[1]
            if not 20<=distance<=300:
                raise RuntimeError('aligned exit distance implausible; crossing stopped')
            door=(x+distance*direction[0],y+distance*direction[1])
            self.log('exit_crossing_planned',distance_cm=round(distance,1),
                     heading_deg=exit_heading,goal_xy_cm=list(door),
                     physical_crossing_verified=False)
        if door is None:
            vision_centered=False
        if vision_centered and exit_heading is None and along>=50:
            fix=(door[0]+along*axis[0],door[1]+along*axis[1])
            self.log('corridor_return_lateral_fix',before_xy_cm=[round(x),round(y)],after_xy_cm=[round(fix[0]),round(fix[1])])
            self.tracker.reanchor(*fix)
            x,y=fix
        elif vision_centered and exit_heading is None:
            self.log('corridor_return_no_fix',reason='position not inside the room along the entry axis',
                     along_cm=round(along))
        goals=[door,start] if door else [start]
        remaining=sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip([(x,y)]+goals,goals))
        if remaining>700: raise RuntimeError(f'corridor return {remaining:.0f}cm: plan or position implausible')
        source=getattr(self,'exit_alignment_source',None)
        recorded=source in ('recorded','assist')
        how=('RECORDED entry path, heading refined by the open-door detectors, then' if source=='assist' else
             'RECORDED entry heading (no open doorway seen, door NOT confirmed visually), then' if recorded else
             'visually aligned EXIT, then' if exit_heading is not None else
             'doorway-centred, then' if vision_centered else 'NO doorway fix (estimated position only),')
        route=(f'through the doorway and {remaining:.0f}cm along' if door else f'{remaining:.0f}cm along the corridor')
        if not self.approval(f'CORRIDOR RETURN: {how+" " if door else ""}{route} '
                             'to the takeoff point, then land. Path clear? '
                             'Position is a dead-reckoned estimate'):
            return
        self.after=time.monotonic()
        if exit_heading is not None and not recorded:
            self.refine_exit_door(exit_heading,time.monotonic()+10.,allow_corrections=False)
            motion,_,_=self.tracker.snapshot()
            if abs(wrap(motion.yaw-exit_heading))>6:
                raise RuntimeError('exit alignment changed after approval; crossing stopped')
        self.state='CORRIDOR RETURN'
        self.log('corridor_return_start',remaining_cm=round(remaining),
                 door_xy_cm=[round(v) for v in door] if door else None,
                 start_xy_cm=[round(v) for v in start],vision_centered=vision_centered)
        progress={'index':0}
        self.avoid_count=0      # the corridor leg gets its own detour budget
        limit=traveled+2.4*remaining+100
        deadline=40+remaining/5
        began=time.monotonic()
        if exit_heading is not None:
            self.crossing_exit=True
            try:
                # With detours: an obstacle inside the room used to end the mission (ReturnBlocked, landed 140 cm
                # before the door); now the avoidance routine goes around it toward the door.
                self.run_with_avoidance(lambda:self._return_loop([door],{'index':0},began,limit,deadline))
            finally:
                self.crossing_exit=False
            self.log('exit_crossing_completed',physical_crossing_verified=False)
            # Only resume obstacle detours once the commanded doorway leg is over.
            goals=[start]
            began=time.monotonic()
            self.avoid_count=0      # the leg to the takeoff point gets its full detour budget
        self.run_with_avoidance(lambda:self._return_loop(goals,progress,began,limit,deadline))
        self.log('corridor_return_complete',reference='takeoff_point_estimate',exact_position_verified=False)

    def find_and_approach(self):
        """Find the person and approach. Losing them on the way is NOT a reason to go home without
        the EXIT signal: scan again from here (up to --person-retries times) and keep going."""
        found=self.find_person()
        retries=0
        while found:
            if self.approach_far(): return True
            retries+=1
            if retries>getattr(self.args,'person_retries',0): break
            self.log('person_lost_searching_again',attempt=retries)
            found=self.find_person()
        return False

    def search_and_return(self):
        """Airborne and ready: home reference, search, approach, EXIT, return. The caller
        owns takeoff, the tracker shutdown and landing."""
        self.tracker=RouteTracker(self.drone.tello,self.tracker_calibration(),self.stop).start()
        deadline=time.monotonic()+1.2
        while self.tracker.latest is None:
            self.check()
            if time.monotonic()>deadline: raise RuntimeError('no telemetry for home reference')
            self.stop.wait(.02)
        self.after=time.monotonic()
        plan=getattr(self,'corridor_plan',None)
        if plan:
            # Drone is still facing the entry heading, so its telemetry yaw IS that heading.
            plan['yaw_offset']=wrap(self.tracker.latest.yaw-plan['entry_heading'])
            self.log('corridor_plan_yaw_offset',offset_deg=round(plan['yaw_offset'],1))
        reached=self.find_and_approach()
        if reached:
            if not self.approval(f'FINAL APPROACH to {self.args.final_standoff_cm}cm: person still, guards on'):
                return
            self.after=time.monotonic()
            self.approach_final()
            self.verify_signal()
            try:
                self.signal()
            except RuntimeError as exc:
                # The display is a courtesy to the person; failing to show it is no reason to
                # land beside them. Report it and still fly home (stop requests re-raise).
                if self.stop.is_set(): raise
                self.log('exit_signal_failed',error=repr(exc))
        else:
            self.log('person_not_reached_returning')
        corridor_rescue=bool(plan) and plan.get('door_front') is None     # found in the corridor: no door
        exit_required=bool(plan) and not corridor_rescue and getattr(self.args,'corridor_return',False)
        self.exit_alignment_required=exit_required
        use_door=getattr(self.args,'door_return',False) and not corridor_rescue
        if corridor_rescue:
            prompt=('RETURN: fly back along the recorded path to where the rescue started '
                    '(fallback: recorded path). Obstacles: bounded side-step only')
        elif exit_required:
            prompt=('RETURN: follow the recorded path back first; then find and align with the EXIT doorway '
                    'before the separately approved crossing')
        else:
            prompt=('RETURN: follow the recorded path back first; then, as an aid, look for the doorway '
                    'and centre on it. Obstacles: bounded side-step only')
        if not self.approval(prompt):
            return
        self.return_fused()                 # the recorded path comes first (with the 180 degree turn)
        if exit_required:
            if not use_door:
                raise RuntimeError('exit alignment disabled; corridor crossing stopped')
            if getattr(self.args,'exit_visual_required',False):
                self.align_exit_door()              # old behaviour: an open doorway must be confirmed
            else:
                self.exit_assist()                  # recorded entry path first, the detectors only refine it
            self.return_to_corridor_start(True)
            self.log('search_mission_complete',person_reached=reached,evacuation_verified=False)
            return
        came_home=False
        if use_door:
            try:
                came_home=self.door_assist()
            except RuntimeError as exc:     # an aid must never end the flight
                if self.stop.is_set(): raise
                self.log('door_assist_failed',error=repr(exc))
        centered=came_home and getattr(self,'door_arrival',False)
        if getattr(self,'corridor_plan',None) and getattr(self.args,'corridor_return',False):
            self.return_to_corridor_start(centered)
        self.log('search_mission_complete',person_reached=reached,evacuation_verified=False)

    def mission_search(self):
        airborne=False
        self.tracker=None
        self.avoid_count=0
        self.climbed=False
        try:
            # The whole search/approach/return takes minutes; a flight that starts low lands
            # itself mid-room (seen at ~49-60% starts). Refuse to take off below the minimum.
            try: level=self.drone.tello.get_battery()
            except Exception: level=None
            minimum=getattr(self.args,'min_battery',0)
            if level is not None and level<minimum:
                raise RuntimeError(f'battery {level}% < required {minimum}%: charge before flight')
            if not self.approval('TAKEOFF near the door, nose toward the room: guards on, clear ceiling, '
                                 'operator ready; search -> approach -> EXIT -> return. '
                                 'Desks are NOT detected (flies above desk height); one forward ToF beam only'):
                return
            self.after=time.monotonic()
            self.drone.tello.retry_count=1
            airborne=True
            self.drone.takeoff()
            self.check()
            if self.args.extra_up_cm: self.drone.move_up_cm(self.args.extra_up_cm)
            self.barrier()
            self.search_and_return()
        except Exception as exc:
            self.error=repr(exc)
            self.log('fusion_abort',error=self.error)
        finally:
            if self.tracker:
                try: self.tracker.close()
                except Exception as exc: self.log('tracker_stop_failed',error=repr(exc))
            if airborne:
                try: self.drone.hover()
                except Exception: pass
                self.state='LANDING AT CURRENT POSITION'
                try: self.drone.land()
                except Exception as exc: self.log('landing_unconfirmed',error=repr(exc))
            self.done.set()

    def mission_from_entry(self):
        """Stage 2 of rescue_mission: already airborne just inside the room (the corridor
        stage did takeoff, alignment and entry). Lands at the end, like mission_search."""
        self.tracker=None
        self.avoid_count=0
        self.climbed=False
        try:
            self.after=time.monotonic()
            self.drone.tello.retry_count=1
            self.search_and_return()
        except Exception as exc:
            self.error=repr(exc)
            self.log('fusion_abort',error=self.error)
        finally:
            if self.tracker:
                try: self.tracker.close()
                except Exception as exc: self.log('tracker_stop_failed',error=repr(exc))
            try: self.drone.hover()
            except Exception: pass
            self.state='LANDING AT CURRENT POSITION'
            try: self.drone.land()
            except Exception as exc: self.log('landing_unconfirmed',error=repr(exc))
            self.done.set()

    def mission(self):
        if getattr(self.args,'arm',False) and not getattr(self.args,'ground_first',True):
            return self.mission_search()
        return self.mission_ground_first()

    def mission_ground_first(self):
        airborne=False
        self.tracker=None
        try:
            if not self.args.arm:
                self.preview()
                return
            self.wait_for_person()
            if not self.approval('FUSION TAKEOFF: guards, stationary participant, clear area; '
                                 'approach + EXIT + supervised estimated return; clear landing areas'):
                return
            self.after=time.monotonic()
            self.wait_for_person()
            self.preflight_fusion()
            self.drone.tello.retry_count=1
            airborne=True
            self.drone.takeoff()
            self.check()
            if self.args.extra_up_cm: self.drone.move_up_cm(self.args.extra_up_cm)
            self.barrier()
            self.target()
            self.tracker=RouteTracker(self.drone.tello,self.args.calibration,self.stop).start()
            deadline=time.monotonic()+1.2
            while self.tracker.latest is None:
                self.check()
                if time.monotonic()>deadline: raise RuntimeError('no telemetry for home reference')
                self.stop.wait(.02)
            if not self.approval('FUSION APPROACH: measured calibration, participant stays still; '
                                 f'sensor target {self.args.calibration.target_cm:.0f}cm'):
                return
            self.after=time.monotonic() # never use approval-time images
            self.approach_fused()
            if getattr(self.args,'final_standoff_cm',0):
                if not self.approval(f'FINAL APPROACH to {self.args.final_standoff_cm}cm: '
                                     'participant still, guards on, abort = land in place'):
                    return
                self.after=time.monotonic()
                self.approach_final()
            # Poller is fully joined before EXIT's response-bearing command.
            self.verify_signal()
            self.signal()
            if not self.approval('FUSION RETURN: person stays STILL; surveyed path/rotation area clear; '
                                 'dead-reckoned return, not exact localization'):
                return
            self.return_fused()
            self.log('fusion_test_complete',return_performed=True,evacuation_verified=False)
        except Exception as exc:
            self.error=repr(exc)
            self.log('fusion_abort',error=self.error)
        finally:
            if self.tracker:
                try: self.tracker.close()
                except Exception as exc: self.log('tracker_stop_failed',error=repr(exc))
            if airborne:
                try: self.drone.hover()
                except Exception: pass
                self.state='LANDING AT CURRENT POSITION'
                try: self.drone.land()
                except Exception as exc: self.log('landing_unconfirmed',error=repr(exc))
            self.done.set()


def return_block_reason(result,sample,now,after,calibration,image_age=.5,tof_age=.3):
    if result is None or not result.usable(now,after,image_age): return 'image_stale'
    # People, windows, mirrors and doors in view do NOT stop the return by themselves: only a
    # real ToF reading under RETURN_CLEARANCE_CM does (camera and ToF together = collision risk).
    # Glass the ToF sees through is the known blind spot of this rule.
    if sample is None or not 0<=now-sample.requested_at<=tof_age: return 'tof_stale'
    if not sample.requested_at<=sample.received_at<=now or sample.received_at-sample.requested_at>tof_age:
        return 'tof_reply_late'
    # inf = nothing within ToF range (free); None/NaN = invalid reading; <60cm = too close.
    if sample.cm is None or not sample.cm>=RETURN_CLEARANCE_CM: return 'clearance_unknown_or_short'
    if abs(sample.requested_at-result.frame.decoded_at)>max(.35,image_age): return 'sensor_time_skew'
    return None


if __name__=='__main__': main(FusionRuntime)
