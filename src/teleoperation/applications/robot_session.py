"""One observation fans out to independent per-target command producers."""
from collections import Counter
from dataclasses import replace
from types import MappingProxyType
import numpy as np
from teleoperation.contracts.robot_control import RobotPartCommand
from teleoperation.contracts.observations import RawTeleopObservation
from teleoperation.applications.native_hand_processing import UnifiedHandPipeline
from teleoperation.applications.hand_backend import build_target_hand_retargeters
from teleoperation.applications.robot_commands import RobotCommandAssembler
from teleoperation.retargeting.hand.joint_commands import JointCommandPipeline
from teleoperation.simulation.robot_output import RobotOutput


class RobotControlSession:
    def __init__(self,backends,*,backend='dex',checkpoints=None,device='cpu',
                 arm_calibrate_frames=15,source_kind='camera',command_options=None,hand_selection=None,
                 grasp_intent='off',camera_arms=None,ffg_hand=None,ta_mappers=None,ta_age_ms=100.,
                 initial_positions=None):
        if grasp_intent not in ('off', 'pinch-fist'):
            raise ValueError('Unknown grasp-intent mode')
        if grasp_intent != 'off' and (source_kind != 'camera' or not any(
                backend.spec.hand_specs for backend in backends.values())):
            raise ValueError('grasp-intent requires camera control with hands enabled')
        self._grasp_mode = grasp_intent
        self._grasp_intents = MappingProxyType({})
        self._grasp_source_time = None
        self._grasp_counts = ({side: Counter() for side in ('left', 'right')}
                              if grasp_intent != 'off' else None)
        self.backends=dict(backends); self.output=RobotOutput(backends)
        self.specs={n:b.spec for n,b in backends.items()}; self.source_kind=source_kind
        initial={}
        for name,b in backends.items():
            base=b.spec.reference_frame(0,0.)
            values=b.read_state() if initial_positions is None else initial_positions[name]
            initial[name]=replace(base,parts={k:replace(p,positions=values[k]) for k,p in base.parts.items()})
        self.assembler=RobotCommandAssembler(self.specs,initial)
        self.ta_arms = None
        if ta_mappers:
            from .linker_ta_arm_control import LinkerTAArmControl
            self.ta_arms = LinkerTAArmControl(backends, ta_mappers, initial, max_age_ms=ta_age_ms)
        if (source_kind == 'ffg') != (ffg_hand is not None):
            raise ValueError('FFG control requires its calibrated hand retargeter')
        self.ffg_hand = ffg_hand
        if self.ffg_hand is None:
            self.pipeline = UnifiedHandPipeline()
            self.hand_specs,self.retargeter=(hand_selection if hand_selection is not None else
                build_target_hand_retargeters(self.specs.values(),backend,checkpoints or {},device))
        else:
            self.hand_specs = ffg_hand.specs
        hand_initial={}
        for name,spec in self.specs.items():
            for side,hand in spec.hand_specs.items():
                p=initial[name].parts[side+'_hand']; named=dict(zip(p.joint_names,p.positions))
                hand_initial[hand.key]=[named[n] for n in hand.independent_joint_names]
        self.commands=JointCommandPipeline(self.hand_specs,initial=hand_initial,**(command_options or {}))
        self.wrists={}; self.previous_time=None; self.previous_frame=None
        self._source_timestamp=None
        self.camera_arms=camera_arms
        self._pending_batch=None
        self._pending_time=None
        if source_kind=='camera' and any(k.endswith('_arm') for spec in self.specs.values() for k in spec.parts):
            if camera_arms is None:
                raise ValueError('Camera arms require the MediaPipe/Paper controller')
        if source_kind=='visionpro':
            from teleoperation.simulation.wrist_control import WristSceneController
            for name,b in backends.items():
                if b.driver is None:continue
                b.driver.lock_others=True
                for adapter in b.driver.ik.values():adapter.ik_lock_others=True
                self.wrists[name]=WristSceneController(b.driver)

    @property
    def grasp_intents(self):
        """Latest immutable intents keyed by actual camera side."""
        return self._grasp_intents

    def grasp_intent_summary(self):
        report = {'mode': self._grasp_mode}
        if self._grasp_counts is not None:
            from teleoperation.retargeting.hand.grasp_intent import DETECTOR_PARAMETERS
            report.update(parameters=dict(DETECTOR_PARAMETERS),
                          counts={side: dict(counts) for side, counts in self._grasp_counts.items()},
                          spec_hashes={'/'.join(key): spec.spec_hash for key, spec in self.hand_specs.items()})
        return report

    def _update_grasp_intents(self, hands):
        from teleoperation.retargeting.hand.grasp_intent import detect_grasp_intent

        stamp = hands.timestamp
        if self._grasp_source_time is not None and stamp <= self._grasp_source_time:
            return
        points = hands.world_hands
        intents = {side: detect_grasp_intent(None if points is None else points[side], timestamp=stamp)
                   for side in self._grasp_counts}
        for side, intent in intents.items():
            self._grasp_counts[side][intent.kind if intent.valid else 'invalid'] += 1
        self._grasp_intents = MappingProxyType(intents)
        self._grasp_source_time = stamp

    def next_batch(self,raw,frame_id,control_seconds,*,new_observation=True,source_now_s=None,
                   integration_dt=None, motion_allowed=True, ta_samples=None, ta_now_ns=None,
                   ta_origin_ns=None):
        if not motion_allowed:
            raw, new_observation = None, False
        if (not np.isfinite(control_seconds) or control_seconds < 0
                or isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer))
                or frame_id < 0 or self.previous_frame is not None and frame_id <= self.previous_frame
                or self.previous_time is not None and control_seconds <= self.previous_time):
            raise ValueError('Session control frame and time must strictly increase')
        hands=raw.hands if isinstance(raw,RawTeleopObservation) else raw
        if self.source_kind=='camera' and hands is not None and new_observation:
            if hands.timestamp is None or not np.isfinite(hands.timestamp):
                raise ValueError('Camera source time must be finite')
            if self._source_timestamp is not None and hands.timestamp <= self._source_timestamp:
                new_observation=False
            elif self.camera_arms is not None:
                self.camera_arms.validate_observation(raw)
        dt=.01 if self.previous_time is None else control_seconds-self.previous_time
        if integration_dt is not None:dt=integration_dt
        if not np.isfinite(dt) or dt<=0:raise ValueError('Session integration time must be finite and positive')
        updates={n:{} for n in self.specs}
        if self.ffg_hand is not None:
            results = self.ffg_hand.retarget(raw or {}) if motion_allowed else {}
        else:
            window=self.pipeline.process_window(hands) if self.hand_specs and new_observation and hands is not None else None
            results={} if window is None else self.retargeter.retarget(window)
        if (self._grasp_counts is not None and new_observation and hands is not None
                and hands.source != 'visionpro'):
            self._update_grasp_intents(hands)
        for name,spec in self.specs.items():
            for side,hand in spec.hand_specs.items():
                # The assembler holds the accepted command between arrivals.
                # Waiting must not reset filters or input timing.
                if self.ffg_hand is not None:
                    if hand.key not in results:
                        continue
                elif not new_observation:
                    continue
                result=results.get(hand.key)
                command=self.commands.missing(hand.key,control_seconds) if result is None else self.commands.update(result,control_seconds)
                valid=result is not None and result.valid
                if valid:
                    if self.ffg_hand is not None:
                        source_time, timebase = result.timestamp, 'ffg_host_monotonic_s'
                    else:
                        source_time, timebase = hands.timestamp, hands.metadata.get('timestamp_unit','sensor_seconds')
                    updates[name][side+'_hand']=RobotPartCommand(command.joint_names,command.positions,
                        source_time,timebase,True,'tracking')
            if self.source_kind!='visionpro':
                continue
            b=self.backends[name]
            if b.driver is None:continue
            produced=self.wrists[name].solve_vr(hands,dt)
            for side,reports in produced.items():
                report=reports.get(name)
                if self.source_kind=='visionpro':
                    wrist=None if hands.wrists is None else hands.wrists.get(side)
                    source_time=None if wrist is None else wrist.timestamp
                    timebase='visionpro_wrist_s'
                if report is None or source_time is None:continue
                # Omit rejected updates so the assembler retains its last legal command.
                if not report.get('accepted',True):continue
                if self.source_kind=='camera' and not raw.upper_body.valid.get(side,False):continue
                if self.source_kind=='visionpro':
                    tracker=self.wrists[name].trackers[side]
                    if (hands.wrists is None or hands.wrists.get(side) is None
                            or not hands.wrists[side].orientation_valid
                            or tracker.status not in ('tracking','reacquiring')):continue
                names=spec.parts[side+'_arm'].joint_names
                updates[name][side+'_arm']=RobotPartCommand(names,[report['joints'][n] for n in names],source_time,timebase,True,'tracking')
        if self.camera_arms is not None and motion_allowed:
            for name, parts in self.camera_arms.solve(raw, dt, control_seconds=control_seconds,
                                                      new_observation=new_observation).items():
                updates[name].update(parts)
        if self.ta_arms is not None and motion_allowed:
            for name, parts in self.ta_arms.updates(
                    ta_samples or {}, self.assembler.previous, now_ns=ta_now_ns,
                    origin_ns=ta_origin_ns, dt=dt).items():
                updates[name].update(parts)
        batch=MappingProxyType({n:self.assembler.prepare(n,frame_id,control_seconds,updates[n]) for n in self.specs})
        self._pending_batch=batch
        self._pending_time=control_seconds
        if self.source_kind=='camera' and hands is not None and new_observation:
            self._source_timestamp=hands.timestamp
        return batch

    def submit(self,batch,*,steps):
        if batch is not self._pending_batch:
            raise ValueError('Submit the current prepared session batch')
        try:
            receipt=self.output.submit(batch,steps=steps)
        except BaseException:
            self._pending_batch=None
            raise
        for frame in batch.values():self.assembler.commit(frame)
        self.previous_time=self._pending_time
        self.previous_frame=next(iter(batch.values())).frame_id
        if self.camera_arms is not None:
            self.camera_arms.capture_actual()
        if self.ta_arms is not None:
            self.ta_arms.capture_actual(batch, self.output.read_state())
        self._pending_batch=None
        return receipt

    def close(self):self.output.close()
