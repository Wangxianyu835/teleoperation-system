"""Unified robot control and replay application boundary."""
from pathlib import Path
from time import monotonic_ns
import numpy as np
from teleoperation.robots.control_spec import resolve_robot_targets


def _ffg_side_values(args, suffix):
    return {side: value for side in ('left', 'right')
            if (value := getattr(args, f'{side}_{suffix}', None)) is not None}


def _ta_paths(args):
    pairs = getattr(args, 'ta_map', None) or ()
    paths = {robot: Path(path) for robot, path in pairs}
    if len(paths) != len(pairs):
        raise ValueError('Provide only one LTA mapping per robot')
    return paths


class _TACaptureGuide:
    """Prompt at real-time stage boundaries while the CAN worker records."""

    def __init__(self, side, waiting_since_ns, action):
        self.sides = ('left', 'right') if side == 'both' else (side,)
        self.action = action
        self.side = side
        if action == 'shoulder-pitch':
            arm = {'left': '左臂', 'right': '右臂', 'both': '双臂'}[side]
            title = f'{arm}肩前抬'
            move_out = f'从肩膀慢慢向前抬起{arm}，约 20–30 度，保持肘弯曲程度和手腕姿势。'
            move_back = f'慢慢放下{arm}，回到开始时的自然下垂姿势。'
        else:
            elbow = {'left': '左肘', 'right': '右肘', 'both': '双肘'}[side]
            title = elbow
            move_out = f'慢慢弯曲{elbow}，肩膀和手腕尽量保持不动。'
            move_back = f'慢慢伸回{elbow}，回到开始时的姿势。'
        self.stages = (
            (2, '保持起始姿势，肩、肘、腕都先别动。'),
            (2, move_out),
            (2, move_back),
            (2, move_out),
            (2, move_back),
            (1, '保持起始姿势，直到终端提示录制完成。'),
        )
        self.waiting_since_ns = waiting_since_ns
        self.stage_starts_ns = []
        self.deadline_ns = waiting_since_ns
        self.complete = False
        self._print(f'准备录制{title}。请摆好起始姿势，等待 CAN 数据和动作提示。')

    def advance(self, samples, now_ns):
        if not self.stage_starts_ns and not all(
                side in samples and not samples[side].fault_mask for side in self.sides):
            if now_ns - self.waiting_since_ns >= 15_000_000_000:
                raise RuntimeError('15 秒内未收到所选侧的有效 LTA CAN 数据。请检查供电和 CAN 连接。')
            return
        if now_ns < self.deadline_ns:
            return
        index = len(self.stage_starts_ns)
        if index == len(self.stages):
            self.complete = True
            return
        duration, instruction = self.stages[index]
        self.stage_starts_ns.append(now_ns)
        self.deadline_ns = now_ns + duration * 1_000_000_000
        self._print(f'[{index + 1}/{len(self.stages)}] {instruction}（{duration} 秒）')

    @staticmethod
    def _print(message):
        import sys
        print(f'[LTA] {message}', file=sys.stderr, flush=True)


def preflight(args):
    targets=resolve_robot_targets(args.robot,args.robots)
    if getattr(args, 'preview', False) and (args.source != 'camera' or args.headless):
        raise ValueError('--preview requires a live camera and windowed control')
    if getattr(args,'grasp_intent','off')!='off' and (args.source!='camera' or args.parts=='arms'):
        raise ValueError('--grasp-intent requires camera control with hands enabled')
    if args.frames<0 or not np.isfinite(args.fps) or args.fps<0: raise ValueError('Invalid frames/fps')
    if args.arm_calibrate_frames<1 or args.width<1 or args.height<1:raise ValueError('Invalid calibration/image dimensions')
    from teleoperation.retargeting.hand.joint_commands import JointCommandPipeline
    JointCommandPipeline({},filter_mode=args.joint_filter,alpha=args.filter_alpha,
        max_velocity=args.joint_max_velocity,kalman_q=args.kalman_q,kalman_r=args.kalman_r)
    if args.source=='visionpro':
        if (args.ip is None)==(args.input_h5 is None):
            raise ValueError('Vision Pro requires exactly one of --ip or --input-h5')
        if 'tron2a_l21' in targets and args.parts!='hands':
            raise ValueError('TRON2A VR arm mapping is not supported; choose hands only')
    elif args.ip is not None or args.input_h5 is not None:
        raise ValueError('VR options require --source visionpro')
    ports = _ffg_side_values(args, 'port')
    ffg_calibrations = _ffg_side_values(args, 'calibration')
    ffg_age = getattr(args, 'ffg_age_ms', None)
    ta_can, ta_replay = getattr(args, 'ta_can', None), getattr(args, 'ta_replay', None)
    ta_record = getattr(args, 'ta_record', None)
    ta_paths = _ta_paths(args)
    ta_enabled = bool(ta_can or ta_replay)
    if getattr(args, 'ta_calibration_action', None) and not (ta_can and ta_record and not ta_paths):
        raise ValueError('--ta-calibration-action requires guided --ta-can recording without --ta-map')
    if args.source == 'ffg':
        if 'tron2a_l21' in targets:
            raise ValueError('FFG robot control requires h1_2, gr1_t2 or g1')
        if args.parts != 'hands' and not ta_enabled:
            raise ValueError('Choose --parts hands or supply --ta-can or --ta-replay for the arms')
        selected_sides = set() if args.parts == 'arms' else (
            {'left', 'right'} if args.side == 'both' else {args.side})
        if ports.keys() != selected_sides or ffg_calibrations.keys() != selected_sides:
            raise ValueError('Provide an FFG port and calibration for each selected side')
        port_names = [port.strip().casefold() for port in ports.values()]
        if any(port in ('', 'auto') for port in port_names) or len(set(port_names)) != len(port_names):
            raise ValueError('Each FFG side requires an explicit, distinct serial port')
        if ffg_age is not None and (not np.isfinite(ffg_age * 1_000_000) or ffg_age < 0.000001):
            raise ValueError('--ffg-age-ms must be positive and finite')
        if args.backend == 'nn' or args.hand_checkpoint:
            raise ValueError('FFG uses the calibrated joint mapping; NN and checkpoints require camera or Vision Pro')
    elif ports or ffg_calibrations or ffg_age is not None:
        raise ValueError('FFG serial and calibration options require --source ffg')
    if ta_enabled:
        if args.source != 'ffg' or args.parts == 'hands':
            raise ValueError('LTA inputs require --source ffg and --parts arms or both')
        if ta_can and ta_replay or ta_record and not ta_can:
            raise ValueError('Choose one LTA input. --ta-record requires a live CAN adapter')
        if set(ta_paths) != set(targets) and (ta_paths or not (ta_record and args.parts == 'arms')):
            raise ValueError('Provide one --ta-map per selected robot, or record CAN with --parts arms to calibrate')
        age, rate, timeout = args.ta_age_ms, args.ta_rate_hz, args.ta_timeout_ms
        if not np.isfinite((age, rate, timeout)).all() or not (
                1 <= rate <= 200 and 0.1 <= timeout <= min(1000 / rate, age) and age <= 1000):
            raise ValueError('LTA requires 1–200 Hz and a positive timeout within the poll period and sample age')
    elif ta_paths or ta_record:
        raise ValueError('LTA mapping and recording require a CAN input')
    arms=args.parts!='hands'
    if args.source == 'camera' and arms and 'tron2a_l21' in targets:
        if args.tron2a_calibration is None:
            raise ValueError('TRON2A camera arms require --tron2a-calibration')
    if args.tron2a_calibration is not None and ('tron2a_l21' not in targets or not arms):
        raise ValueError('TRON2A calibration only applies to its enabled arms')
    pairs=args.hand_checkpoint or []
    if len(dict(pairs))!=len(pairs): raise ValueError('Duplicate hand checkpoints')
    checkpoints={name:Path(path) for name,path in pairs}
    models={('l21' if n=='tron2a_l21' else n) for n in targets} if args.parts!='arms' else set()
    if (args.backend=='dex' or not models) and checkpoints: raise ValueError('No NN weights apply to this configuration')
    if args.backend=='nn' and models!=set(checkpoints): raise ValueError('Provide one shared checkpoint per selected hand model')
    input_paths = [*checkpoints.values(), *ffg_calibrations.values(), *ta_paths.values(),
                   args.input_h5, args.tron2a_calibration, ta_replay]
    for path in input_paths:
        if path is not None and not path.is_file(): raise FileNotFoundError(path)
    for path in (args.record_results,args.report,ta_record):
        if path is not None and path.exists(): raise FileExistsError(path)
    destinations=[p.resolve() for p in (args.record_results,args.report,ta_record) if p is not None]
    inputs=[p.resolve() for p in input_paths if p is not None]
    if len(destinations)!=len(set(destinations)) or set(destinations).intersection(inputs):
        raise ValueError('Outputs must differ from inputs and each other')
    if args.tron2a_urdf is not None and ('tron2a_l21' not in targets or not arms):
        raise ValueError('TRON2A URDF applies only to selected TRON2A arms')
    visibility=getattr(args,'pose_min_visibility',None)
    if visibility is not None and (not np.isfinite(visibility) or not 0<=visibility<=1):
        raise ValueError('Pose visibility must be within [0,1]')
    return targets,checkpoints


def validate_camera_resources(args):
    from .realtime_hand_sim import resolve_model_asset
    args.model_asset_path = resolve_model_asset(args.model_asset_path)
    if args.parts != 'hands' and not args.pose_model_asset_path.is_file():
        raise FileNotFoundError(args.pose_model_asset_path)


def run(args):
    import time
    import json
    from contextlib import ExitStack
    from teleoperation.robots.control_spec import load_robot_control_spec
    from teleoperation.simulation.robot_backends import SimulationGroup
    from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder
    from .robot_session import RobotControlSession
    import os
    import hashlib
    from teleoperation.runtime_environment import cache_environment
    os.environ.update(cache_environment(create=True))
    targets,checkpoints=preflight(args)
    if args.source=='camera':
        validate_camera_resources(args)
    specs={n:load_robot_control_spec(n,resource_overrides={'parts':args.parts,'side':args.side,
             **({'urdf_path':args.tron2a_urdf} if n=='tron2a_l21' and args.tron2a_urdf else {})}) for n in targets}
    ta_paths = _ta_paths(args)
    ta_mappers = {}
    if ta_paths:
        from teleoperation.retargeting.arm.linker_ta_mapping import NativeLinkerTAArmMapper
        ta_mappers = {name: NativeLinkerTAArmMapper(specs[name], path) for name, path in ta_paths.items()}
    use_ta = bool(args.ta_can or args.ta_replay)
    ta_execution = {name: {'arm_rest_pose_rad': mapper.rest_pose_rad} for name, mapper in ta_mappers.items()
                    if mapper.rest_pose_rad}
    # Validate the selected hand mapping or weights before opening the device or GUI.
    ffg_hand = hand_selection = None
    if args.source == 'ffg':
        from .ffg_hand_control import FFGHandRetargeter
        hands = {hand.key: hand for spec in specs.values() for hand in spec.hand_specs.values()}
        ffg_hand = FFGHandRetargeter(
            hands, _ffg_side_values(args, 'calibration'), args.ffg_age_ms or 100,
        )
    else:
        from .hand_backend import build_target_hand_retargeters
        hand_selection=build_target_hand_retargeters(specs.values(),args.backend,checkpoints,args.device)
    calibration = tron_controller = None
    if 'tron2a_l21' in specs and args.parts != 'hands':
        from teleoperation.retargeting.arm.calibration import ArmCalibration
        from teleoperation.retargeting.arm.retargeter import Tron2ADualArmController
        calibration=ArmCalibration.load(args.tron2a_calibration)
        if ('synthetic' in str(calibration.metadata.get('capture_kind','')).lower()
                or '.synthetic.' in args.tron2a_calibration.name.lower()):
            raise ValueError('Synthetic calibration is for offline validation only')
        sides=('left','right') if args.side=='both' else (args.side,)
        tron_controller=Tron2ADualArmController(calibration,specs['tron2a_l21'].urdf_path,
            input_mode='camera_world',orientation_mode=args.tron2a_orientation_mode,sides=sides)
        # Validate the inactive reference too: its joints remain under holding motors.
        from teleoperation.retargeting.arm.ik import load_arm_specification
        for side in ('left','right'):
            arm=load_arm_specification(specs['tron2a_l21'].urdf_path,side)
            if np.any(calibration.safe_q[side]<arm.lower) or np.any(calibration.safe_q[side]>arm.upper):
                raise ValueError('TRON2A safe reference violates URDF limits')
        if args.pose_min_visibility is None:
            args.pose_min_visibility=calibration.metadata.get('min_visibility',.7)
    if args.pose_min_visibility is None: args.pose_min_visibility=.7
    if not np.isfinite(args.pose_min_visibility) or not 0<=args.pose_min_visibility<=1:
        raise ValueError('Pose visibility must be within [0,1]')
    asset_paths={s.urdf_path.resolve() for s in specs.values() if s.urdf_path is not None}
    asset_paths.update(p.resolve() for p in (args.model_asset_path,args.pose_model_asset_path) if p is not None)
    if any(p is not None and p.resolve() in asset_paths for p in (args.report,args.record_results,args.ta_record)):
        raise ValueError('Output must not overwrite robot or detector assets')
    with ExitStack() as resources:
        group=SimulationGroup(gui=not args.headless); resources.callback(group.close)
        backends={n:RobotPartSceneBuilder().build(s,group=group,
                     base_pose=(i*2.2,0.,.8) if len(specs)>1 else None,
                     calibration=calibration if n=='tron2a_l21' else None,geometry=args.geometry,
                     solve_arms=not use_ta,execution_config=ta_execution.get(n))
                  for i,(n,s) in enumerate(specs.items())}
        camera_arms = None
        if args.source == 'camera' and args.parts != 'hands':
            from .mediapipe_robot_arms import CameraArmControllers
            camera_arms = CameraArmControllers(backends, args, tron_controller)
        session=RobotControlSession(backends,camera_arms=camera_arms,backend=args.backend,checkpoints=checkpoints,device=args.device,
                    arm_calibrate_frames=args.arm_calibrate_frames,source_kind=args.source,hand_selection=hand_selection,
                    ffg_hand=ffg_hand, ta_mappers=ta_mappers, ta_age_ms=args.ta_age_ms,
                    grasp_intent=getattr(args,'grasp_intent','off'),
                    command_options={'filter_mode':args.joint_filter,'alpha':args.filter_alpha,
                        'max_velocity':args.joint_max_velocity,'kalman_q':args.kalman_q,'kalman_r':args.kalman_r})
        resources.callback(session.close)
        writer=None
        ta_metadata = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in ta_paths.items()}
        if args.record_results is not None:
            from teleoperation.data.robot_command_recording import RobotCommandWriter
            metadata={'source':args.source,'parts':args.parts,'side':args.side,'geometry':args.geometry,
                      'backend':'ffg' if ffg_hand is not None else args.backend,
                      'execution_config':{name:dict(getattr(b,'execution_config',{})) for name,b in backends.items()},
                      'hand_checkpoint_sha256':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in checkpoints.items()}}
            from teleoperation.runtime_metadata import runtime_metadata
            metadata['runtime']=runtime_metadata()
            if use_ta:
                metadata['ta_map_sha256'] = ta_metadata
            if calibration is not None:
                metadata['calibration']=calibration.to_dict()
                metadata['calibration_sha256']=hashlib.sha256(args.tron2a_calibration.read_bytes()).hexdigest()
            writer=resources.enter_context(RobotCommandWriter(args.record_results,specs,metadata))
        source=_open_source(args); resources.callback(source.close if hasattr(source,'close') else source.release)
        if ffg_hand is not None:
            source.start()
        ta_source = ta_guide = None
        if use_ta:
            from teleoperation.inputs.linker_ta_can import LinkerTACANReplay, LinkerTACANSource
            if args.ta_replay:
                ta_source = LinkerTACANReplay(resources.enter_context(args.ta_replay.open(encoding='utf-8')))
            else:
                recording = None
                if args.ta_record:
                    args.ta_record.parent.mkdir(parents=True, exist_ok=True)
                    recording = resources.enter_context(args.ta_record.open('x', encoding='utf-8'))
                ta_source = LinkerTACANSource.from_adapter(
                    *args.ta_can, rate_hz=args.ta_rate_hz, timeout_ms=args.ta_timeout_ms, recording=recording,
                )
                resources.callback(ta_source.close)
            ta_origin_ns = monotonic_ns()
            if args.ta_record and not ta_mappers:
                ta_guide = _TACaptureGuide(args.side, ta_origin_ns, args.ta_calibration_action or 'elbow')
            if args.ta_can:
                ta_source.start()
        from .camera_preview import open_control_preview
        preview = open_control_preview(args, resources, source,
                                       status=None if camera_arms is None else camera_arms.preview_status)
        count=0; origin=None; previous=None; started=time.perf_counter(); replaying=args.input_h5 is not None
        try:
            while group.scene.alive() and (not args.frames or count<args.frames):
                tick=time.perf_counter()
                try:
                    if ffg_hand is not None:
                        raw = source.latest()
                    else:
                        raw=source.next_teleop_observation() if hasattr(source,'next_teleop_observation') else source.next_observation()
                except StopIteration:break
                if preview is not None and preview():
                    break
                from teleoperation.contracts.observations import RawHandFrame,RawTeleopObservation
                if raw is None and args.source=='visionpro':raw=RawHandFrame({'left':None,'right':None},time.time(),'visionpro')
                hands=None if ffg_hand is not None else (raw.hands if isinstance(raw,RawTeleopObservation) else raw)
                stamp=time.time() if hands is None else float(hands.timestamp)
                if replaying:
                    if previous is not None and stamp<=previous:raise ValueError('Recorded source time must strictly increase')
                    if origin is None:origin=stamp
                    seconds=stamp-origin
                else:seconds=time.perf_counter()-started
                ta_options = {}
                if ta_source is not None:
                    now_ns = monotonic_ns()
                    seconds = (now_ns - ta_origin_ns) / 1e9
                    ta_samples = ta_source.latest(now_ns)
                    if ta_guide is not None:
                        ta_guide.advance(ta_samples, now_ns)
                        if ta_guide.complete:
                            break
                    ta_options = dict(ta_samples=ta_samples, ta_now_ns=now_ns,
                                      ta_origin_ns=ta_origin_ns)
                batch=session.next_batch(raw,count,seconds,new_observation=raw is not None,**ta_options)
                dt=1/30 if previous is None else (stamp-previous if replaying else seconds-last_seconds)
                try:receipt=session.submit(batch,steps=max(1,min(24,round(min(dt,.1)*240))))
                except BaseException:
                    if writer is not None and session.output.last_receipt is not None and session.output.last_receipt.frame_id==count:
                        writer.append(batch,session.output.last_receipt)
                    raise
                if writer is not None:writer.append(batch,receipt)
                previous=stamp; last_seconds=seconds; count+=1
                if args.fps and not (replaying and args.headless):time.sleep(max(0.,1/args.fps-(time.perf_counter()-tick)))
        except KeyboardInterrupt:
            if writer is not None:writer.abort('keyboard interrupt')
        from teleoperation.runtime_metadata import runtime_metadata
        report={'runtime':runtime_metadata(),'targets':list(targets),'parts':args.parts,'side':args.side,'source':args.source,
                'arm_mode':'off' if args.parts=='hands' else 'wrist' if args.source=='visionpro' else ('calibrated-tron2a-lm' if targets==('tron2a_l21',) else 'per-robot-camera'),'frames':count,
                'physics_frames':group.scene.frames,'hardware_verified':False,
                'hands':session.commands.summary(),
                'grasp_intent':session.grasp_intent_summary()}
        if camera_arms is not None:
            report['arms'] = camera_arms.summary()
        if ffg_hand is not None:
            report['ffg'] = ffg_hand.summary()
        if ta_source is not None:
            if args.ta_can:
                ta_source.close()
            report['arm_mode'] = 'lta-can-joints' if ta_mappers else 'lta-can-recording'
            report['ta'] = {**ta_source.summary(), 'map_sha256': ta_metadata}
            if ta_guide is not None:
                report['ta']['capture_guide'] = {
                    'action': ta_guide.action, 'side': ta_guide.side,
                    'complete': ta_guide.complete, 'stage_starts_ns': ta_guide.stage_starts_ns,
                }
                status = '录制完成' if ta_guide.complete else '已停止录制，动作提示尚未走完'
                ta_guide._print(f'{status}。文件已保存到 {args.ta_record.resolve()}')
            if session.ta_arms is not None:
                report['arms'] = session.ta_arms.summary()
        if writer is not None:
            writer.set_metadata('grasp_intent', report['grasp_intent'])
            writer.set_metadata('arm_mode', report['arm_mode'])
            writer.set_metadata('hands', report['hands'])
            if ffg_hand is not None:writer.set_metadata('ffg', report['ffg'])
            if camera_arms is not None:writer.set_metadata('arms',report['arms'])
            if ta_source is not None:
                writer.set_metadata('ta', report['ta'])
                if 'arms' in report:
                    writer.set_metadata('arms', report['arms'])
        if args.report:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            with args.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
        print(json.dumps(report))
    return 0


def _open_source(args):
    if args.source == 'ffg':
        import logging
        from teleoperation.inputs.ffg import LiveFFG
        ports = {side: port.strip() for side, port in _ffg_side_values(args, 'port').items()}
        return LiveFFG(ports, logging.getLogger(__name__))
    if args.source == 'visionpro':
        from teleoperation.inputs.visionpro import VisionProInput, VisionProReplayInput
        return VisionProReplayInput(args.input_h5, args.side) if args.input_h5 else VisionProInput(args.ip, args.side)
    from teleoperation.inputs.mediapipe import MediaPipeCameraInput
    camera = MediaPipeCameraInput(args.model_asset_path, args.camera_index,
        width=args.width, height=args.height, fps=max(1,round(args.fps or 30)),
        invalid_hand_as_missing=True,
        pose_model_asset_path=args.pose_model_asset_path if args.parts != 'hands' else None,
        pose_min_visibility=args.pose_min_visibility)
    return _CameraSource(camera, args.parts != 'hands')


class _CameraSource:
    def __init__(self, camera, arms):
        self.camera = self._input = camera
        self.arms = arms
        self.last_raw_frame = None

    def next_teleop_observation(self):
        from dataclasses import replace
        if self.arms:
            raw = self.camera.next_teleop_observation()
            if raw is None:return None
            hands = raw.hands
            if hands.timestamp != raw.upper_body.timestamp:
                raise ValueError('Camera hands and Pose must have matching timestamps')
        else:
            raw = None
            hands = self.camera.next_observation(include_world=True)
        if hands is None:return None
        if hands.metadata.get('timestamp_unit','unix_ms') != 'unix_ms':
            raise ValueError('Camera input must declare Unix milliseconds')
        stamp = float(hands.timestamp) / 1000.
        hands = replace(hands, timestamp=stamp, metadata={**hands.metadata, 'raw_timestamp_ms':hands.timestamp, 'timestamp_unit':'unix_seconds'})
        self.last_raw_frame = {**hands.hands, 'timestamp':stamp}
        if raw is None:
            return hands
        self.last_raw_frame['arms'] = raw.upper_body.arms
        return replace(raw, hands=hands, upper_body=replace(raw.upper_body, timestamp=stamp))

    def close(self):
        self.camera.close()



def replay(args):
    import json
    import time
    from contextlib import ExitStack
    from teleoperation.data.robot_command_recording import load_robot_recording
    from teleoperation.simulation.robot_backends import SimulationGroup
    from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder
    from teleoperation.simulation.robot_output import RobotOutput
    import os
    from teleoperation.runtime_environment import cache_environment
    os.environ.update(cache_environment(create=True))
    targets=resolve_robot_targets(args.robot,args.robots)
    if args.report is not None and args.report.exists():raise FileExistsError(args.report)
    if args.report is not None and args.report.resolve()==args.input.resolve():raise ValueError('Report must differ from input')
    recording=load_robot_recording(args.input,targets)
    configs=recording.metadata.get('execution_config',{})
    for name,spec in recording.specs.items():
        if name=='tron2a_l21' and spec.display!='hands':
            config=configs.get(name)
            if not isinstance(config,dict):raise ValueError('Missing recorded TRON2A scene configuration')
            for side in ('left','right'):
                q=np.asarray(config['safe_q'][side],dtype=float);pose=np.asarray(config['hand_mount_pose'][side],dtype=float)
                if q.shape!=(7,) or pose.shape!=(7,) or not np.isfinite(q).all() or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1)>1e-5:
                    raise ValueError('Invalid recorded TRON2A execution pose')
    with ExitStack() as resources:
        group=SimulationGroup(gui=not args.headless);resources.callback(group.close)
        backends={name:RobotPartSceneBuilder().build(spec,group=group,execution_only=True,
            execution_config=configs.get(name),geometry=args.geometry,
            base_pose=configs.get(name,{}).get('base_pose', (i*2.2,0.,.8) if len(targets)>1 else None))
            for i,(name,spec) in enumerate(recording.specs.items())}
        output=RobotOutput(backends);resources.callback(output.close)
        count=steps_total=0;previous=None;started=time.perf_counter();first=None
        try:
            for batch,recorded_receipt in recording.iter_frames():
                if not group.scene.alive():break
                seconds=next(iter(batch.values())).timestamp
                if first is None:first=seconds
                if not args.headless:time.sleep(max(0.,seconds-first-(time.perf_counter()-started)))
                dt=next(iter(recorded_receipt.physics_dt.values()))
                if previous is not None and dt!=previous:raise ValueError('Changing physics dt is unsupported')
                if previous is None:
                    group.time_step=dt;group.scene.p.setTimeStep(dt,physicsClientId=group.scene.cid)
                steps=next(iter(recorded_receipt.steps.values()))
                output.submit(batch,steps=steps)
                previous=dt;count+=1;steps_total+=steps
        except KeyboardInterrupt:pass
        report={'targets':list(targets),'frames':count,'physics_steps':steps_total,
            'scene_selection':{name:{'parts':s.display,'side':s.side} for name,s in recording.specs.items()},
            'recorded_geometry':recording.metadata.get('geometry'),'geometry':args.geometry,
            'command_source':'accepted_recording','hardware_verified':False}
        if args.report:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            with args.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
        print(json.dumps(report))
    return 0
