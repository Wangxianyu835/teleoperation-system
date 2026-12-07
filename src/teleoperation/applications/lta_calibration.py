"""Record and review all Linker TA arm motions in one terminal session."""

from contextlib import contextmanager
import json
import math
import os
from time import monotonic_ns, sleep
from threading import Lock

import numpy as np

from teleoperation.data.transaction import atomic_output
from teleoperation.inputs.linker_ta import TA_NAMES
from teleoperation.inputs.linker_ta_can import LinkerTACANSource, decode_poll
from teleoperation.paths import PROJECT_ROOT
from teleoperation.retargeting.arm.linker_ta_mapping import NativeLinkerTAArmMapper
from teleoperation.robots.control_spec import load_robot_control_spec
from .lta_capture_guide import MOTIONS, SECOND_NS, SIDE_NAMES, TACaptureGuide, print_capture


ROBOTS = ('h1_2', 'gr1_t2', 'g1')
STEPS = tuple((side, motion) for motion in MOTIONS for side in TA_NAMES)
CONFIGS = PROJECT_ROOT / 'configs' / 'lta'
SCHEMA = 'linker_ta_calibration_session_v1'


def _save_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


@contextmanager
def _session_lock(folder):
    """Release the OS lock on exit or process termination, including on Windows."""
    with (folder / '.session.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError('This LTA session is already open') from error
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError('This LTA session is already open') from error
        yield


class _PollRecorder:
    """Send CAN polls to the current attempt file while the CAN worker stays open."""

    def __init__(self):
        self.lock = Lock()
        self.file = None

    def write(self, line):
        with self.lock:
            if self.file is not None:
                self.file.write(line)

    @contextmanager
    def record(self, path):
        with path.open('x', encoding='utf-8') as file:
            with self.lock:
                self.file = file
            try:
                yield
            finally:
                with self.lock:
                    self.file = None


def _sample_windows(rows, side, boundaries):
    names = TA_NAMES[side]
    windows = [[] for _ in boundaries[:-1]]
    for sequence, poll in enumerate(rows):
        if side not in poll['positions_rad']:
            continue
        frames = [(can_id, stamp, bytes.fromhex(data)) for can_id, stamp, data in poll['frames']]
        sample = decode_poll(frames, sequence).get(side)
        if sample is None or sample.fault_mask:
            continue
        for window, start, end in zip(windows, boundaries, boundaries[1:]):
            if start <= sample.host_time_ns < end:
                window.append([sample.positions_rad[name] for name in names])
                break
    return [np.asarray(window) for window in windows]


def _angle_delta(values, center):
    return (values - center + np.pi) % (2 * np.pi) - np.pi


def _rest_center(samples):
    if len(samples) < 8:
        raise ValueError('静止阶段有效样本不足。')
    center = _angle_delta(samples[0] + np.median(_angle_delta(samples, samples[0]), axis=0), 0)
    if np.max(np.quantile(np.abs(_angle_delta(samples, center)), .9, axis=0)) > math.radians(4):
        raise ValueError('静止阶段动作过大。请保持起始姿势后重录。')
    return center


def _analyse(rows, side, boundaries, used_names):
    rest, out1, back1, out2, back2, finish = _sample_windows(rows, side, boundaries)
    center = _rest_center(rest)
    if min(map(len, (out1, back1, out2, back2, finish))) < 5:
        raise ValueError('至少一个动作阶段有效样本不足。')
    # Include the start of each return window in case the movement peaks just after the cue.
    sweeps = [np.concatenate((out, back[:max(1, len(back) // 4)]))
              for out, back in ((out1, back1), (out2, back2))]
    peaks = []
    for sweep in sweeps:
        low, high = np.quantile(_angle_delta(sweep, center), [.1, .9], axis=0)
        peaks.append(np.where(np.abs(high) >= np.abs(low), high, low))
    main_axes = [int(np.argmax(np.abs(peak))) for peak in peaks]
    index = main_axes[0]
    primary = [float(peak[index]) for peak in peaks]
    if main_axes[1] != index or primary[0] * primary[1] <= 0:
        raise ValueError('两次动作的主要通道或方向不一致。')
    if min(map(abs, primary)) < math.radians(5):
        raise ValueError('动作幅度不足 5 度。请清楚地做两次相同动作。')
    for peak, movement in zip(peaks, primary):
        other = np.max(np.abs(np.delete(peak, index)))
        if abs(movement) < 1.35 * other:
            raise ValueError('多路关节同时明显变化。请尽量固定其余关节。')
    name = TA_NAMES[side][index]
    if name in used_names:
        raise ValueError(f'{name} 已用于本侧另一动作。请核对动作后重录。')
    errors = [abs(float(np.median(_angle_delta(window[:, index], center[index]))))
              for window in (back1[-max(2, len(back1)//4):], finish)]
    if max(errors) > math.radians(6):
        raise ValueError('回到起始姿势后的偏差超过 6 度。')
    return {
        'source': name, 'direction': 1 if primary[0] > 0 else -1,
        'local_zero_rad': float(center[index]),
        'excursions_deg': [math.degrees(movement) for movement in primary],
        'return_error_deg': math.degrees(max(errors)),
        'samples_per_stage': list(map(len, (rest, out1, back1, out2, back2, finish))),
    }


def _read_capture(path):
    with path.open(encoding='utf-8') as file:
        return [json.loads(line) for line in file]


def _capture_neutral(folder, recorder, source):
    number = 1
    while (folder / f'neutral-{number:03d}.jsonl').exists():
        number += 1
    name = f'neutral-{number:03d}.jsonl'
    with recorder.record(folder / name):
        wait_until = monotonic_ns() + 15 * SECOND_NS
        while True:
            start = monotonic_ns()
            samples = source.latest(start)
            if all(side in samples and not samples[side].fault_mask
                   and 0 <= start - samples[side].host_time_ns <= 100_000_000 for side in TA_NAMES):
                break
            if start >= wait_until:
                raise TimeoutError('15 秒内未收到双臂有效 CAN 数据。请检查连接。')
            sleep(.02)
        print_capture('保持双臂自然下垂 2 秒，记录所有关节的共同起始角。')
        end = start + 2 * SECOND_NS
        while monotonic_ns() < end:
            source.latest(monotonic_ns())
            sleep(.02)
    rows = _read_capture(folder / name)
    centers = {side: dict(zip(names, _rest_center(_sample_windows(rows, side, [start, end])[0]).tolist()))
               for side, names in TA_NAMES.items()}
    return {'recording': name, 'start_ns': start, 'end_ns': end, 'positions_rad': centers}


def _capture_action(folder, state, step, side, motion, recorder, source):
    attempts = state['attempts'].setdefault(step, [])
    name = f'{side}-{motion.action}-{len(attempts)+1:03d}.jsonl'
    attempt = {'recording': name, 'status': 'interrupted'}
    attempts.append(attempt)
    _save_json(folder / 'session.json', state)
    try:
        with recorder.record(folder / name):
            guide = TACaptureGuide(side, monotonic_ns(), motion.action)
            while not guide.complete:
                now = monotonic_ns()
                guide.advance(source.latest(now), now)
                if not guide.complete:
                    sleep(.02)
        boundaries = guide.stage_starts_ns + [guide.deadline_ns]
        attempt['stage_starts_ns'] = guide.stage_starts_ns
        attempt['end_ns'] = guide.deadline_ns
        used_names = {result['source'] for key, result in state['accepted'].items()
                      if key.startswith(side + '/')}
        if state['reuse_elbows']:
            used_names.add(_profile(ROBOTS[0])[side][0]['source'])
        attempt.update(_analyse(_read_capture(folder / name), side, boundaries, used_names))
    except (ValueError, TimeoutError) as error:
        attempt.update(status='retry', reason=str(error))
        print_capture(f'{error} 已保留 {name}。请按 q 重录当前动作。')
    else:
        attempt['status'] = 'accepted'
        state['accepted'][step] = attempt
        moves = '、'.join(f'{value:+.1f}°' for value in attempt['excursions_deg'])
        print_capture(f"已保存 {name}。{attempt['source']} 两次位移 {moves}，回位偏差 {attempt['return_error_deg']:.1f}°。")
    _save_json(folder / 'session.json', state)


def _binding(profile, model, state, side, action, gain):
    if action == 'elbow' and state['reuse_elbows']:
        row = profile[side][0]
        name = row['source']
        return dict(row, source_zero_rad=state['neutral']['positions_rad'][side][name], gain=gain)
    index = next(i for i, motion in enumerate(MOTIONS) if motion.action == action)
    # Examples are ordered by the device's physical channels, with elbow fourth.
    target_index = (3, 0, 1, 2, 4, 5, 6)[index]
    template = json.loads((CONFIGS / f'{model}.example.json').read_text(encoding='utf-8'))
    name = state['accepted'][f'{side}/{action}']['source']
    return {
        'source': name, 'target': template[side][target_index]['target'],
        'source_zero_rad': state['neutral']['positions_rad'][side][name], 'gain': gain,
    }


def _profile(model):
    return json.loads((CONFIGS / f'{model}-dual-elbow-hanging.json').read_text(encoding='utf-8'))


def _write_profile(path, model, profile):
    spec = load_robot_control_spec(model, resource_overrides={'parts': 'arms'})
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(profile, indent=2) + '\n', encoding='utf-8')
        NativeLinkerTAArmMapper(spec, temporary)


def _export(folder, state):
    for model in ROBOTS:
        base = _profile(model)
        profile = dict(base, left=[], right=[])
        for side, motion in STEPS:
            key = f'{side}/{motion.action}'
            gain = state['confirmed'].get(model, {}).get(key)
            if gain is None and motion.action == 'elbow' and state['reuse_elbows']:
                gain = base[side][0]['gain']
            if gain is not None:
                profile[side].append(_binding(base, model, state, side, motion.action, gain))
        if any(profile[side] for side in TA_NAMES):
            _write_profile(folder / f'{model}-calibrated.json', model, profile)


def _review(folder, state, request, *, confirm):
    model, side, action, raw_gain = request
    step = f'{side}/{action}'
    if model not in ROBOTS or step not in state['accepted']:
        raise ValueError('Choose a supported robot and a successfully recorded side/action')
    gain = float(raw_gain)
    if not math.isfinite(gain) or gain == 0:
        raise ValueError('GAIN must be finite and nonzero')
    base = _profile(model)
    row = _binding(base, model, state, side, action, gain)
    profile = dict(base, left=[], right=[])
    preview_row = dict(row)
    if action in ('shoulder-yaw', 'forearm-twist', 'wrist-pitch', 'wrist-deviation'):
        # Review the direction from the pose used during that movement.
        preview_row['source_zero_rad'] = state['accepted'][step]['local_zero_rad']
        elbow = base[side][0]['target']
        profile['rest_pose_rad'][side][elbow] -= math.radians(45)
    profile[side] = [preview_row]
    preview = folder / f'{model}-{side}-{action}-review.json'
    if confirm:
        reviewed = json.loads(preview.read_text(encoding='utf-8')) if preview.is_file() else None
        if reviewed != profile:
            raise ValueError('Generate a matching --review profile and check the replay before --confirm')
        state['confirmed'].setdefault(model, {})[step] = gain
        _save_json(folder / 'session.json', state)
        _export(folder, state)
        print_capture(f"已更新 {folder / (model + '-calibrated.json')}")
        return
    _write_profile(preview, model, profile)
    capture = folder / state['accepted'][step]['recording']
    quoted_paths = ["'" + str(path).replace("'", "''") + "'" for path in (capture, preview)]
    print_capture('在 PowerShell 回放，确认该关节的方向和幅度后再运行 --confirm。')
    print(f'& $python -m teleoperation robot control --source ffg --robot {model} --parts arms '
          f'--side {side} --ta-replay {quoted_paths[0]} --ta-map {model} {quoted_paths[1]}', flush=True)


def run(args):
    review = args.review or args.confirm
    if review and (not args.resume or args.ta_can):
        args._parser.error('--review and --confirm require --resume')
    if not review and not args.ta_can:
        args._parser.error('Recording requires --ta-can INTERFACE CHANNEL')
    if args.remaining and not args.output_dir:
        args._parser.error('--remaining applies when starting a new session')
    folder = (args.output_dir or args.resume).resolve()
    if args.output_dir:
        folder.mkdir(parents=True, exist_ok=True)
    try:
        with _session_lock(folder):
            _run_session(args, folder, review)
    except (KeyboardInterrupt, EOFError):
        print_capture(f'录制已停止。使用 --resume {folder} 继续。')
        return 130
    return 0


def _run_session(args, folder, review):
    manifest = folder / 'session.json'
    if args.resume:
        state = json.loads(manifest.read_text(encoding='utf-8'))
        if state.get('schema') != SCHEMA:
            raise ValueError('Unsupported Linker TA calibration session')
    else:
        if manifest.exists():
            raise FileExistsError(f'{manifest} already exists. Use --resume.')
        state = {'schema': SCHEMA, 'reuse_elbows': args.remaining, 'neutral': None,
                 'attempts': {}, 'accepted': {}, 'confirmed': {}}
        _save_json(manifest, state)
    if review:
        _review(folder, state, review, confirm=bool(args.confirm))
        return
    pending = [(i, side, motion) for i, (side, motion) in enumerate(STEPS, 1)
               if f'{side}/{motion.action}' not in state['accepted']
               and not (state['reuse_elbows'] and motion.action == 'elbow')]
    if state['neutral'] is not None:
        _export(folder, state)
    if pending:
        recorder = _PollRecorder()
        source = LinkerTACANSource.from_adapter(*args.ta_can, rate_hz=60, timeout_ms=15, recording=recorder)
        source.start()
        try:
            for i, side, motion in pending:
                step = f'{side}/{motion.action}'
                while step not in state['accepted']:
                    preparation = motion.prepare if state['neutral'] else '双臂先自然下垂。'
                    command = input(f'[{i}/{len(STEPS)}] {SIDE_NAMES[side]}侧{motion.label}。'
                                    f'{preparation} 准备后输入 q 并回车。\n> ')
                    if command.strip().lower() != 'q':
                        continue
                    if state['neutral'] is None:
                        try:
                            state['neutral'] = _capture_neutral(folder, recorder, source)
                        except (ValueError, TimeoutError) as error:
                            print_capture(f'{error} 请按 q 重试。')
                            continue
                        _save_json(manifest, state)
                        _export(folder, state)
                    _capture_action(folder, state, step, side, motion, recorder, source)
        finally:
            source.close()
    print_capture(f'录制流程已完成。用 --resume 和 --review 检查各台机器人的关节映射。会话保存在 {manifest}')
