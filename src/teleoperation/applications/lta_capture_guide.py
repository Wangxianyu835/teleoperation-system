"""Timed prompts shared by single-motion and full Linker TA recordings."""

from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class Motion:
    action: str
    label: str
    prepare: str
    move: str
    return_to_start: str


NATURAL_REST = '双臂自然下垂，手腕放松。'
BENT_ELBOW = '上臂垂在身侧，把要录制的一侧肘弯到约 90 度。'
MOTIONS = (
    Motion('elbow', '肘屈伸', NATURAL_REST,
           '慢慢弯曲{elbow}，肩膀和手腕尽量保持不动。',
           '慢慢伸回{elbow}，回到开始时的姿势。'),
    Motion('shoulder-pitch', '肩前抬', NATURAL_REST,
           '从肩膀慢慢向前抬起{arm}，约 20–30 度，保持肘弯曲程度和手腕姿势。',
           '慢慢放下{arm}，回到开始时的自然下垂姿势。'),
    Motion('shoulder-roll', '肩侧抬', NATURAL_REST,
           '从肩膀向身体外侧抬起{arm}约 20–30 度，保持肘和腕的角度。',
           '慢慢放下{arm}，回到开始时的自然下垂姿势。'),
    Motion('shoulder-yaw', '上臂旋转', BENT_ELBOW,
           '从肩部转动{arm}的上臂，让前臂朝身体外侧摆。保持肘的位置、弯曲程度和手腕角度。',
           '把上臂向内转回，回到开始时前臂朝正前方的姿势。'),
    Motion('forearm-twist', '前臂翻掌', BENT_ELBOW + ' 掌心先朝内。',
           '慢慢转动{arm}的前臂，让掌心朝上。保持肩、肘和手腕姿势。',
           '把掌心慢慢转回朝内。'),
    Motion('wrist-pitch', '腕屈伸', BENT_ELBOW + ' 保持腕部平直。',
           '保持前臂不动，只把{arm}的手掌向手背方向折。',
           '慢慢把手腕伸直。'),
    Motion('wrist-deviation', '腕侧偏', BENT_ELBOW + ' 保持腕部平直。',
           '保持前臂不动，只把{arm}的手掌朝拇指侧摆。',
           '慢慢将手腕摆回居中。'),
)
MOTION_BY_ACTION = {motion.action: motion for motion in MOTIONS}
SIDE_NAMES = {'left': '左', 'right': '右', 'both': '双'}
SECOND_NS = 1_000_000_000


def print_capture(message):
    print(f'[LTA] {message}', file=sys.stderr, flush=True)


class TACaptureGuide:
    def __init__(self, side, waiting_since_ns, action, *, max_age_ms=100):
        self.sides = ('left', 'right') if side == 'both' else (side,)
        self.action = action
        self.side = side
        name = SIDE_NAMES[side]
        motion = MOTION_BY_ACTION[action]
        instructions = {'arm': name + '臂', 'elbow': name + '肘'}
        move_out = motion.move.format(**instructions)
        move_back = motion.return_to_start.format(**instructions)
        self.stages = (
            (2, '保持起始姿势，肩、肘、腕都先别动。'),
            (2, move_out),
            (2, move_back),
            (2, move_out),
            (2, move_back),
            (1, '保持起始姿势，直到终端提示录制完成。'),
        )
        self.waiting_since_ns = waiting_since_ns
        self.max_age_ns = round(max_age_ms * 1e6)
        self.stage_starts_ns = []
        self.deadline_ns = waiting_since_ns
        self.complete = False
        title = name + ('肘' if action == 'elbow' else '臂' + motion.label)
        print_capture(f'准备录制{title}。请摆好起始姿势，等待 CAN 数据和动作提示。')

    def advance(self, samples, now_ns):
        if not self.stage_starts_ns and not all(
                side in samples and not samples[side].fault_mask
                and 0 <= now_ns - samples[side].host_time_ns <= self.max_age_ns for side in self.sides):
            if now_ns - self.waiting_since_ns >= 15 * SECOND_NS:
                raise TimeoutError('15 秒内未收到所选侧的有效 LTA CAN 数据。请检查供电和 CAN 连接。')
            return
        if now_ns < self.deadline_ns:
            return
        index = len(self.stage_starts_ns)
        if index == len(self.stages):
            self.complete = True
            return
        duration, instruction = self.stages[index]
        self.stage_starts_ns.append(now_ns)
        self.deadline_ns = now_ns + duration * SECOND_NS
        print_capture(f'[{index + 1}/{len(self.stages)}] {instruction}（{duration} 秒）')
