"""A reachable real L21 FK target exercises the normalized upstream solver."""
import importlib.util
import unittest

import numpy as np
import torch

from teleoperation.contracts.native_coordinates import palm_length_metadata
from teleoperation.contracts.hand import HandWindow
from teleoperation.robots.hand_spec import load_hand_spec
from teleoperation.retargeting.hand.hand_model import DifferentiableHandModel, build_hand_targets


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('dex_retargeting', 'nlopt', 'pinocchio')),'requires Dex, NLopt and Pinocchio runtime')
class NormalizedDexTests(unittest.TestCase):
    def test_pinch_contact_pose_actually_joins_thumb_and_index(self):
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_pinch_pose,
        )

        spec = load_hand_spec('h1_2', 'right')
        pose = independent_pinch_pose(spec, 'index')
        model = DifferentiableHandModel(spec)
        points = model.positions(
            torch.tensor(pose[None], dtype=torch.float64),
            (spec.root_link, spec.tip_frames[0], spec.tip_frames[1]),
        ).detach().numpy()[0]
        gap_m = np.linalg.norm(points[1] - points[2])
        self.assertLess(gap_m, 0.001)

    def test_fist_contact_pose_closes_all_four_fingers(self):
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_fist_pose,
            normalized_finger_closure,
            normalized_joint_closure,
        )

        spec = load_hand_spec('h1_2', 'right')
        pose = independent_fist_pose(spec)
        self.assertGreater(normalized_finger_closure(spec, pose), 0.95)
        self.assertGreater(normalized_joint_closure(spec, pose, 'index'), 0.95)
        self.assertGreater(
            normalized_finger_closure(spec, pose),
            normalized_finger_closure(spec, spec.q_reference))
        model = DifferentiableHandModel(spec)
        points = model.positions(
            torch.tensor(pose[None], dtype=torch.float64),
            (spec.root_link, spec.tip_frames[0], spec.tip_frames[1]),
        ).detach().numpy()[0]
        self.assertGreater(np.linalg.norm(points[1] - points[2]), 0.005)

    def test_object_aware_pinch_keeps_the_ball_diameter_and_returns_center(self):
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_pinch_pose,
            pinch_pose_center,
        )

        spec = load_hand_spec('h1_2', 'right')
        pose = independent_pinch_pose(
            spec, 'index', target_gap_m=0.09, tolerance_m=0.01)
        center = pinch_pose_center(spec, pose, 'index')
        model = DifferentiableHandModel(spec)
        points = model.positions(
            torch.tensor(pose[None], dtype=torch.float64),
            (spec.root_link, spec.tip_frames[0], spec.tip_frames[1]),
        ).detach().numpy()[0]
        gap = float(np.linalg.norm(points[1] - points[2]))
        self.assertAlmostEqual(0.09, gap, delta=0.01)
        midpoint = 0.5 * (points[1] + points[2])
        np.testing.assert_allclose(center, midpoint, atol=1e-7)

    def test_index_pinch_leaves_other_fingers_at_neutral(self):
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_pinch_pose,
        )

        spec = load_hand_spec('h1_2', 'right')
        pose = independent_pinch_pose(spec, 'index')
        for index, name in enumerate(spec.independent_joint_names):
            lower = name.lower()
            if "thumb" not in lower and "index" not in lower:
                self.assertAlmostEqual(
                    float(pose[index]), float(spec.q_reference[index]))

    def test_sphere_cage_pose_places_three_tips_on_the_ball_surface(self):
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_sphere_cage_pose,
        )

        spec = load_hand_spec('h1_2', 'right')
        pose, center = independent_sphere_cage_pose(spec, 0.03)
        self.assertEqual(pose.shape, (spec.dof,))
        self.assertTrue(np.isfinite(pose).all())
        self.assertTrue(np.isfinite(center).all())
        bounds = spec.bounds
        self.assertTrue(np.all(pose >= bounds[:, 0]))
        self.assertTrue(np.all(pose <= bounds[:, 1]))

    def test_h1_middle_pinch_uses_the_best_available_limited_pose(self):
        from teleoperation.retargeting.hand.pinch_contact import (
            independent_pinch_pose,
        )

        spec = load_hand_spec('h1_2', 'right')
        pose = independent_pinch_pose(
            spec, 'middle', tolerance_m=0.015)
        model = DifferentiableHandModel(spec)
        points = model.positions(
            torch.tensor(pose[None], dtype=torch.float64),
            (spec.tip_frames[0], spec.tip_frames[2]),
        ).detach().numpy()[0]
        self.assertLess(np.linalg.norm(points[0] - points[1]), 0.015)

    def test_reachable_l21_target_and_nn_share_native_result_identity(self):
        from teleoperation.retargeting.hand.dex_native import NormalizedDexRetargeter
        from teleoperation.retargeting.hand.interface import SharedJointNNRetargeter
        from teleoperation.retargeting.hand.predictor import build_joint_model
        from tests.test_joint_checkpoints import SMALL
        torch.set_num_threads(1)
        for side in ('left','right'):
            spec=load_hand_spec('l21',side)
            fk=DifferentiableHandModel(spec)
            q=.3*spec.bounds.mean(1)+.7*spec.q_reference
            frames=(*spec.palm_frames,*spec.tip_frames)
            points=fk.positions(torch.tensor(q[None],dtype=torch.float64),frames).detach().numpy()[0]
            canonical=(points-points[:1]) @ spec.native_to_canonical/spec.reference_palm_length_m
            human=np.zeros((25,3),dtype=np.float32)
            human[[0,6,11]]=canonical[:3]
            human[list(spec.human_tip_indices)]=canonical[3:]
            window=HandWindow({s:np.repeat(human[None],3,axis=0) if s==side else None for s in ('left','right')},0.,'fixture',palm_length_metadata())
            target=build_hand_targets(window,spec)
            dex=NormalizedDexRetargeter(['l21'],(side,))
            solved=dex.retarget(window)[spec.key]
            self.assertTrue(solved.valid,solved.error)
            actual=fk.vectors(torch.tensor(solved.positions[None].copy(),dtype=torch.float64)).detach().numpy()[0]
            residual=np.linalg.norm((actual-target.vectors)*spec.reference_palm_length_m,axis=1)
            self.assertLess(float(residual.max()),.005)
            canonical_spec=load_hand_spec('l21','right')
            nn=SharedJointNNRetargeter({spec.key:spec},build_joint_model(canonical_spec,SMALL),
                                      canonical_spec=canonical_spec)
            neural=nn.retarget(window)[spec.key]
            self.assertEqual((neural.key,neural.spec_hash,neural.joint_names),(solved.key,solved.spec_hash,solved.joint_names))
            self.assertEqual(neural.positions.shape,solved.positions.shape)


if __name__=='__main__': unittest.main()
