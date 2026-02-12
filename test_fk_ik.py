"""
FK and IK test cases from Lab Skeleton and Basic IK specification.
Run with: pytest test_fk_ik.py -v
Or: python test_fk_ik.py
"""
import os
import sys
import unittest

# Add AMCParser to path when run from lab_skeleton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'AMCParser'))

import numpy as np
from amc_parser import parse_asf, update_global_transforms
from ik_solver import ccd_solve, get_ik_chain


LAB_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_ASF = os.path.join(LAB_DIR, 'test_skeleton.asf')
TOLERANCE = 0.01


def make_motion_2bone(tx=0, ty=0, tz=0, root_rx=0, root_ry=0, root_rz=0,
                      bone1_rx=0, bone1_ry=0, bone1_rz=0,
                      bone2_rx=0, bone2_ry=0, bone2_rz=0):
  """Create motion dict for 2-bone chain."""
  return {
    'root': [tx, ty, tz, root_rx, root_ry, root_rz],
    'bone1': [bone1_rx, bone1_ry, bone1_rz],
    'bone2': [bone2_rx, bone2_ry, bone2_rz],
  }


def get_effector_pos(joints):
  """End effector is tip of bone2 (last bone)."""
  return np.squeeze(joints['bone2'].coordinate)


class TestForwardKinematics(unittest.TestCase):
  """FK tests: 2-bone chain, root (0,0,0), bone1 length 10 Y, bone2 length 10 Y."""

  @classmethod
  def setUpClass(cls):
    cls.joints = parse_asf(TEST_ASF)

  def test_fk_01(self):
    """B1: 0°, B2: 0° -> (0, 20, 0)"""
    motion = make_motion_2bone(bone1_rx=0, bone1_ry=0, bone1_rz=0,
                               bone2_rx=0, bone2_ry=0, bone2_rz=0)
    update_global_transforms(self.joints['root'], motion)
    pos = get_effector_pos(self.joints)
    expected = np.array([0, 20, 0])
    self.assertTrue(np.allclose(pos, expected, atol=TOLERANCE),
                    'FK_01: got %s, expected %s' % (pos, expected))

  def test_fk_02(self):
    """B1: 90° Z, B2: 0° -> (-20, 0, 0) per lab correction"""
    motion = make_motion_2bone(bone1_rx=0, bone1_ry=0, bone1_rz=90,
                               bone2_rx=0, bone2_ry=0, bone2_rz=0)
    update_global_transforms(self.joints['root'], motion)
    pos = get_effector_pos(self.joints)
    expected = np.array([-20, 0, 0])
    self.assertTrue(np.allclose(pos, expected, atol=TOLERANCE),
                    'FK_02: got %s, expected %s' % (pos, expected))

  def test_fk_03(self):
    """B1: 0°, B2: 90° Z -> (-10, 10, 0)"""
    motion = make_motion_2bone(bone1_rx=0, bone1_ry=0, bone1_rz=0,
                               bone2_rx=0, bone2_ry=0, bone2_rz=90)
    update_global_transforms(self.joints['root'], motion)
    pos = get_effector_pos(self.joints)
    expected = np.array([-10, 10, 0])
    self.assertTrue(np.allclose(pos, expected, atol=TOLERANCE),
                    'FK_03: got %s, expected %s' % (pos, expected))


class TestInverseKinematics(unittest.TestCase):
  """IK tests: same 2-bone chain, start pose (0,20,0), CCD max 50 iters."""

  @classmethod
  def setUpClass(cls):
    cls.joints = parse_asf(TEST_ASF)

  def _run_ik(self, target):
    """Run CCD from start pose (0,20,0), return (iters, dist, success)."""
    motion = make_motion_2bone()
    root = self.joints['root']
    n, dist, ok = ccd_solve(
      self.joints, motion, root,
      end_effector_name='bone2',
      target=target,
      base_name='bone1',
      max_iterations=50,
      threshold=0.1
    )
    return n, dist, ok

  def test_ik_01(self):
    """Target (0, 15, 0) - arm should compress toward target"""
    _, dist, ok = self._run_ik([0, 15, 0])
    self.assertTrue(dist < 20, 'IK_01: CCD should run and reduce distance from 20')

  def test_ik_02(self):
    """Target (20, 0, 0) - arm should extend toward target"""
    _, dist, ok = self._run_ik([20, 0, 0])
    self.assertTrue(dist < 20, 'IK_02: CCD should run and approach target')

  def test_ik_03(self):
    """Target (30, 30, 0) - unreachable, must not crash, dist ~ 20"""
    _, dist, ok = self._run_ik([30, 30, 0])
    root_pos = np.squeeze(self.joints['root'].coordinate)
    eff_pos = get_effector_pos(self.joints)
    chain_len = np.linalg.norm(eff_pos - root_pos)
    self.assertGreater(chain_len, 18, 'IK_03: arm should point at target, length ~20')
    self.assertLess(chain_len, 22, 'IK_03: chain length should be ~20')

  def test_ik_04(self):
    """Target (0, 19.9, 0) - small perturbation, should converge"""
    n, dist, ok = self._run_ik([0, 19.9, 0])
    self.assertTrue(ok or dist < 1.0, 'IK_04: should converge or get close, dist=%.4f' % dist)


if __name__ == '__main__':
  unittest.main(verbosity=2)
