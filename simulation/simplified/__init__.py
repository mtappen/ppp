"""Tier A: Floating Differential-Wrist Scooping Sandbox.

Decouples minimal-force food scooping and 2-DOF bevel differential wrist physics
from 6-DOF arm IK and gripper-slip complexity.
"""

from simplified.scene import (
    BOWL_CENTER_XY,
    BOWL_HEIGHT_M,
    BOWL_RADIUS_OUT_M,
    PAN_CENTER_XY,
    PAN_FLOOR_Z_M,
    PAN_HEIGHT_M,
    PAN_INNER_BOUNDS_XY,
    TierAConfig,
    TierAEnv,
    build_tier_a_xml,
)

__all__ = [
    "BOWL_CENTER_XY",
    "BOWL_HEIGHT_M",
    "BOWL_RADIUS_OUT_M",
    "PAN_CENTER_XY",
    "PAN_FLOOR_Z_M",
    "PAN_HEIGHT_M",
    "PAN_INNER_BOUNDS_XY",
    "TierAConfig",
    "TierAEnv",
    "build_tier_a_xml",
]
