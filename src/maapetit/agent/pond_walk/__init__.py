"""Pond walk calibration, grid position estimate and continuous error learning (issue #768, experimental).

Public entry points for other pond patrol features: `PondWalkTracker` (attached to the white-line patrol as
`_ContinuousLinePatrol.walk_tracker` when the option is on, `None` otherwise), and the `Gait` / `MotionState`
literals its queries use.
"""
from maapetit.agent.pond_walk.model import Gait, MotionState
from maapetit.agent.pond_walk.tracker import PondWalkTracker

__all__ = ["Gait", "MotionState", "PondWalkTracker"]
