"""Remote centre of motion (RCM): the pen axis always passes through the hole centre c.

Planned, not implemented yet (waiting for the RCM paper). Idea:

    q   board point (x, y) of the pen tip, in the base frame
    u = (q - c) / |q - c|            pen direction, from c towards the tip
    p = q - lift * u                 tip; lift = 0: pen down, lift > 0: pen pulled back through the hole
    R = Rot_min(z_ref -> u) @ R_ref  smallest rotation from the vertical reference: the roll about the pen axis
                                     stays continuous
    O_T_EE = [R | p]                 EE = pen tip (set_EE)

Motion plans stay in board coordinates (x, y, lift); the pose is computed only at the end, so every planned pose
passes through c by construction.
"""
from __future__ import annotations
