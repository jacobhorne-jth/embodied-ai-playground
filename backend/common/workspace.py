"""Table geometry and the direction convention.

Robot frame: base at the origin, +x away from the robot, z up. The camera sits in
front of the robot looking back at it, so from the *viewer's* side:

    front (towards the camera) = +x      back  = -x
    right                      = +y      left  = -y
"""
CUBE = 0.045                      # cube edge length (m)
HALF = CUBE / 2
X_RANGE = (0.33, 0.66)            # reachable, visible placing area
Y_RANGE = (-0.29, 0.29)
Z_RANGE = (0.03, 0.45)
CENTER = (0.49, 0.0)
SPACING = 0.085                   # centre distance for "next to"
MIN_SEPARATION = 0.075            # below this the fingers may hit a neighbour

HOMES: dict[str, tuple[float, float]] = {
    "red_cube": (0.44, -0.13),
    "blue_cube": (0.43, 0.08),
    "green_cube": (0.56, -0.03),
    "yellow_cube": (0.51, 0.19),
}

DIRECTIONS = {"left": (0, -1), "right": (0, 1), "front": (1, 0), "back": (-1, 0)}


def in_bounds(x: float, y: float) -> bool:
    return X_RANGE[0] <= x <= X_RANGE[1] and Y_RANGE[0] <= y <= Y_RANGE[1]


def in_region(x: float, y: float, region: str) -> bool:
    return {
        "left": y <= -0.17, "right": y >= 0.17,
        "front": x >= 0.58, "back": x <= 0.39,
        "center": abs(x - CENTER[0]) <= 0.08 and abs(y - CENTER[1]) <= 0.08,
    }[region]
