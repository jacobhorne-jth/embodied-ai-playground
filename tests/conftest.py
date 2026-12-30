import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.common import workspace as ws  # noqa: E402
from backend.common.schemas import Scene, SceneObject  # noqa: E402


def make_scene(**positions) -> Scene:
    """Scene with cubes at home unless overridden, e.g. red=(0.4, 0.1)."""
    objects = []
    for oid, home in ws.HOMES.items():
        color = oid.split("_")[0]
        x, y = positions.get(color, home)
        objects.append(SceneObject(id=oid, color=color, position=(x, y, ws.HALF), home=home))
    return Scene(objects=objects)


@pytest.fixture
def scene() -> Scene:
    return make_scene()
