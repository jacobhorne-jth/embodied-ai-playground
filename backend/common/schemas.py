"""Wire format shared by the robot controller and the inference service.

The LLM may only choose from the tools below. Each one is a *skill*: it says what
should happen ("put red left of blue"), never how. Coordinates, inverse kinematics
and gripper timing belong to the controller.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

Relation = Literal["left", "right", "front", "back", "next_to", "on_top"]
Region = Literal["left", "right", "front", "back", "center"]


class _Action(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Pick(_Action):
    tool: Literal["pick"]
    object_id: str


class Place(_Action):
    """Place the held object at an explicit table position (metres, robot frame)."""
    tool: Literal["place"]
    object_id: str
    x: float
    y: float


class PlaceRegion(_Action):
    tool: Literal["place_region"]
    object_id: str
    region: Region


class PlaceRelative(_Action):
    tool: Literal["place_relative"]
    object_id: str
    reference_id: str
    relation: Relation


class Swap(_Action):
    tool: Literal["swap"]
    object_id: str
    other_id: str


class ArrangeRow(_Action):
    tool: Literal["arrange_row"]
    object_ids: list[str] = Field(min_length=2)  # left to right


class ReturnHome(_Action):
    tool: Literal["return_home"]
    object_ids: list[str] = Field(min_length=1)


class MoveTo(_Action):
    """Move the empty or loaded gripper to a point above the table."""
    tool: Literal["move_to"]
    x: float
    y: float
    z: float


class ResetEnvironment(_Action):
    tool: Literal["reset_environment"]


Action = Annotated[
    Union[Pick, Place, PlaceRegion, PlaceRelative, Swap, ArrangeRow, ReturnHome,
          MoveTo, ResetEnvironment],
    Field(discriminator="tool"),
]


class Plan(BaseModel):
    goal: str
    actions: list[Action] = Field(min_length=1, max_length=16)


class SceneObject(BaseModel):
    id: str
    color: str
    position: tuple[float, float, float]
    home: tuple[float, float]
    on_top_of: Optional[str] = None


class Scene(BaseModel):
    """Scene state. Positions are simulator ground truth, not computer vision."""
    objects: list[SceneObject]
    held: Optional[str] = None
    source: Literal["simulator_ground_truth"] = "simulator_ground_truth"

    def get(self, object_id: str) -> Optional[SceneObject]:
        return next((o for o in self.objects if o.id == object_id), None)

    @property
    def ids(self) -> list[str]:
        return [o.id for o in self.objects]


class PlanRequest(BaseModel):
    request_id: str
    command: str = Field(min_length=1, max_length=500)
    scene: Scene
    planner: Literal["auto", "fallback"] = "auto"
    # Set when replanning: what went wrong while executing the previous plan.
    feedback: Optional[str] = None


class PlanMetrics(BaseModel):
    """Measured values only. None means "not measured for this request"."""
    model_inference_ms: Optional[float] = None
    service_total_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None


class PlanResponse(BaseModel):
    request_id: str
    status: Literal["ok", "infeasible"]
    plan: Optional[Plan] = None
    message: str = ""
    # Who wrote this plan. A cached plan keeps its original author.
    planner: Literal["llm", "fallback"]
    cache: Literal["hit", "miss", "stale", "bypass"]
    model: Optional[str] = None
    fallback_reason: Optional[str] = None
    metrics: PlanMetrics = PlanMetrics()


class CacheStats(BaseModel):
    hits: int = 0
    misses: int = 0
    stale: int = 0
    size: int = 0


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    provider: str
    model: Optional[str]
    llm_ready: bool
    detail: str
    cache: CacheStats
