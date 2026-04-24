"""Tool schemas exposed to future LLM function-calling adapters."""

from __future__ import annotations

from src.llm.contracts import ToolSchema


def query_tool_schemas(include_dense_wm: bool = True) -> list[ToolSchema]:
    tools = [
        ToolSchema(
            name="QueryPose",
            description="Return object centroid and axis-aligned bounding box in world frame.",
            parameters={
                "type": "object",
                "required": ["object_id"],
                "properties": {"object_id": {"type": "string"}},
            },
        ),
        ToolSchema(
            name="QueryDistance",
            description="Return centroid and surface distance between two objects.",
            parameters={
                "type": "object",
                "required": ["a", "b"],
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            },
        ),
        ToolSchema(
            name="QueryRelation",
            description="Return symbolic spatial relations between two objects.",
            parameters={
                "type": "object",
                "required": ["a", "b"],
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            },
        ),
        ToolSchema(
            name="QueryObjectsInRegion",
            description="Return objects whose geometry overlaps a named region.",
            parameters={
                "type": "object",
                "required": ["region"],
                "properties": {"region": {"type": "string"}},
            },
        ),
        ToolSchema(
            name="QuerySupport",
            description="Return the object or surface supporting a given object.",
            parameters={
                "type": "object",
                "required": ["object_id"],
                "properties": {"object_id": {"type": "string"}},
            },
        ),
    ]
    if include_dense_wm:
        tools.append(
            ToolSchema(
                name="QueryRegionOccupancy",
                description="Return occupancy status and ratio for a named 3D region.",
                parameters={
                    "type": "object",
                    "required": ["region"],
                    "properties": {"region": {"type": "string"}},
                },
            )
        )
    return tools
