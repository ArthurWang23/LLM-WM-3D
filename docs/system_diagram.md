# System Diagram

```mermaid
flowchart LR
    A["Public 3D scene or controllable renderer"] --> B["Multi-view RGB-D + camera poses"]
    B --> C["Explicit 3D World Model<br/>occupancy / voxel / TSDF"]
    C --> D["Object Table"]
    C --> E["Dense 3D Queries"]
    D --> F["Relation Table / Scene Graph"]
    F --> G["Structured Query API"]
    E --> G
    G --> H["LLM Orchestrator"]
    H --> I["3D Reasoning Answers"]
    H --> J["Symbolic Skill Plan"]
    J --> K["Plan Checker"]

    C -. optional .-> L["One-step Post-state Predictor"]
    L -. optional .-> H
```

## Interface Layer

Required query functions:

- QueryPose(obj)
- QueryDistance(a, b)
- QueryRelation(a, b)
- QueryRegionOccupancy(region)
- QueryObjectsInRegion(region)
- QuerySupport(obj)

Optional prediction function:

- PredictPostState(skill, args)

## Baseline Comparison

```mermaid
flowchart TB
    T["Shared task set and metrics"] --> A["Baseline A<br/>image-only LLM/LMM"]
    T --> B["Baseline B<br/>serialized graph/JSON"]
    T --> C["Baseline C<br/>graph-only query"]
    T --> D["Ours<br/>explicit 3D WM + structured query"]

    A --> R["Common result tables"]
    B --> R
    C --> R
    D --> R
```
