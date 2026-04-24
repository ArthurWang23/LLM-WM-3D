# Problem Statement

## Research Question

Can an explicit 3D World Model act as an external 3D substrate for an LLM and
significantly improve 3D spatial reasoning and grounded high-level task
orchestration?

## Hypothesis

An LLM that can query an explicit 3D world model should make fewer spatial
reasoning errors than an LLM that only sees images or serialized scene
descriptions. The gain should be strongest when camera viewpoints are uncommon,
partial, or misleading.

## System Pipeline

```text
multi-view RGB-D or controllable rendering
-> explicit 3D world model
-> object and relation abstraction
-> structured query and optional predict interface
-> LLM high-level orchestration
-> evaluated symbolic answers or plans
```

## Current Paper Boundary

The current paper focuses on static explicit 3D world-model construction,
object/relation abstraction, structured query access, and offline evaluation.

It does not claim to solve real robot execution, low-level control, learned
skill policies, tactile reasoning, deformable-object dynamics, or large-scale
world-model training.

## Main Claims

1. Explicit 3D WM improves spatial reasoning over image-only inputs, especially
   under uncommon viewpoints.
2. Structured query access is more stable and token-efficient than serialized
   graph/JSON prompting.
3. Optional one-step post-state prediction can improve multi-step high-level
   orchestration when its effects are reliable.

## Evaluation Blocks

Block A: 3D spatial reasoning.

- Relative direction.
- Front/back and left/right.
- Occlusion or visibility relation.
- Distance comparison.
- Region occupancy and availability.

Block B: grounded high-level orchestration.

- Input: scene, language task, and fixed skill library.
- Output: symbolic skill sequence.
- Evaluation: correctness, grounding, validity, tokens, and query count.

Block C: optional post-state prediction.

- Input: current world state and symbolic skill.
- Output: predicted symbolic postconditions.
- Evaluation: postcondition accuracy and orchestration improvement.

## Minimal Success Criterion

The minimal successful system should run a small offline fixture end to end:

1. Load a scene or rendered fixture.
2. Build or load a static explicit world model.
3. Produce object and relation tables.
4. Answer structured spatial queries.
5. Evaluate at least one baseline and the proposed method on shared tasks.
