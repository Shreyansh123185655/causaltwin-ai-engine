# CausalTwin Architecture

## Overview

CausalTwin separates **observational correlation** from **intervention-based causality (`do(X = x)`)** in dynamic industrial systems.

```text
+-------------------+     +-----------------------+     +------------------------+
|  CausalPlantSim   | --> | DynamicCausalEngine   | --> |  StructuralCausalTwin  |
|  (8 Vars + Faults |     | (Lagged Sparse SCM +  |     |  (Graph-Masked Neural  |
|   + Event Stream) |     |  Bootstrap + Do-Audit)|     |   Equations + MC Drop) |
+-------------------+     +-----------------------+     +------------------------+
                                                                   |
                                                                   v
+-------------------+     +-----------------------+     +------------------------+
|  Dark-Theme UI    | <-- | MinimalIntervention   | <-- |  Counterfactual        |
|  (Causal Graph +  |     |  Optimizer            |     |  `do(X=x)` Simulator   |
|   What-If + Judge)|     | (Min-Cost Prevention) |     |  (15-Step + 95% CI)    |
+-------------------+     +-----------------------+     +------------------------+
```

## Why Graph Masking Matters Under `do(X)`

A standard correlational model (e.g., Random Forest or dense MLP) sees that `cabinet_fan_rpm` correlates strongly with `failure_risk` because rising `core_temp` drives the exhaust fan faster. If an operator intervenes on `cabinet_fan_rpm`, a correlational model falsely predicts a change in failure risk.

CausalTwin masks every node's structural equation strictly by its discovered causal parents (`Pa(X_i)`), ensuring that `do(X_k = x)` **mutilates incoming edges into `X_k`** and propagates **only along directed causal paths** (`coolant_flow → core_temp → failure_risk`, `lubrication_rate → bearing_vibration → core_temp → failure_risk`).
