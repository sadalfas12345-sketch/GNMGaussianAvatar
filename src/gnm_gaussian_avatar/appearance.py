"""Expression-conditioned appearance delta application for attached splats."""
from __future__ import annotations

from typing import Any, Mapping


def expression_branch_weight(values: Mapping[str, float], branch: Mapping[str, Any]) -> float:
    """Return a smooth [0, 1] activation from channels named by a branch."""
    fitted = branch.get("channels", {})
    activation_channels = branch.get("activation_channels") or list(fitted)
    ratios = []
    for name in activation_channels:
        target = float(fitted.get(name, 0.0))
        if target < 0.05:
            continue
        ratios.append(float(values.get(name, 0.0)) / target)
    return min(1.0, max(0.0, max(ratios, default=0.0)))


def apply_expression_appearance_branches(
    model: Any,
    branches: Mapping[str, Mapping[str, Any]],
    values: Mapping[str, float],
    base_color: Any,
    base_opacity: Any,
) -> dict[str, float]:
    """Apply expression deltas over a fixed neutral appearance state."""
    import torch

    color = base_color.clone()
    opacity = base_opacity.clone()
    weights = {}
    for name, branch in branches.items():
        weight = expression_branch_weight(values, branch)
        weights[name] = weight
        if weight <= 0:
            continue
        deltas = branch["deltas"]
        color_delta = torch.as_tensor(deltas[model.color_param_name], dtype=color.dtype, device=color.device)
        opacity_delta = torch.as_tensor(deltas["raw_opacities"], dtype=opacity.dtype, device=opacity.device)
        color = color + weight * color_delta
        opacity = opacity + weight * opacity_delta
    with torch.no_grad():
        getattr(model, model.color_param_name).copy_(color)
        model.raw_opacities.copy_(opacity)
    return weights
