"""The existing ETP-R1 adapter family. Other experiments can use their own entry point."""

from .local_global import ARMS

MOVE = ("move-local", "move-local-map") + ARMS
ABLATIONS = ("none", "analytic", "linear") + MOVE


def is_move(geometry):
    name = geometry.get("ablation", "none")
    if name not in ABLATIONS:
        raise ValueError(f"Unknown adapter variant: {name}")
    return name in MOVE


def attach(trainer, geometry, state, trace_path=None):
    if is_move(geometry):
        from .move import attach_move
        return attach_move(trainer, geometry, state)
    from .residual import attach as attach_residual
    return attach_residual(trainer, geometry, state, trace_path)
