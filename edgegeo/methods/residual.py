"""Inject a geometry residual into graph features before planning."""

import os
from pathlib import Path
import types

import torch

from ..adapters.etp_r1 import EdgeRuntime
from ..components.dune3d import AnalyticBoxFeatures, Dune3D
from ..components.fusion import EdgeGeometryResidual, LinearGeometryResidual
from ..components.geometry import describe_edge, describe_single_corridor
from ..components.progress import ClauseProgress, InstructionClauses


def attach(trainer, geometry, dune_state, trace_path=None):
    net = trainer.policy.net
    device = next(net.parameters()).device
    analytic = geometry.get("ablation") == "analytic"
    if analytic:
        agent = trainer.config.TASK_CONFIG.SIMULATOR.AGENT_0
        half_extents = (agent.RADIUS, agent.RADIUS, agent.HEIGHT / 2)
    else:
        half_extents = dune_state["half_extents"].tolist()
    single = geometry.get("layout") == "single"
    with torch.random.fork_rng(devices=[], enabled=single):
        dune = (AnalyticBoxFeatures(half_extents) if analytic else Dune3D(half_extents)).to(device)
    if dune_state is not None:
        if analytic and not torch.allclose(dune_state["half_extents"].to(device), dune.half_extents,
                                           atol=1e-5, rtol=0):
            raise ValueError("Analytic checkpoint footprint differs from the Habitat agent")
        dune.load_state_dict(dune_state, strict=True)
    fusion = LinearGeometryResidual if geometry.get("ablation") == "linear" else EdgeGeometryResidual
    branch = fusion(nav_size=net.vln_bert.config.hidden_size).to(device)
    splitter = None
    if geometry.get("query", "full") == "progress":
        from transformers import AutoTokenizer

        tokenizer_root = Path(os.environ["EDGEGEO_ETP_R1_ROOT"]) / "bert_config" / "xlm-roberta-base"
        splitter = InstructionClauses(AutoTokenizer.from_pretrained(str(tokenizer_root), local_files_only=True))
        branch.progress = ClauseProgress(net.vln_bert.config.hidden_size).to(device)
    net.edgegeo_dune = dune
    net.edgegeo_fusion = branch
    runtime = EdgeRuntime(trainer, dune, geometry["history"], geometry["depth_stride"],
                          geometry["sampling"] == "corridor", splitter, trace_path,
                          describe_single_corridor if single else describe_edge)
    trainer.edgegeo_runtime = runtime
    native_graph = trainer._nav_gmap_variable
    native_forward = net.forward

    def build(_self, cur_vp, cur_pos, cur_ori, task_type):
        result = native_graph(cur_vp, cur_pos, cur_ori, task_type)
        runtime.update(cur_vp, cur_pos, cur_ori)
        return result

    def forward(_self, *values, **kwargs):
        mode = kwargs.get("mode")
        if mode == "language" and splitter is not None:
            runtime.capture_language(kwargs["txt_ids"], kwargs["txt_masks"])
        elif mode == "waypoint":
            runtime.capture(kwargs["observations"])
        elif mode == "navigation":
            kwargs["gmap_img_fts"] = runtime.residual(branch, kwargs)
        return native_forward(*values, **kwargs)

    net.forward = types.MethodType(forward, net)
    trainer._nav_gmap_variable = types.MethodType(build, trainer)
    print(f"EdgeGeo sampling={geometry['sampling']} history={geometry['history']} "
          f"depth_stride={geometry['depth_stride']}", flush=True)
    return dune, branch
