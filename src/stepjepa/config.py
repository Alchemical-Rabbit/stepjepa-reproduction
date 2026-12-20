"""Configuration objects for the independent StepJEPA reproduction.

Every default here is traceable to the paper (arXiv 2611.40377v1); the source
table/section is named in the comment so deviations are auditable.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class BackboneCfg:
    # Table 15: SMDM-AR 19M -> 8 layers, 6 heads, d=384, LLaMA tokenizer.
    n_layers: int = 8
    n_heads: int = 6
    d_model: int = 384
    d_ff: int = 1536  # SwiGLU inner width; 4*d reproduces the 19M non-embedding count
    vocab_size: int = 32000
    max_pos: int = 2048
    pos: str = "rope"  # "rope" | "abs"  (Table 16: ProntoQA scratch uses abs. emb.)
    rope_theta: float = 10000.0
    dropout: float = 0.1  # Section E
    tie_embeddings: bool = False  # untied 32k emb -> ~44M total, matches Table 15
    rms_eps: float = 1e-5
    amp: bool = True  # bf16 autocast inside the backbone (losses stay fp32)


@dataclass
class StepJEPACfg:
    K: int = 2  # latent slots per step (Section 2.2)
    M: int = 2  # weight-tied inner refinement passes
    S_ro: int = 3  # total predictor passes incl. base
    p_ro: float = 0.35  # optional detached scheduled-sampling pass rate
    w_ref: float = 0.0  # Table 16: sequential M=2 runs use w_ref=0
    lambda_J: float = 1.0  # JEPA weight, ramped
    ramp_steps: int = 3000  # Section E: lambda_J linear ramp
    w_dec: float = 1.0
    w_cot: float = 1.0
    w_sigreg: float = 1.0
    sigreg_on_pred: bool = True  # L_SIGReg(zhat); False for ProntoQA (Table 16)
    sigreg_dirs: int = 256  # D_u
    sigreg_grid: int = 17  # quadrature points on [-4, 4]
    alpha_g: float = 0.0  # gold-readout mixing
    p_drop: float = 0.0  # readout prompt-key dropout
    J: int = 32  # positional jitter range
    latent_pos: str = "compact"  # "compact" | "shared"
    halt_threshold: float = 0.5
    L_s: int = 32  # step canvas
    L_a: int = 8  # answer canvas
    detach_rollout: bool = False  # Table 12a ablation
    detach_decoder: bool = False  # Table 6 ablation
    detach_readout: bool = False  # Table 6 ablation
    jepa_on: bool = True  # lambda_J = 0 ablation ("w/o JEPA")
    jepa_shuffle: str = "none"  # "none" | "step" | "batch": our causal control
    sep_canv_role: bool = False  # separate e_canv for decoder step tokens (Sec. 2.1)


@dataclass
class TrainCfg:
    lr: float = 5e-4  # Table 16, 19M scratch
    wd: float = 0.05  # Table 6 canonical ProntoQA
    beta2: float = 0.999
    clip: float = 2.0
    epochs: int = 60
    batch_size: int = 128  # effective
    micro_batch: int = 32
    warmup_steps: int = 234
    min_lr_frac: float = 0.15  # Section B: 0.15x cosine floor
    seed: int = 0
    eval_every: int = 1
    log_every: int = 20
    device: str = "cuda"
    dtype: str = "bfloat16"
    grad_checkpoint: bool = False
    wd_scope: str = "all"  # "all" (paper: all backbone params) | "matrices" (exclude emb/norm/bias)


@dataclass
class DataCfg:
    task: str = "prontoqa"
    depth: int = 4
    n_train: int = 9000
    n_val: int = 200
    n_test: int = 800
    data_seed: int = 1234
    cache_dir: str = "data"
    s0_mode: str = "neutral"  # "neutral" (paper) | "query" (our variant)
    n_decoy: int = 3
    train_depths: str = "3,4,5,6"


@dataclass
class Config:
    backbone: BackboneCfg = field(default_factory=BackboneCfg)
    stepjepa: StepJEPACfg = field(default_factory=StepJEPACfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    data: DataCfg = field(default_factory=DataCfg)
    method: str = "stepjepa"  # stepjepa | cot | direct | codi | pccot | simcot
    run_name: str = "run"
    out_dir: str = "runs"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path: str) -> "Config":
        with open(path) as f:
            d = json.load(f)
        return Config(
            backbone=BackboneCfg(**d["backbone"]),
            stepjepa=StepJEPACfg(**d["stepjepa"]),
            train=TrainCfg(**d["train"]),
            data=DataCfg(**d["data"]),
            method=d.get("method", "stepjepa"),
            run_name=d.get("run_name", "run"),
            out_dir=d.get("out_dir", "runs"),
            notes=d.get("notes", ""),
        )

    def override(self, dotted: dict[str, Any]) -> "Config":
        for key, val in dotted.items():
            parts = key.split(".")
            obj: Any = self
            for p in parts[:-1]:
                obj = getattr(obj, p)
            if not hasattr(obj, parts[-1]):
                raise KeyError(f"unknown config key {key}")
            cur = getattr(obj, parts[-1])
            if isinstance(cur, bool):
                val = str(val).lower() in ("1", "true", "yes")
            elif isinstance(cur, int) and not isinstance(cur, bool):
                val = int(val)
            elif isinstance(cur, float):
                val = float(val)
            setattr(obj, parts[-1], val)
        return self


def prontoqa_scratch(**kw) -> Config:
    """Table 16 row '19M Scratch' / Table 6 canonical ProntoQA cohort."""
    c = Config()
    c.backbone.pos = "abs"
    c.stepjepa.K = 2
    c.stepjepa.M = 1
    c.stepjepa.S_ro = 2
    c.stepjepa.p_ro = 0.0
    c.stepjepa.w_cot = 0.0
    c.stepjepa.alpha_g = 0.0
    c.stepjepa.p_drop = 0.50
    c.stepjepa.J = 0
    c.stepjepa.latent_pos = "compact"
    c.stepjepa.sigreg_on_pred = False
    c.stepjepa.L_s = 32
    c.stepjepa.L_a = 8
    c.train.epochs = 60
    c.train.wd = 0.05
    c.train.lr = 5e-4
    c.data.task = "prontoqa"
    return c.override(kw)


def igsm_scratch(**kw) -> Config:
    """Table 16 row '19M Scratch', iGSM sub-cohort."""
    c = Config()
    c.backbone.pos = "rope"
    c.stepjepa.K = 2
    c.stepjepa.M = 2
    c.stepjepa.S_ro = 3
    c.stepjepa.p_ro = 0.35
    c.stepjepa.w_cot = 1.0
    c.stepjepa.alpha_g = 0.5
    c.stepjepa.J = 32
    c.stepjepa.L_s = 24
    c.stepjepa.L_a = 12
    c.train.epochs = 10
    c.train.wd = 0.01
    c.train.lr = 5e-4
    c.data.task = "igsm"
    c.data.n_train = 100000
    c.data.n_val = 512
    c.data.n_test = 500
    return c.override(kw)
