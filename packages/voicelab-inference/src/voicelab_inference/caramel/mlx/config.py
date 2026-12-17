"""Validate the pinned network geometry before allocating MLX layers."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Stack(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )

    hidden_size: int = Field(gt=0, le=2048)
    intermediate_size: int = Field(gt=0, le=4096)
    num_layers: int = Field(gt=0, le=14)
    num_heads: Literal[16]
    head_dim: Literal[128]


class Backbone(Stack):
    vocab_size: Literal[73448]
    num_kv_heads: Literal[2]
    rms_eps: float = Field(gt=0)
    rope_theta: int = Field(gt=0)
    max_pos: int = Field(gt=1)
    rope_orig_max_pos: int = Field(gt=1)
    rope_short_factor: tuple[float, ...] = Field(min_length=64, max_length=64)
    rope_long_factor: tuple[float, ...] = Field(min_length=64, max_length=64)
    residual_layers: Literal[4]
    residual_no_rope: bool


class Config(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    model: Literal["caramel-2"]
    sample_rate: Literal[48000]
    patch_size: Literal[4]
    feat_dim: Literal[64]
    max_length: Literal[8192]
    fsq_dim: Literal[512]
    fsq_scale: Literal[9]
    backbone: Backbone
    encoder: Stack
    flow: Stack
    vocoder_rates: tuple[
        Literal[8], Literal[6], Literal[5], Literal[2], Literal[2], Literal[2]
    ]
