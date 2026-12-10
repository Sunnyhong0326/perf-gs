# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adam update of the packed primitive parameters and the SH rest coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import (
    AdamResources,
    GradientResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)
from trainer.common.sh import sh_rest_coeffs

if TYPE_CHECKING:
    import slangpy as spy

    from trainer.config.config import AdamLRs, RasterConfig, RegularizationConfig

# Must match optimizers/adam.slang.
_BETA1 = 0.9
_BETA2 = 0.999


class AdamOptimizer(ComputePass):
    """Owns the Adam dispatches, the moments and the bias-correction step count."""

    KERNELS = {
        "prepare_args": ("densify/densify_dispatch.slang", "prepareDensifyArgs"),
        "adam": ("optimizers/adam.slang", "adamStep"),
        "adam_rest": ("optimizers/adam.slang", "adamStepRest"),
        "clear_state": ("optimizers/grad_utils.slang", "clearAdamState"),
        "clear_grad": ("optimizers/grad_utils.slang", "clearGradBuffer"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, adam: AdamResources,
                 gradients: GradientResources, sh: SphericalHarmonicsResources | None,
                 cluster_visible: spy.NDBuffer, capacity: int,
                 width: int, height: int, fused: bool = False) -> None:
        extra = ({"fused_adam": ("optimizers/higs_fused.slang", "higsFusedAdam")},) if fused else ()
        super().__init__(commands, kernels, extra_kernels=extra)
        self._primitive = primitive
        self._adam = adam
        self._gradients = gradients
        self._sh = sh
        self._cluster_visible = cluster_visible
        self._capacity = capacity
        self._pixels = float(width * height)
        self.step_count = 0

    def reset(self) -> None:
        self.step_count = 0

    def record(self, lrs: AdamLRs, sh_degree: int) -> None:
        cfg = self._next_config(lrs)
        count = self._primitive.active_count
        args = self._prepare_dispatch()
        with self._marker_group("adam_main"):
            self._dispatch_indirect(self._k.adam, "adam", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                **self._gradients.param_kwargs(),
                cluster_visible=self._cluster_visible.storage,
                cfg=cfg,
                pixels_per_step=self._pixels)

        if self._sh is None:
            return
        rest_floats = self._sh.rest_floats
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if sh_degree else 0
        with self._marker_group("adam_rest"):
            self._dispatch_indirect(self._k.adam_rest, "adam_rest", args,
                features_rest=self._sh.features_rest.storage,
                features_rest_grad=self._sh.features_rest_grad.storage,
                adam_rest=self._sh.adam_rest.storage,
                num_gaussians_counter=count.storage,
                cluster_visible=self._cluster_visible.storage,
                lr_rest=lrs.sh_rest,
                bias_correction1=cfg["bias_correction1"],
                bias_correction2=cfg["bias_correction2"],
                pixels_per_step=self._pixels,
                rest_floats=rest_floats,
                active_rest_floats=active_rest,
                max_splats=self._capacity,
                step=self.step_count)

    def _next_config(self, lrs: AdamLRs) -> dict[str, float | int]:
        self.step_count += 1
        return {
            "lr_mean": lrs.mean, "lr_scale": lrs.scale, "lr_rot": lrs.rot,
            "lr_opacity": lrs.opacity, "lr_color": lrs.color,
            "bias_correction1": 1.0 - _BETA1 ** float(self.step_count),
            "bias_correction2": 1.0 - _BETA2 ** float(self.step_count),
            "step": self.step_count,
        }

    def _prepare_dispatch(self) -> spy.NDBuffer:
        args = self._adam.dispatch_args
        self._dispatch(self._k.prepare_args, "adam_prepare_args", thread_count=[1, 1, 1],
            count_buf=self._primitive.active_count.storage, dispatch_args=args.storage,
            max_splats=self._capacity)
        return args

    def record_fused(self, lrs: AdamLRs, sh_degree: int, camera: spy.Buffer,
                     raster: RasterConfig, regularization: RegularizationConfig) -> None:
        cfg = self._next_config(lrs)
        args = self._prepare_dispatch()
        sh = self._sh
        # The zero-degree branch reads neither binding.
        rest = sh.features_rest.storage if sh is not None else args.storage
        moments = sh.adam_rest.storage if sh is not None else args.storage
        grads = self._gradients.params
        self._dispatch_indirect(self._k.fused_adam, "higs_fused_adam", args,
            gaussians=self._primitive.values.storage, adam_state=self._adam.state.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            camera=camera, filter_3D=self._primitive.filter_3d.storage,
            cluster_visible=self._cluster_visible.storage, **self._gradients.seed_kwargs(),
            grad_opacity=grads["opacity"].storage, grad_color_r=grads["color_r"].storage,
            grad_color_g=grads["color_g"].storage, grad_color_b=grads["color_b"].storage,
            rest_input=rest, features_rest=rest, adam_rest=moments,
            cfg=cfg, pixels_per_step=self._pixels, lr_rest=lrs.sh_rest, active_sh_degree=sh_degree,
            rest_floats=sh.rest_floats if sh is not None else 0, max_splats=self._capacity,
            mip_enabled=int(raster.mip_enabled), kernel_size=raster.kernel_size,
            w_opacity=regularization.opacity_weight, w_scale=regularization.scale_weight)

    def clear_state(self) -> None:
        """Zero every moment (after a wholesale parameter replacement)."""
        self._dispatch(self._k.clear_state, "clear_adam_state",
            thread_count=[self._capacity, 1, 1],
            adam_state=self._adam.state.storage,
            max_splats=self._capacity)
        if self._sh is not None:
            count = self._capacity * self._sh.moment_planes
            self._dispatch(self._k.clear_uint, "clear_adam_rest",
                thread_count=[count, 1, 1],
                buffer=self._sh.adam_rest.storage, count=count)

    def zero_grad(self) -> None:
        """Zero the parameter gradients and 2D seeds, for isolated forward/backward probes.

        Training steps never need it: projection and Adam reset what they consume.
        """
        for buffer in (*self._gradients.params.values(), *self._gradients.seeds.values()):
            self._dispatch(self._k.clear_grad, "grad_clear",
                thread_count=[self._capacity, 1, 1],
                grad_buffer=buffer.storage,
                max_splats=self._capacity)
