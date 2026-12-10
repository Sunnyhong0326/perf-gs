# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adam update of the packed primitive parameters and the SH rest coefficients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import slangpy as spy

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
    from trainer.backend.render.rasterizer import Rasterizer
    from trainer.config.config import AdamLRs, RasterConfig, RegularizationConfig

# Must match optimizers/adam.slang.
_BETA1 = 0.9
_BETA2 = 0.999
_SH_GROUP_SIZE = 32
_SH_HISTORY_STEPS = 64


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
                 width: int, height: int, fused: bool = False,
                 defer_sh: bool = False, rasterizer: Rasterizer | None = None) -> None:
        extra = ({"fused_adam": ("optimizers/higs_fused.slang", "higsFusedAdam")},) if fused else ()
        if defer_sh:
            extra += ({"restore_sh": ("optimizers/higs_deferred.slang", "higsRestoreSH")},)
        super().__init__(commands, kernels, extra_kernels=extra)
        self._deferred_sh = defer_sh
        self._rasterizer = rasterizer
        self._sh_history_base = 0
        if defer_sh:
            usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
            device = commands.runtime.device
            groups = (capacity + _SH_GROUP_SIZE - 1) // _SH_GROUP_SIZE
            self._sh_group_state = device.create_buffer(size=8 * groups, usage=usage, label="higs_sh_groups")
            self._sh_history = device.create_buffer(size=5 * 4 * _SH_HISTORY_STEPS,
                                                     usage=usage, label="higs_sh_history")
            self._sh_group_words = 2 * groups
        self._primitive = primitive
        self._adam = adam
        self._gradients = gradients
        self._sh = sh
        self._cluster_visible = cluster_visible
        self._capacity = capacity
        self._pixels = float(width * height)
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self._sh_history_base = 0
        if self._deferred_sh:
            self._dispatch(self._k.clear_uint, "higs_clear_sh_groups",
                thread_count=[self._sh_group_words, 1, 1],
                buffer=self._sh_group_state, count=self._sh_group_words)

    def begin_sh_step(self) -> None:
        if self._deferred_sh and self.step_count - self._sh_history_base == _SH_HISTORY_STEPS:
            self.flush_sh()

    def prepare_sh(self, lrs: AdamLRs, degree: int) -> None:
        step = self.step_count + 1
        self._restore_sh(spy.float4(lrs.color, lrs.sh_rest, 1.0 - _BETA1 ** step,
                                   1.0 - _BETA2 ** step), degree, flush=False)

    def flush_sh(self) -> None:
        if self._deferred_sh and self._sh_history_base < self.step_count:
            self._restore_sh(spy.float4(0), 0, flush=True)
            completed = self.step_count
            self.commands.after_submit(lambda: setattr(self, "_sh_history_base", completed))

    def _restore_sh(self, schedule: spy.float4, degree: int, *, flush: bool) -> None:
        raster = self._rasterizer.raster
        sh = self._sh
        rest_floats = sh.rest_floats if sh is not None else 0
        dummy = self._adam.dispatch_args.storage
        self._dispatch(self._k.restore_sh, "higs_flush_sh" if flush else "higs_restore_sh",
            thread_count=[self._capacity, 1, 1], gaussians=self._primitive.values.storage,
            adam_state=self._adam.state.storage, num_gaussians_counter=self._primitive.active_count.storage,
            features_rest=sh.features_rest.storage if sh is not None else dummy,
            adam_rest=sh.adam_rest.storage if sh is not None else dummy,
            tile_count_per_gaussian=raster.tile_count_per_gaussian.storage,
            blend_data=raster.blend_data.storage, group_state=self._sh_group_state,
            history=self._sh_history, schedule=schedule, rest_floats=rest_floats,
            active_rest=min(sh_rest_coeffs(degree) * 3, rest_floats),
            max_splats=self._capacity, completed=self.step_count,
            history_base=self._sh_history_base, flush=int(flush))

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
            sh_group_state=self._sh_group_state if self._deferred_sh else args.storage,
            defer_sh=int(self._deferred_sh),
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
