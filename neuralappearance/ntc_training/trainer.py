# SPDX-License-Identifier: Apache-2.0

"""NTC grid and decode network training, step for step as ``TextureSet::RunCompressionSteps``.

Differences from the SDK: matrix products on cooperative vectors (FP16 as the SDK's tensor cores,
rounding inside the hardware), weight gradients reduced per warp, then in a fixed order, latent
gradients summed in 64-bit fixed point, latent Adam bias correction with step + 1 (as the
network's). Steps are recorded as RTNAM records them: a block of steps per command buffer with a
global barrier after each kernel, several blocks queued, the device waited for only at the end of an
iteration, where the loss read back asynchronously sets the next loss scale. The loss is the SDK's
L2 against a reference pyramid; its gradient reaches the network output without the channel mapping
scale, as in the SDK. A ``loss`` object replaces it (``TexelLoss``): it chooses the color mip
distribution of the texel runs, fills its samples for the batch texels, runs the per-texel kernel
whose output gradient reaches ``backward_texel`` the same way, and records its own update after the
NTC update of the step. The NTC side gets no gradient during the loss's ``warmup`` steps; its Adam bias
correction counts steps from the first step after them; its learning-rate and quantization schedules follow
the steps of the run.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Protocol
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from ntc_training import sdk_rng
from ntc_training.ntc_forward import (
    BIAS_OFFSETS,
    LAYER_SHAPES,
    NUM_PARAMS,
    STAGE_FP8,
    STAGE_INT8,
    WEIGHT_OFFSETS,
    ColorMip,
    Layer,
    check_inputs,
    create_buffer,
    flatten_latents,
    flatten_layers,
    network_uniforms,
    neural_mip_table,
    unflatten_layers,
)

MODULE = Path(__file__).with_name('ntc_train.slang')
F32 = np.float32
NUM_COLUMNS = sum(o for _, o in LAYER_SHAPES)
NUM_WEIGHTS = BIAS_OFFSETS[0]
COOP_ALIGNMENT = 64
FREEZE_RATIO = F32(0.95)
FP8_RATIO = F32(0.96)
INT8_RATIO = F32(0.98)


@dataclass(frozen=True)
class Settings:
    seed: int
    steps: int = 100000
    steps_per_iteration: int = 1000
    network_learning_rate: float = 0.005
    grid_learning_rate: float = 0.1
    batch: int = 64 * 1024
    batch_schedule: tuple[int, ...] = ()
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    chunk: int = 256
    valid_channels: int = 8
    block_steps: int = 16
    blocks_in_flight: int = 8
    early_stats: int = 0
    timing_start: int = 0
    timing_steps: int = 0


@dataclass
class Iteration:
    step: int
    loss: float
    loss_scale: float
    milliseconds_per_step: float
    stats: dict | None = None


class TexelLoss(Protocol):
    """Loss of the trainer in place of the SDK L2. ``dispatch`` records a kernel into the step's command buffer."""

    loss_divisor: float
    warmup: int
    """Steps at the start of the run whose NTC gradient is zero."""

    def cdf(self, color_mips: Sequence[ColorMip]) -> list[float]:
        """Color mip cdf of the texel runs, 16 entries. Called once, by the trainer, with its color mips."""

    def train(self, network: dict, state: dict, loss_params: dict, step: int, dispatch: Callable) -> None:
        """Samples for the batch texels and the per-texel kernel: ``texel_loss`` and ``backward_texel``."""

    def resize(self, batch: int) -> None:
        """Batch of the following steps, at most the batch it was built for. Called while the device is idle."""

    def update(self, encoder: spy.CommandEncoder, step: int, dispatch: Callable) -> None:
        """Updates after the NTC update of ``step``."""

    def record_stats(self, encoder: spy.CommandEncoder) -> None:
        """Copies what ``read_stats`` needs, at the last step of an iteration and after each early step."""

    def read_stats(self) -> dict:
        """Statistics of the last step copied by ``record_stats``; the device must have finished it."""


class Timer:
    """GPU time between timestamps written after each recorded kernel of a step, summed per kernel name, and host
    time spent recording the steps."""

    CAPACITY = 256

    def __init__(self, device: spy.Device):
        self.pool = device.create_query_pool(type=spy.QueryType.timestamp, count=self.CAPACITY)
        self.labels: list[str] = []
        self.gpu: dict[str, float] = {}
        self.host = 0.0
        self.steps = 0

    def mark(self, encoder: spy.CommandEncoder, label: str) -> None:
        if len(self.labels) == self.CAPACITY:
            raise RuntimeError(f'more than {self.CAPACITY} timestamps in one step')
        encoder.write_timestamp(self.pool, len(self.labels))
        self.labels.append(label)

    def finish_step(self) -> None:
        """Adds the timestamps of the step the device has finished."""
        times = self.pool.get_timestamp_results(0, len(self.labels))
        for label, t0, t1 in zip(self.labels[1:], times, times[1:]):
            self.gpu[label] = self.gpu.get(label, 0.0) + t1 - t0
        self.labels.clear()
        self.pool.reset()
        self.steps += 1

    def summary(self) -> dict:
        """Milliseconds per step: GPU time per kernel name, their sum, and host recording time."""
        gpu = {label: t * 1000 / self.steps for label, t in self.gpu.items()}
        return {'steps': self.steps, 'gpu_ms': gpu, 'gpu_total_ms': sum(gpu.values()),
                'host_record_ms': self.host * 1000 / self.steps}


def cosine(step: int, lr_max: float, steps: int) -> F32:
    return F32(0.5) * F32(lr_max) * (F32(1) + np.cos(F32(step) * F32(np.pi) / F32(steps)))


def adam_constants(s: Settings, loss_scale: float, step: float, lr: F32, seed: int, half_offset: int) -> dict:
    bc1 = F32(1) - F32(s.beta1) ** F32(step)
    bc2 = F32(1) - F32(s.beta2) ** F32(step)
    return {
        'inv_loss_scale': float(F32(1) / F32(loss_scale)),
        'beta1': s.beta1,
        'beta2': s.beta2,
        'epsilon': s.epsilon,
        'step_size': float(lr * (F32(1) / bc1)),
        'inv_sqrt_bias_correction2': float(F32(1) / np.sqrt(bc2)),
        'seed': seed,
        'half_offset': half_offset,
    }


def table(pdf: Sequence[F32]) -> list[float]:
    """Float32 cdf of ``pdf`` as the SDK accumulates it, padded to 16 entries."""
    total = F32(0)
    for p in pdf:
        total = F32(total + p)
    cdf, prev = [], F32(0)
    for p in pdf:
        prev = F32(p / total + prev)
        cdf.append(float(prev))
    return cdf + [0.0] * (16 - len(cdf))


def rtnam_cdf(num_mips: int) -> list[float]:
    """RTNAM training level pdf ``floor(-log2(1 - u (1 - 2^-M)))``: P(l) proportional to 2^-l."""
    return table([F32(2.0 ** -l) for l in range(num_mips)])


def mip_cdf(color_mips: Sequence[ColorMip]) -> list[float]:
    """``mipInfos[].cdf``: pdf proportional to ``max(texels, 512)``, float32 as the SDK."""
    return table([F32(max(w * h, 512)) for w, h, *_ in color_mips])


def mma_offsets(rows: int, cols: int) -> np.ndarray:
    """Half index in the SDK's MMA weight layout (``tin::host::HMatrixB``) of each (col, row)."""
    r = np.arange(rows)[None, :]
    c = np.arange(cols)[:, None]
    rp = r // 2
    mma_idx = (c // 16) * (rows // 16) + rp // 8
    sub_r, sub_c = rp % 8, c % 16
    return ((32 * mma_idx + (sub_c % 8) * 4 + sub_r % 4) * 4 + (sub_c // 8) * 2 + sub_r // 4) * 2 + r % 2


def aligned(n: int) -> int:
    return (n + COOP_ALIGNMENT - 1) // COOP_ALIGNMENT * COOP_ALIGNMENT


class CoopLayout:
    """FP16 training-optimal matrices of the four layers, then the bias vectors. ``index[p]``: FP16
    index of parameter ``p`` (``weights_q`` order) in a gradient slot."""

    def __init__(self, device: spy.Device):
        layout, half = spy.CoopVecMatrixLayout.training_optimal, spy.DataType.float16
        self.matrices, self.weight_offsets, start = [], [], 0
        for n_in, n_out in LAYER_SHAPES:
            desc = device.create_coop_vec_matrix_desc(n_out, n_in, layout, half, start)
            self.matrices.append(desc)
            self.weight_offsets.append(start)
            start = aligned(start + desc.size)
        self.weights_bytes = start
        self.bias_offsets = [2 * (o - BIAS_OFFSETS[0]) for o in BIAS_OFFSETS]
        self.biases_bytes = 2 * (NUM_PARAMS - NUM_WEIGHTS)
        self.slot_bytes = aligned(self.weights_bytes + self.biases_bytes)
        self.index = np.empty(NUM_PARAMS, np.int32)
        for l, (n_in, n_out) in enumerate(LAYER_SHAPES):
            rows = self.to_layout(device, l, np.repeat(np.arange(1, n_out + 1)[:, None], n_in, 1))
            cols = self.to_layout(device, l, np.repeat(np.arange(1, n_in + 1)[None, :], n_out, 0))
            at = np.nonzero(rows)[0]
            flat = (rows[at] - 1) * n_in + cols[at] - 1
            if not np.array_equal(np.sort(flat), np.arange(n_in * n_out)):
                raise RuntimeError(f'layer {l}: training-optimal layout does not hold every weight once')
            self.index[WEIGHT_OFFSETS[l] + flat] = self.weight_offsets[l] // 2 + at
            biases = np.arange(n_out)
            self.index[BIAS_OFFSETS[l] + biases] = (self.weights_bytes + self.bias_offsets[l]) // 2 + biases

    def source(self, layer: int, start: int) -> spy.CoopVecMatrixDesc:
        """Row-major FP32 matrix of ``layer`` in a parameter buffer whose weight set begins at ``start``."""
        n_in, n_out = LAYER_SHAPES[layer]
        return spy.CoopVecMatrixDesc({'rows': n_out, 'cols': n_in, 'layout': spy.CoopVecMatrixLayout.row_major,
                                      'element_type': spy.DataType.float32, 'size': n_in * n_out * 4,
                                      'offset': (start + WEIGHT_OFFSETS[layer]) * 4, 'row_col_stride': n_in * 4})

    def to_layout(self, device: spy.Device, layer: int, values: np.ndarray) -> np.ndarray:
        """Small integers of a row-major matrix, read back in the layer's training-optimal order."""
        src = device.create_buffer(usage=spy.BufferUsage.shader_resource,
                                   data=np.ascontiguousarray(values, F32).ravel())
        dst_desc = self.matrices[layer]
        dst = device.create_buffer(size=dst_desc.offset + dst_desc.size,
                                   usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
        encoder = device.create_command_encoder()
        encoder.clear_buffer(dst)
        encoder.convert_coop_vec_matrix(dst, dst_desc, src, self.source(layer, -WEIGHT_OFFSETS[layer]))
        device.submit_command_buffer(encoder.finish())
        device.wait()
        out = dst.to_numpy().view(np.float16)[dst_desc.offset // 2:]
        return np.rint(out.astype(F32)).astype(np.int64)


def sdk_initial_state(grid_shapes: Sequence[tuple[int, int]], num_features: int,
                      seed: int) -> tuple[list[np.ndarray], list[Layer]]:
    """SDK random initialization (``BeginCompression``) for ``(width, height)`` neural mips."""
    pixels = [w * h for w, h in grid_shapes]
    total = sum(pixels)
    flat = sdk_rng.fill_normal(total * num_features, seed, 0.25, 0.5, 0.0, 1.0)
    latents, start = [], 0
    for (w, h), n in zip(grid_shapes, pixels, strict=True):
        planes = [flat[(f // 2) * total * 2 + (start + np.arange(n)) * 2 + f % 2].reshape(h, w)
                  for f in range(num_features)]
        latents.append(np.stack(planes))
        start += n
    layers = []
    for index, (n_in, n_out) in enumerate(LAYER_SHAPES):
        values = sdk_rng.fill_normal(n_in * n_out, seed + 1 + index, float(np.sqrt(F32(2) / F32(n_in))), 0.0,
                                     -1000.0, 1000.0)
        layers.append((values[mma_offsets(n_in, n_out)], np.zeros(n_out, np.float16)))
    return latents, layers


class Trainer:
    def __init__(
        self,
        device: spy.Device,
        latents: Sequence[np.ndarray],
        layers: Sequence[Layer],
        mapping: np.ndarray,
        color_mips: Sequence[ColorMip],
        reference: Sequence[np.ndarray] | None,
        settings: Settings,
        loss: TexelLoss | None = None,
    ):
        """``reference``: per color mip, shape (height, width, 8), the latent the L2 loss fits, rounded to FP16.
        None with a ``loss``. ``settings.batch_schedule``: batch per stage, the stages splitting the steps equally
        as RTNAM's batch schedule; empty for ``settings.batch`` throughout, which must be its largest batch."""
        self.batches = tuple(settings.batch_schedule) or (settings.batch,)
        if any(b <= 0 or b % settings.chunk or b % 32 for b in self.batches):
            raise ValueError('every batch must be a positive multiple of the chunk and of 32')
        if max(self.batches) != settings.batch:
            raise ValueError('batch must be the largest batch of the schedule')
        self.device = device
        self.module = spy.Module.load_from_file(device, str(MODULE))
        self.s = settings
        self.num_features = check_inputs(latents, layers, color_mips)
        self.color_mips = list(color_mips)
        self.mapping = np.asarray(mapping, F32)
        self.neural_mips = neural_mip_table(latents)
        self.grid_shapes = [(lat.shape[2], lat.shape[1]) for lat in latents]
        self.total_pixels = sum(w * h for w, h in self.grid_shapes)
        if (loss is None) == (reference is None):
            raise ValueError('a reference for the L2 loss, none with a loss')
        self.loss = loss
        if settings.early_stats and (loss is None or not 0 < settings.early_stats <= settings.steps):
            raise ValueError('early statistics need a loss and at most the run steps')
        if not 0 <= settings.timing_start <= settings.timing_start + settings.timing_steps <= settings.steps:
            raise ValueError('timed steps outside the run')
        if settings.timing_steps and settings.early_stats > settings.timing_start:
            raise ValueError('early statistics overlap the timed steps')
        self.ntc_start = 0 if loss is None else loss.warmup
        if not 0 <= self.ntc_start <= settings.steps:
            raise ValueError(f'warm-up of {self.ntc_start} steps outside the run')
        self.timer = Timer(device) if settings.timing_steps else None
        self.timing = False
        self.encoder = None
        if reference is not None:
            if len(reference) != len(color_mips):
                raise ValueError('one reference image per color mip')
            for (w, h, *_), ref in zip(color_mips, reference, strict=True):
                if ref.shape != (h, w, 8):
                    raise ValueError(f'reference of shape {ref.shape}, expected {(h, w, 8)}')
            reference_values = np.concatenate([np.asarray(r, np.float16).astype(F32).ravel() for r in reference])
        else:
            reference_values = np.zeros(1, F32)

        lat = flatten_latents(latents)
        weights = np.tile(flatten_layers(layers), 2)
        b = settings.batch
        self.buffers = {
            'latents_base': create_buffer(device, lat),
            'latents_q': create_buffer(device, lat),
            'latent_m1': create_buffer(device, np.zeros_like(lat)),
            'latent_m2': create_buffer(device, np.zeros_like(lat)),
            'latent_grad': create_buffer(device, np.zeros(lat.size, np.int64)),
            'grad_mask': create_buffer(device, np.zeros((self.total_pixels + 31) // 32, np.uint32)),
            'weights_base': create_buffer(device, weights),
            'weights_q': create_buffer(device, weights),
            'weight_m1': create_buffer(device, np.zeros(NUM_PARAMS, F32)),
            'weight_m2': create_buffer(device, np.zeros(NUM_PARAMS, F32)),
            'weight_grad': create_buffer(device, np.zeros(NUM_PARAMS, F32)),
            'texels': create_buffer(device, np.zeros((b, 4), np.int32)),
            'output_grads': create_buffer(device, np.zeros(b * 16, F32)),
            'texel_loss': create_buffer(device, np.zeros(b, F32)),
            'partials': create_buffer(device, np.zeros(b // settings.chunk * NUM_PARAMS, F32)),
            'reference': create_buffer(device, reference_values),
        }
        self.coop = CoopLayout(device)
        coop_usage = (spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
                      | spy.BufferUsage.copy_destination)
        self.buffers |= {
            'coop_weights': device.create_buffer(size=self.coop.weights_bytes, usage=coop_usage),
            'coop_biases': device.create_buffer(size=self.coop.biases_bytes, usage=coop_usage),
            'grad_slots': device.create_buffer(size=b // 32 * self.coop.slot_bytes, usage=coop_usage),
            'slot_index': create_buffer(device, self.coop.index),
        }
        offsets = np.cumsum([0] + [w * h * 8 for w, h, *_ in color_mips])[:-1]
        pixel_offsets = np.cumsum([0] + [w * h for w, h in self.grid_shapes])[:-1]
        self.state_fields = {
            **self.buffers,
            'coop_weight_offsets': spy.int4(*self.coop.weight_offsets),
            'coop_bias_offsets': spy.int4(*self.coop.bias_offsets),
            'slot_bytes': self.coop.slot_bytes,
            'slot_bias_start': self.coop.weights_bytes,
            'reference_offsets': [int(v) for v in offsets] + [0] * (16 - len(offsets)),
            'pixel_offsets': [int(v) for v in pixel_offsets] + [0] * (8 - len(pixel_offsets)),
            'num_neural_mips': len(self.grid_shapes),
            'total_pixels': self.total_pixels,
            'batch': b,
            'chunk': settings.chunk,
        }
        self.sampling = {
            'texels': self.buffers['texels'],
            'cdf': mip_cdf(color_mips) if loss is None else loss.cdf(color_mips),
            'num_mips': len(color_mips),
            'width': color_mips[0][0],
            'height': color_mips[0][1],
            'seed': 0,
        }
        self.loss_readback = device.create_buffer(size=b * 4, usage=spy.BufferUsage.copy_destination,
                                                  memory_type=spy.MemoryType.read_back)
        self.fence = device.create_fence(0)
        self.fence_value = 0
        self.rng = sdk_rng.Mt19937(settings.seed)
        self.step = 0
        self.loss_scale = 256.0
        self.history: list[Iteration] = []
        self.early: list[dict] = []
        self.batch = settings.batch
        self.readback_batch = settings.batch
        self.boundaries = [t for t in range(1, settings.steps) if self.batch_at(t) != self.batch_at(t - 1)]
        self.set_batch(self.batch_at(0))

    def batch_at(self, step: int) -> int:
        """Batch of ``step``: RTNAM ``BatchInstanceScheduler`` periods."""
        period = self.s.steps / len(self.batches)
        return self.batches[min(int(step / period), len(self.batches) - 1)]

    def set_batch(self, batch: int) -> None:
        if batch != self.batch:
            self.batch = batch
            self.state_fields['batch'] = batch
            if self.loss is not None:
                self.loss.resize(batch)

    def next_boundary(self, step: int) -> int:
        return next((t for t in self.boundaries if t > step), self.s.steps)

    def network(self, stage: int, weight_start: int) -> dict:
        return network_uniforms(self.buffers['latents_q'], self.buffers['weights_q'], self.color_mips,
                                self.neural_mips, self.mapping, self.num_features, stage, weight_start)

    def schedule(self) -> tuple[int, int, int]:
        steps = F32(self.s.steps)
        return int(steps * FREEZE_RATIO), int(steps * FP8_RATIO), int(steps * INT8_RATIO)

    def dispatch(self, kernel, *args, **kwargs) -> None:
        """While steps are recorded, appends to their command buffer, else runs and waits."""
        if self.encoder is None:
            kernel(*args, **kwargs)
            self.device.wait()
            return
        kernel.append_to(self.encoder, *args, **kwargs)
        self.encoder.global_barrier()
        if self.timing:
            self.timer.mark(self.encoder, kernel.name)

    def prepare_network(self, half: int) -> None:
        """The weight set from ``half`` in FP16 for the cooperative-vector kernels, gradient slots cleared.
        Records while steps are recorded, else runs and waits."""
        standalone = self.encoder is None
        if standalone:
            self.encoder = self.device.create_command_encoder()
        try:
            self.encoder.convert_coop_vec_matrices(self.buffers['coop_weights'], self.coop.matrices,
                                                   self.buffers['weights_q'],
                                                   [self.coop.source(l, half) for l in range(len(LAYER_SHAPES))])
            self.encoder.clear_buffer(self.buffers['grad_slots'])
            self.dispatch(self.module.ntc_pack_biases, self.state_fields, half, self.buffers['coop_biases'],
                          spy.grid(((NUM_PARAMS - NUM_WEIGHTS) // 2,)))
        finally:
            if standalone:
                encoder, self.encoder = self.encoder, None
                self.device.submit_command_buffer(encoder.finish())
                self.device.wait()

    def iteration_end(self) -> int:
        """Step count at the end of the iteration the next step belongs to."""
        return min((self.step // self.s.steps_per_iteration + 1) * self.s.steps_per_iteration, self.s.steps)

    def record_step(self) -> None:
        """Records the next step into ``self.encoder`` and advances the host state. At the end of an iteration
        also copies the step's texel losses for ``read_loss``; then and after each early step, the loss statistics."""
        s, m, step, end = self.s, self.module, self.step, self.iteration_end()
        if self.batch_at(step) != self.batch:
            raise RuntimeError(f'step {step} recorded at batch {self.batch}, scheduled {self.batch_at(step)}')
        if self.timing:
            self.timer.mark(self.encoder, 'start')
        freeze_step, fp8_step, int8_step = self.schedule()
        quantize_fp8 = fp8_step < step <= int8_step
        quantize_int8 = step > int8_step
        half = NUM_PARAMS if quantize_int8 else 0

        if step == fp8_step:
            for name in ('weights_base', 'weights_q'):
                self.encoder.copy_buffer(self.buffers[name], NUM_PARAMS * 4, self.buffers[name], 0, NUM_PARAMS * 4)
            self.encoder.global_barrier()
        if quantize_fp8 or quantize_int8:
            self.dispatch(m.ntc_fake_quantize, self.state_fields, half, int(quantize_fp8), spy.grid((NUM_COLUMNS,)))
        self.prepare_network(half)

        self.dispatch(m.ntc_clear_mask, self.state_fields, spy.grid(((self.total_pixels + 31) // 32,)))
        stage = STAGE_INT8 if quantize_int8 else STAGE_FP8
        loss_params = {'gradient_scale': float(F32(self.loss_scale) / F32(self.batch)),
                       'accumulate_latents': int(step < freeze_step)}
        network = self.network(stage, half)
        self.sampling['seed'] = self.rng.next_uint32()
        self.dispatch(m.ntc_sample, self.sampling, spy.grid((self.batch,)))
        if self.loss is None:
            self.dispatch(m.ntc_train_texel, network, self.state_fields, loss_params, spy.grid((self.batch,)))
        else:
            self.loss.train(network, self.state_fields, loss_params, step, self.dispatch)
        self.dispatch(m.ntc_weight_chunk, self.state_fields, spy.grid((self.batch // s.chunk, NUM_PARAMS)))
        self.dispatch(m.ntc_weight_sum, self.state_fields, spy.grid((NUM_PARAMS,)))

        adam_step = max(step - self.ntc_start, 0) + 1
        network_lr = cosine(step, s.network_learning_rate, s.steps)
        self.dispatch(m.ntc_network_adam, self.state_fields,
                      adam_constants(s, self.loss_scale, adam_step, network_lr, self.rng.next_uint32(), half),
                      spy.grid((NUM_PARAMS,)))
        if step == freeze_step:
            self.dispatch(m.ntc_freeze, self.state_fields, spy.grid((self.total_pixels * self.num_features,)))
        elif step < freeze_step:
            grid_lr = cosine(step, s.grid_learning_rate, s.steps)
            self.dispatch(m.ntc_latent_adam, self.network(stage, half), self.state_fields,
                          adam_constants(s, self.loss_scale, adam_step, grid_lr, self.rng.next_uint32(), 0),
                          spy.grid((self.num_features // 2, self.total_pixels)))

        if self.loss is not None:
            self.loss.update(self.encoder, step, self.dispatch)
            if self.timing:
                self.timer.mark(self.encoder, 'loss_update')

        self.step += 1
        if self.step == end:
            self.encoder.copy_buffer(self.loss_readback, 0, self.buffers['texel_loss'], 0, self.batch * 4)
            self.readback_batch = self.batch
        if self.loss is not None and (self.step == end or self.step <= s.early_stats):
            self.loss.record_stats(self.encoder)

    def read_loss(self) -> float:
        """Loss of the last step of the last finished iteration; the device must have finished it."""
        values = self.loss_readback.to_numpy().view(F32)[:self.readback_batch]
        loss = float(values.astype(np.float64).sum()) / self.readback_batch
        divisor = self.s.valid_channels if self.loss is None else self.loss.loss_divisor
        return float(F32(loss) / F32(divisor))

    def submit(self, steps: int, timed: bool = False) -> int:
        """Records ``steps`` steps of one batch stage into one command buffer and submits it. At the first step of a
        stage, waits for the device before the batch changes. Returns its fence value."""
        if self.batch_at(self.step) != self.batch:
            self.fence.wait(self.fence_value)
            self.set_batch(self.batch_at(self.step))
        self.encoder = self.device.create_command_encoder()
        self.timing = timed
        try:
            for _ in range(steps):
                start = time.perf_counter()
                self.record_step()
                if timed:
                    self.timer.host += time.perf_counter() - start
        finally:
            encoder, self.encoder = self.encoder, None
            self.timing = False
        self.fence_value += 1
        self.device.submit_command_buffers([encoder.finish()], signal_fences=[self.fence],
                                           signal_fence_values=[self.fence_value])
        return self.fence_value

    def run_step(self) -> float | None:
        """One training step, waited for. Returns the loss when it is the last step of an iteration."""
        end = self.iteration_end()
        self.fence.wait(self.submit(1))
        return self.read_loss() if self.step == end else None

    def update_loss_scale(self, loss: float) -> None:
        """SDK loss scale for the next iteration from the loss of the last one."""
        self.loss_scale = float(min(F32(32768), F32(128) / np.sqrt(F32(loss)))) if loss > 0 else 32768.0

    def finish_iteration(self, start: float, steps: int, on_iteration: Callable[[Iteration], None] | None) -> None:
        loss = self.read_loss()
        item = Iteration(self.step, loss, self.loss_scale, (time.perf_counter() - start) * 1000 / steps,
                         None if self.loss is None else self.loss.read_stats())
        self.update_loss_scale(loss)
        self.history.append(item)
        if on_iteration:
            on_iteration(item)

    def run(self, on_iteration: Callable[[Iteration], None] | None = None) -> list[Iteration]:
        """Steps in blocks of ``block_steps`` batches per command buffer, up to ``blocks_in_flight`` queued; the
        device is waited for only at the end of each iteration, where the loss scale changes. The first
        ``early_stats`` steps run one at a time, each followed by its loss statistics in ``early``; so do the
        ``timing_steps`` steps from ``timing_start``, timed by ``timer``. Neither changes what is trained. No block
        crosses a batch stage."""
        block = self.s.block_steps
        while self.step < self.s.steps:
            start, first, end = time.perf_counter(), self.step, self.iteration_end()
            in_flight: list[int] = []
            while self.step < end:
                if self.step < self.s.early_stats:
                    self.fence.wait(self.submit(1))
                    self.early.append(self.loss.read_stats())
                    continue
                if self.timer is not None and 0 <= self.step - self.s.timing_start < self.s.timing_steps:
                    self.fence.wait(self.submit(1, timed=True))
                    self.timer.finish_step()
                    continue
                stop = min(end, self.next_boundary(self.step))
                if self.timer is not None and self.step < self.s.timing_start:
                    stop = min(stop, self.s.timing_start)
                if len(in_flight) == self.s.blocks_in_flight:
                    self.fence.wait(in_flight.pop(0))
                in_flight.append(self.submit(min(block, stop - self.step)))
            self.fence.wait(self.fence_value)
            self.finish_iteration(start, end - first, on_iteration)
        return self.history

    def latents(self) -> list[np.ndarray]:
        """Quantized latents per neural mip, FP16 of shape (features, height, width)."""
        values = self.buffers['latents_q'].to_numpy().view(F32)
        out, start = [], 0
        for w, h in self.grid_shapes:
            n = self.num_features * w * h
            out.append(values[start:start + n].reshape(self.num_features, h, w).astype(np.float16))
            start += n
        return out

    def weight_sets(self) -> tuple[list[Layer], list[Layer]]:
        """FP16 weights the SDK quantizes at the end: the FP8 half, then the Int8 half."""
        values = self.buffers['weights_q'].to_numpy().view(F32)
        return unflatten_layers(values[:NUM_PARAMS]), unflatten_layers(values[NUM_PARAMS:])
