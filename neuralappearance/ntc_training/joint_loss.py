# SPDX-License-Identifier: Apache-2.0

"""Joint loss of the NTC trainer (``ntc_joint.slang``).

``L = L_bsdf(D(z_N)) + L_bsdf(D(z_E)) + link_weight * link(z_N, z_E)`` per batch texel. ``z_N`` is the NTC latent at
the texel center, ``z_E`` the RTNAM encoder's latent from the material parameters there, D the RTNAM BSDF decoder.
The link is the mean over channels of ``(z_N - z_E)^2 / v``, ``v`` the per-channel sample variance of ``z_E`` over
the previous step's batch, floored at 1e-4, 1 at the first step; ``z_E`` is a constant in the link, which trains
the NTC grids and decode network toward it and gives the encoder no gradient. The first ``warmup`` steps train
``L_bsdf(D(z_E))`` alone, so the NTC grids and decode network get no gradient; ``texel_loss`` still holds
``L_N + link_weight * link``, which sets the NTC loss scale. Texel runs follow the RTNAM training level pdf.
Samples: directions as the dense data generator, the reference BSDF prefiltered for the level (one evaluation at
mip 0), encoder inputs at the texel center and level, no color augmentation.

E and D are an RTNAM model of one instance built from ``config`` (its seeds), with the parameters of the
checkpoint ``start`` (``model.json``) when given, trained by the RTNAM deterministic Adam stack with its loss scale
and cosine schedule over the run's steps, one update after each NTC update. The
backward pass is seeded with that loss scale over the batch; the gradient with respect to ``z_N`` is rescaled to the
NTC loss scale before the NTC backward.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import slangpy as spy

from ntc_training.ntc_forward import ColorMip, create_buffer
from ntc_training.trainer import rtnam_cdf

MODULE = Path(__file__).with_name('ntc_joint.slang')
TARGET_MODULE = 'ntc_training/ntc_joint_target.slang'
NUM_LATENTS = 8
TERMS = ('l_n', 'l_e', 'link')
F32 = np.float32


def joint_config(config: dict, batch: int) -> dict:
    """The RTNAM config as joint training runs it: one instance, one batch size, no color augmentation."""
    config = copy.deepcopy(config)
    config['training']['instance_schedule'] = [1]
    config['data_generation']['batch_size_schedule'] = [batch]
    config['data_generation']['color_augmentation']['enabled'] = False
    if not config['training'].get('deterministic', False):
        raise ValueError('joint training needs the deterministic RTNAM optimizer')
    return config


def load_encoder_decoder(model: Any, model_json: Path) -> None:
    """E and D parameters of a one-instance RTNAM checkpoint into the one-instance ``model``."""
    checkpoint = json.loads(Path(model_json).read_text(encoding='utf-8'))
    for name in ('encoder', 'decoder'):
        (instance,) = getattr(model, name).instances
        entry = checkpoint[name]
        if entry.get('_type_name') != instance.type_name:
            raise ValueError(f'{model_json}: {name} type {entry.get("_type_name")}, expected {instance.type_name}')
        instance.load_checkpoint_params(entry['_params'])


class JointSamples:
    """Samples at given batch texels, drawn with the data generator seed of ``config`` (a ``joint_config``)."""

    def __init__(self, device: spy.Device, config: dict, reference_materials: Any, batch: int):
        from datagen import FalcorBsdfDataGenerator

        (self.material,) = reference_materials
        if list(self.material.udims) != [1001]:
            raise ValueError(f'one material tile 1001 expected, found UDIMs {self.material.udims}')
        self.device = device
        self.generator = FalcorBsdfDataGenerator(device, config, reference_materials, 'BsdfEncoding')
        self.num_encoder_inputs = self.generator.num_encoder_inputs
        self.datagen_config = self.generator.datagen_config.copy()
        self.resize(batch)
        self.texture_resolution = spy.Tensor.from_numpy(
            device, np.array([self.material.texture_resolution], np.int32))
        self.module = spy.Module.load_from_file(device, str(MODULE))
        n = self.num_encoder_inputs
        self.sample_kernel = self.module[f'ntc_joint_samples<{n}>']
        self.target_kernel = (
            reference_materials.load_scene_module(device, TARGET_MODULE)[f'ntc_joint_target<{n}>'].as_func()
            .type_conformances(reference_materials.conformances)
            .write(reference_materials.bind_scene)
            .map(texture_resolution=(0,), sg=(0, 1), sample=(0, 1)))

    def resize(self, batch: int) -> None:
        """Sample tensor and sample generator for ``batch`` samples; the generator draws new seeds from its stream."""
        self.generator.sample_generator.reshape((1, batch))
        self.tensor = spy.Tensor.empty(self.device, shape=(1, batch), dtype=self.generator.training_sample_type)

    def fill(self, texels: spy.Buffer, width: int, height: int, dispatch: Callable) -> None:
        """Directions, the target prefiltered for the level (one evaluation at mip 0) and encoder inputs."""
        sg = self.generator.sample_generator
        dispatch(self.sample_kernel, texels, width, height, self.datagen_config, self.material.id,
                 self.material.backend_id, spy.call_id(), sg, self.tensor)
        dispatch(self.generator.fill_importance_sampled_wo_kernel, config=self.datagen_config,
                 texture_resolution=self.texture_resolution, sg=sg, sample=self.tensor)
        dispatch(self.target_kernel, config=self.datagen_config, texture_resolution=self.texture_resolution, sg=sg,
                 sample=self.tensor)
        dispatch(self.generator.fill_encoder_inputs_kernel, config=self.datagen_config, sg=sg, sample=self.tensor)


class JointLoss:
    loss_divisor = 1

    def __init__(self, device: spy.Device, config: dict, reference_materials: Any, batch: int, steps: int,
                 link_weight: float, warmup: int = 0, chunk: int = 256, network_dtype: str = 'half',
                 start: Path | None = None):
        """``batch``: the largest batch of the run, which sizes the buffers. ``network_dtype`` of E and D: ``half``
        (CoopVec, training) or ``float`` (gradient checks)."""
        import neuralnetworks as nn
        from model import NeuralModel
        from training import LossFunction, TrainingTargets
        from training.lr_schedulers import CosineAnnealingLRScheduler

        if batch % chunk:
            raise ValueError('batch must be a multiple of the chunk')
        if not 0 <= warmup <= steps:
            raise ValueError(f'warmup {warmup} outside 0 to {steps} steps')
        self.config = joint_config(config, batch)
        self.samples = JointSamples(device, self.config, reference_materials, batch)
        self.device = device
        self.capacity = batch
        self.batch = batch
        self.stats_batch = batch
        self.link_weight = float(link_weight)
        self.warmup = warmup

        self.rtnam_module = spy.Module.load_from_file(device, 'training/train.slang')
        self.model = NeuralModel(self.rtnam_module, self.config, reference_materials, getattr(nn.Real, network_dtype))
        if start is not None:
            load_encoder_decoder(self.model, start)
        self.model.start_training(self.model.encoder)
        self.model.start_training(self.model.decoder)
        optimizer = self.config['training']['optimizer']
        self.learning_rate = optimizer['learning_rate']
        self.gradient_scale = optimizer['gradient_scale']
        self.lr_scheduler = CosineAnnealingLRScheduler(1.0, min(1.0, optimizer['cosine_annealing_scale']), steps)
        self.adam = nn.RegularizedAdamOptimizer(
            self.learning_rate * self.lr_scheduler.get_scale(0),
            invalid_gradient_counter=nn.RegularizedAdamOptimizer.create_invalid_gradient_counter(device),
            **optimizer['hyperparams'],
        )
        self.optimizer = nn.DeterministicOptimizer(nn.FullPrecisionOptimizer(self.adam, self.gradient_scale), 1)
        self.optimizer.initialize(self.rtnam_module, self.model.active_training_models())
        self.optimizer.set_batch_size(batch)
        self.model.write_to_buffer()

        self.loss_function = LossFunction(self.config['training']['loss_function'], TrainingTargets('bsdf'))
        self.module = self.samples.module
        self.train_kernel = self.module.ntc_train_texel_joint.as_func().map(encoder=(0,), decoder=(0,),
                                                                             sample=(0, 1))
        self.buffers = {
            'z_n': create_buffer(device, np.zeros(batch * NUM_LATENTS, F32)),
            'z_e': create_buffer(device, np.zeros(batch * NUM_LATENTS, F32)),
            'terms': create_buffer(device, np.zeros(batch * len(TERMS), F32)),
            'moments': create_buffer(device, np.zeros(batch // chunk * NUM_LATENTS * 2, F32)),
            'variance': create_buffer(device, np.ones(NUM_LATENTS, F32)),
        }
        self.state = {**self.buffers, 'weights': spy.float3(1, 1, self.link_weight), 'warmup': 0,
                      'decoder_scale': float(F32(self.gradient_scale) / F32(batch)), 'batch': batch, 'chunk': chunk}
        self.readback = {
            name: device.create_buffer(size=self.buffers[name].size, usage=spy.BufferUsage.copy_destination,
                                       memory_type=spy.MemoryType.read_back)
            for name in ('z_n', 'z_e', 'terms', 'variance')}
        self.iteration = 0
        self.width = self.height = 0

    def cdf(self, color_mips: Sequence[ColorMip]) -> list[float]:
        self.width, self.height = color_mips[0][:2]
        return rtnam_cdf(len(color_mips))

    def train(self, network: dict, state: dict, loss_params: dict, step: int, dispatch: Callable) -> None:
        self.samples.fill(state['texels'], self.width, self.height, dispatch)
        dispatch(self.train_kernel, net=network, st=state, lp=loss_params, encoder=self.model.encoder_buffer,
                 decoder=self.model.decoder_buffer, sample=self.samples.tensor, loss_function=self.loss_function,
                 js={**self.state, 'warmup': int(step < self.warmup)}, call_id=spy.call_id())
        dispatch(self.module.ntc_joint_moments, self.state, spy.grid((self.batch // self.state['chunk'], NUM_LATENTS)))
        dispatch(self.module.ntc_joint_variance, self.state, spy.grid((NUM_LATENTS,)))

    def resize(self, batch: int) -> None:
        if batch % self.state['chunk'] or not 0 < batch <= self.capacity:
            raise ValueError(f'batch {batch}: a multiple of the chunk up to {self.capacity} expected')
        self.batch = batch
        self.samples.resize(batch)
        self.state['batch'] = batch
        self.state['decoder_scale'] = float(F32(self.gradient_scale) / F32(batch))
        self.optimizer.set_batch_size(batch)
        self.model.write_to_buffer()

    def update(self, encoder: spy.CommandEncoder, step: int, dispatch: Callable) -> None:
        self.optimizer.step(encoder)
        encoder.global_barrier()
        self.iteration = step + 1
        self.adam.learning_rate = self.learning_rate * self.lr_scheduler.get_scale(self.iteration)

    def record_stats(self, encoder: spy.CommandEncoder) -> None:
        sizes = {'z_n': NUM_LATENTS, 'z_e': NUM_LATENTS, 'terms': len(TERMS)}
        for name, buffer in self.readback.items():
            size = self.batch * sizes[name] * 4 if name in sizes else buffer.size
            encoder.copy_buffer(buffer, 0, self.buffers[name], 0, size)
        self.stats_batch = self.batch

    def read_stats(self) -> dict:
        """Batch means of the terms; per channel mean, std, min and max of z_N and z_E; the variance of this z_E,
        used by the next step."""
        values = {name: buffer.to_numpy().view(F32) for name, buffer in self.readback.items()}
        b = self.stats_batch
        terms = values['terms'][:b * len(TERMS)].reshape(-1, len(TERMS)).astype(np.float64)
        stats = {name: float(terms[:, i].mean()) for i, name in enumerate(TERMS)}
        for name in ('z_n', 'z_e'):
            z = values[name][:b * NUM_LATENTS].reshape(-1, NUM_LATENTS).astype(np.float64)
            stats[name] = {'mean': z.mean(0).tolist(), 'std': z.std(0, ddof=1).tolist(), 'min': z.min(0).tolist(),
                           'max': z.max(0).tolist()}
        stats['variance'] = values['variance'].astype(np.float64).tolist()
        return stats

    def invalid_gradients(self) -> tuple[int, bool]:
        return self.adam.read_invalid_gradients()
