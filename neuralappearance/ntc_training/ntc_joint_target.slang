// SPDX-License-Identifier: Apache-2.0

// BSDF target of joint training: the dense data generator's prefiltered target,
// evaluated once at mip 0, where the prefilter width is zero and every
// prefilter sample lands on the same point.
__exported import datagen.falcor_bsdf_data_generator;

void ntc_joint_target<int NumEncoderInputs>(
    DataGenerator::Config config,
    int texture_resolution,
    inout UniformSampleGenerator sg,
    inout TrainingSample<3, NumEncoderInputs> sample)
{
    if (sample.mip_level == 0)
        DataGenerator::Bsdf::Falcor::fill_target_bsdf<NumEncoderInputs>(config, texture_resolution, sg, sample);
    else
        DataGenerator::Bsdf::Falcor::fill_target_bsdf_lod<NumEncoderInputs>(config, texture_resolution, sg, sample);
}
