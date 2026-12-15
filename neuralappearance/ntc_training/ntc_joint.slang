// SPDX-License-Identifier: Apache-2.0

// Joint training of the NTC grids and decode network with the RTNAM encoder and
// BSDF decoder. Per batch texel: the NTC latent z_N at the texel center, the
// encoder latent z_E from the material parameters there, the BSDF loss of the
// decoder on both and the link between them, all in one backward pass. The
// link holds z_E constant: it trains the NTC side only. The
// gradient with respect to z_N reaches the NTC outputs as the SDK's L2 gradient
// does, without the channel mapping scale.
import slangpy;
__exported import ntc_training.ntc_train;
__exported import neural_networks;
__exported import datagen.data_generator;
__exported import model.neural_material_model;

static const float JointVarianceFloor = 1e-4;

struct NtcJointState
{
    RWStructuredBuffer<float> z_n;      // per texel, NtcLatents channels
    RWStructuredBuffer<float> z_e;
    RWStructuredBuffer<float> terms;    // per texel: L_N, L_E, link
    RWStructuredBuffer<float> moments;  // per chunk and channel: sum and sum of squares of z_E
    RWStructuredBuffer<float> variance; // per channel, of the previous step's z_E
    float3 weights;                     // of L_N, L_E and the link: (1, 1, link weight) in training
    int warmup;                         // nonzero: L_E alone is trained; texel_loss keeps the weighted NTC terms
    float decoder_scale;                // E and D loss scale over the batch, seeds the backward pass
    int batch;
    int chunk;
}

// One sample per batch texel: color mip and texel center from the NTC sampling
// (``ntc_sample``, mip 0 of ``width`` x ``height``), directions as the dense data
// generator. ``wo`` stays zero when the strategy leaves it to importance sampling
// (``fill_importance_sampled_wo``).
void ntc_joint_samples<int NumEncoderInputs>(
    RWStructuredBuffer<int4> texels,
    int width,
    int height,
    DataGenerator::Config config,
    int material_id,
    int material_backend_id,
    int2 call_id,
    inout UniformSampleGenerator sg,
    out TrainingSample<3, NumEncoderInputs> sample)
{
    let texel = texels[call_id.x];
    let size = int2(max(width >> texel.x, 1), max(height >> texel.x, 1));
    sample.material_id = material_id;
    sample.material_backend_id = material_backend_id;
    sample.mip_level = texel.x;
    sample.uv = (float2(texel.y, texel.z) + 0.5) / float2(size);
    sample.target = {};
    sample.encoder_inputs = {};
    bool sampled_wo;
    sample.valid = DataGenerator::sample_directions(config, sg, sample.wi, sample.wo, sampled_wo);
    if (!sampled_wo)
        sample.wo = float3(0.f);
}

[BackwardDifferentiable]
float bsdf_term<BsdfDecoder : IBsdfDecoder<NtcLatents>, LossFunction : ILossFunction<3>, int NumEncoderInputs>(
    BsdfDecoder decoder,
    float latents[NtcLatents],
    no_diff TrainingSample<3, NumEncoderInputs> sample,
    no_diff LossFunction loss_function)
{
    float prediction[3] = decoder.forward({ sample.material_id, sample.mip_level, latents, sample.wi, sample.wo });
    return loss_function.eval(prediction, sample.target) * (sample.valid ? 1.f : 0.f);
}

[BackwardDifferentiable]
float joint_loss<
    int NumEncoderInputs,
    Encoder : IEncoder<NumEncoderInputs, NtcLatents>,
    BsdfDecoder : IBsdfDecoder<NtcLatents>,
    LossFunction : ILossFunction<3>
>(
    Encoder encoder,
    BsdfDecoder decoder,
    float z_n[NtcLatents],
    no_diff TrainingSample<3, NumEncoderInputs> sample,
    no_diff LossFunction loss_function,
    no_diff NtcJointState js,
    no_diff int t)
{
    float z_e[NtcLatents] = encoder.forward({ sample.material_id, sample.encoder_inputs });
    let w = js.warmup != 0 ? float3(0.f, 1.f, 0.f) : js.weights;
    // Skipped at weight zero, so no 0 * inf reaches D's gradient where D(z_N) overflows FP16.
    float l_n = 0.f;
    if (w.x != 0.f)
        l_n = bsdf_term(decoder, z_n, sample, loss_function);
    let l_e = bsdf_term(decoder, z_e, sample, loss_function);
    float link = 0;
    [ForceUnroll]
    for (int c = 0; c < NtcLatents; ++c)
    {
        let d = z_n[c] - detach(z_e[c]);
        link += d * d / js.variance[c];
        js.z_e[t * NtcLatents + c] = detach(z_e[c]);
    }
    link *= 1.f / float(NtcLatents);
    js.terms[t * 3] = detach(l_n);
    js.terms[t * 3 + 1] = detach(l_e);
    js.terms[t * 3 + 2] = detach(link);
    return w.x * l_n + w.y * l_e + w.z * link;
}

// Forward and backward of batch texel ``call_id.x``: E and D gradients into the
// RTNAM gradient slices, the z_N gradient into the NTC backward. ``texel_loss``
// holds the NTC-branch terms, which set the NTC loss scale.
void ntc_train_texel_joint<
    int NumEncoderInputs,
    Encoder : IEncoder<NumEncoderInputs, NtcLatents>,
    BsdfDecoder : IBsdfDecoder<NtcLatents>,
    LossFunction : ILossFunction<3>
>(
    NtcNetwork net,
    NtcTrainState st,
    NtcLossParams lp,
    Encoder encoder,
    BsdfDecoder decoder,
    TrainingSample<3, NumEncoderInputs> sample,
    LossFunction loss_function,
    NtcJointState js,
    int2 call_id)
{
    let t = call_id.x;
    NeuralConfig::set_batch_index(t);
    let f = forward_texel(net, st, t);

    float z_n[NtcLatents];
    for (int c = 0; c < NtcLatents; ++c)
    {
        z_n[c] = linear_latent(net, float(f.y3[c]), c);
        js.z_n[t * NtcLatents + c] = z_n[c];
    }
    var pair = diffPair(z_n);
    bwd_diff(joint_loss<NumEncoderInputs, Encoder, BsdfDecoder, LossFunction>)(
        encoder, decoder, pair, sample, loss_function, js, t, js.decoder_scale);
    if (js.warmup != 0 || js.weights.x == 0.f)
        js.terms[t * 3] = bsdf_term(decoder, z_n, sample, loss_function);
    st.texel_loss[t] = js.weights.x * js.terms[t * 3] + js.weights.z * js.terms[t * 3 + 2];

    float g[NtcOutputs] = {};
    let to_ntc = lp.gradient_scale / js.decoder_scale;
    for (int c = 0; c < NtcLatents; ++c)
        g[c] = pair.d[c] * to_ntc;
    backward_texel(net, st, lp, t, f, g);
}

// Sum and sum of squares of z_E channel ``id.x`` over batch chunk ``id.y``, in texel order. Dispatched on
// ``spy.grid((batch / chunk, NtcLatents))``.
void ntc_joint_moments(NtcJointState js, int2 id)
{
    let c = id.x;
    let chunk = id.y;
    float s = 0;
    float q = 0;
    for (int t = chunk * js.chunk; t < (chunk + 1) * js.chunk; ++t)
    {
        let z = js.z_e[t * NtcLatents + c];
        s += z;
        q += z * z;
    }
    js.moments[(chunk * NtcLatents + c) * 2] = s;
    js.moments[(chunk * NtcLatents + c) * 2 + 1] = q;
}

// Sample variance of z_E channel ``c`` over the batch, chunk sums in order, floored.
void ntc_joint_variance(NtcJointState js, int c)
{
    float s = 0;
    float q = 0;
    for (int chunk = 0; chunk < js.batch / js.chunk; ++chunk)
    {
        s += js.moments[(chunk * NtcLatents + c) * 2];
        q += js.moments[(chunk * NtcLatents + c) * 2 + 1];
    }
    let n = float(js.batch);
    js.variance[c] = max((q - s * (s / n)) / (n - 1), JointVarianceFloor);
}

// The joint loss terms of batch texel ``call_id.x`` at the z_N held in ``js.z_n`` into ``js.terms``, the gradient
// with respect to z_N into ``grad_z_n`` and with respect to E and D into the RTNAM gradient slices, for gradient
// checks. ``scale`` seeds the backward pass.
void ntc_joint_loss_gradient<
    int NumEncoderInputs,
    Encoder : IEncoder<NumEncoderInputs, NtcLatents>,
    BsdfDecoder : IBsdfDecoder<NtcLatents>,
    LossFunction : ILossFunction<3>
>(
    Encoder encoder,
    BsdfDecoder decoder,
    TrainingSample<3, NumEncoderInputs> sample,
    LossFunction loss_function,
    NtcJointState js,
    float scale,
    RWStructuredBuffer<float> grad_z_n,
    int2 call_id)
{
    let t = call_id.x;
    NeuralConfig::set_batch_index(t);
    float z_n[NtcLatents];
    for (int c = 0; c < NtcLatents; ++c)
        z_n[c] = js.z_n[t * NtcLatents + c];
    var pair = diffPair(z_n);
    bwd_diff(joint_loss<NumEncoderInputs, Encoder, BsdfDecoder, LossFunction>)(
        encoder, decoder, pair, sample, loss_function, js, t, scale);
    for (int c = 0; c < NtcLatents; ++c)
        grad_z_n[t * NtcLatents + c] = pair.d[c];
}

// BSDF loss of the decoder at given latents, for the fixed-sample evaluation.
float ntc_joint_bsdf_loss<
    int NumEncoderInputs,
    BsdfDecoder : IBsdfDecoder<NtcLatents>,
    LossFunction : ILossFunction<3>
>(
    BsdfDecoder decoder,
    float latents[NtcLatents],
    TrainingSample<3, NumEncoderInputs> sample,
    LossFunction loss_function)
{
    return bsdf_term(decoder, latents, sample, loss_function);
}

void ntc_joint_sample_fields<int NumEncoderInputs>(TrainingSample<3, NumEncoderInputs> sample,
                                                   out float4 uv_mip_valid, out float3 wi, out float3 wo,
                                                   out float3 target)
{
    uv_mip_valid = float4(sample.uv, float(sample.mip_level), sample.valid ? 1.f : 0.f);
    wi = sample.wi;
    wo = sample.wo;
    target = float3(sample.target[0], sample.target[1], sample.target[2]);
}
