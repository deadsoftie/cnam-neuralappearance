// SPDX-License-Identifier: Apache-2.0

// clang-format off
__exported import visualizer.visualizer_neural;
__exported import model.ntc_texture;

void plot_bsdf_ntc<BsdfDecoder : IBsdfDecoder<NtcNumLatents>>(
    NtcTexture latent_texture,
    BsdfDecoder decoder,
    int material_id,
    int mip_level,
    float2 selected_uv,
    float3 selected_wi,
    inout float4 color
)
{
    plot_bsdf_neural<NtcNumLatents, NtcTexture, BsdfDecoder>(
        latent_texture, decoder, material_id, mip_level, selected_uv, selected_wi, color);
}
