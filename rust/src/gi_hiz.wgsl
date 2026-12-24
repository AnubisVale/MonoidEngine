// v11 Hi-Z Min-Depth Pyramid (R32Float, textureLoad only — no FLOAT32_FILTERABLE needed).
@group(0) @binding(0) var t_depth: texture_depth_2d;
@group(0) @binding(1) var out_mip0: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_mip0);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let d = textureLoad(t_depth, vec2<i32>(gid.xy), 0);
    textureStore(out_mip0, vec2<i32>(gid.xy), vec4<f32>(d, 0.0, 0.0, 0.0));
}

@group(0) @binding(0) var t_src_mip: texture_2d<f32>;
@group(0) @binding(1) var out_dst_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(out_dst_mip);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) { return; }
    let src_dims = vec2<i32>(textureDimensions(t_src_mip, 0));
    let p = vec2<i32>(gid.xy) * 2;
    let p00 = min(p + vec2<i32>(0, 0), src_dims - vec2<i32>(1));
    let p10 = min(p + vec2<i32>(1, 0), src_dims - vec2<i32>(1));
    let p01 = min(p + vec2<i32>(0, 1), src_dims - vec2<i32>(1));
    let p11 = min(p + vec2<i32>(1, 1), src_dims - vec2<i32>(1));
    var d = min(
        min(textureLoad(t_src_mip, p00, 0).r, textureLoad(t_src_mip, p10, 0).r),
        min(textureLoad(t_src_mip, p01, 0).r, textureLoad(t_src_mip, p11, 0).r)
    );
    // Conservative extra border tap when source dimension is odd
    if ((src_dims.x & 1) == 1 && i32(gid.x) == i32(dst_dims.x) - 1) {
        let px0 = min(p + vec2<i32>(2, 0), src_dims - vec2<i32>(1));
        let px1 = min(p + vec2<i32>(2, 1), src_dims - vec2<i32>(1));
        d = min(d, min(textureLoad(t_src_mip, px0, 0).r, textureLoad(t_src_mip, px1, 0).r));
    }
    if ((src_dims.y & 1) == 1 && i32(gid.y) == i32(dst_dims.y) - 1) {
        let py0 = min(p + vec2<i32>(0, 2), src_dims - vec2<i32>(1));
        let py1 = min(p + vec2<i32>(1, 2), src_dims - vec2<i32>(1));
        d = min(d, min(textureLoad(t_src_mip, py0, 0).r, textureLoad(t_src_mip, py1, 0).r));
    }
    textureStore(out_dst_mip, vec2<i32>(gid.xy), vec4<f32>(d, 0.0, 0.0, 0.0));
}
