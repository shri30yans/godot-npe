#[compute]

#version 450

#VERSION_DEFINES

// NPE: builds the depth pyramid used by the Hi-Z test in npe_mm_cull.glsl.
// Reverse-Z depth (1 = near, 0 = far), so each level keeps the MIN of its 2x2 children, which is the
// farthest occluder inside the texel footprint (the conservative value for occlusion tests).
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D src;
layout(r32f, set = 0, binding = 1) uniform restrict writeonly image2D dst;

layout(push_constant, std430) uniform Params {
	ivec2 dst_size;
	ivec2 src_size;
	uint copy_mode; // 1: copy one texel (depth -> level 0), 0: 2x2 min reduction
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (p.x >= params.dst_size.x || p.y >= params.dst_size.y) {
		return;
	}
	float v;
	if (params.copy_mode != 0u) {
		v = texelFetch(src, p, 0).r;
	} else {
		// Destination sizes are floor(src / 2), so the last destination texel also covers the odd
		// source texel. A 3x3 footprint from 2p keeps every source texel covered (conservative).
		ivec2 b = p * 2;
		ivec2 m = params.src_size - ivec2(1);
		v = 1e30;
		for (int y = 0; y < 3; y++) {
			for (int x = 0; x < 3; x++) {
				v = min(v, texelFetch(src, min(b + ivec2(x, y), m), 0).r);
			}
		}
	}
	imageStore(dst, p, vec4(v, 0.0, 0.0, 0.0));
}
