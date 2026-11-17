#[compute]

#version 450

#VERSION_DEFINES

// NPE: GPU LOD split for an instance list. Frustum-tests each instance, picks its level of detail from the
// projected bounding-sphere radius (pixels) with hysteresis against the instance's previous level, appends it
// to that level's compacted transform buffer and counts it in that level's indirect draw command.
// Level 0 is the finest mesh. Up to 4 levels. Unused level bindings point at level 0 and are never written.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Src {
	float data[];
}
src;
layout(set = 0, binding = 1, std430) restrict writeonly buffer Dst0 {
	float data[];
}
dst0;
layout(set = 0, binding = 2, std430) restrict writeonly buffer Dst1 {
	float data[];
}
dst1;
layout(set = 0, binding = 3, std430) restrict writeonly buffer Dst2 {
	float data[];
}
dst2;
layout(set = 0, binding = 4, std430) restrict writeonly buffer Dst3 {
	float data[];
}
dst3;
layout(set = 0, binding = 5, std430) restrict buffer Cmd0 {
	uint data[];
}
cmd0;
layout(set = 0, binding = 6, std430) restrict buffer Cmd1 {
	uint data[];
}
cmd1;
layout(set = 0, binding = 7, std430) restrict buffer Cmd2 {
	uint data[];
}
cmd2;
layout(set = 0, binding = 8, std430) restrict buffer Cmd3 {
	uint data[];
}
cmd3;
// [0, count): level of each instance at the last update (0 = finest, unset = 0).
// [count]: level transitions this frame. [count + 1 + l]: instances at level l this frame (reset by the CPU).
layout(set = 0, binding = 9, std430) restrict buffer State {
	uint data[];
}
state;
layout(set = 0, binding = 10, std430) restrict readonly buffer LodParams {
	vec4 cam_pos; // xyz camera origin, world space
	vec4 cam_fwd; // xyz camera forward, unit length
	vec4 thresholds; // xyz: boundary in pixels between level 0|1, 1|2, 2|3 (decreasing); w: hysteresis fraction
	vec4 misc; // x: pixel scale (0.5 * viewport height * proj[1][1]); y: 1 if orthographic; z: level count
}
lp;

layout(push_constant, std430) uniform Params {
	vec4 planes[6]; // xyz = normal (outward), w = d ; outside if dot(n, p) - d > r
	vec3 center; // mesh AABB centre, local space
	float radius; // mesh AABB bounding-sphere radius, local space
	uint stride; // floats per instance
	uint count;
	uint aux; // pass 1+l: surface count of level l
	uint pass_index; // 0: split; 1+l: copy the instance count of level l into every surface command
}
params;

float npe_threshold(uint j) {
	return j == 0u ? lp.thresholds.x : (j == 1u ? lp.thresholds.y : lp.thresholds.z);
}

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (params.pass_index != 0u) {
		uint l = params.pass_index - 1u;
		if (i < params.aux) {
			if (l == 0u) {
				cmd0.data[i * 5u + 1u] = cmd0.data[1];
			} else if (l == 1u) {
				cmd1.data[i * 5u + 1u] = cmd1.data[1];
			} else if (l == 2u) {
				cmd2.data[i * 5u + 1u] = cmd2.data[1];
			} else {
				cmd3.data[i * 5u + 1u] = cmd3.data[1];
			}
		}
		return;
	}
	if (i >= params.count) {
		return;
	}
	uint o = i * params.stride;
	vec4 r0 = vec4(src.data[o + 0u], src.data[o + 1u], src.data[o + 2u], src.data[o + 3u]);
	vec4 r1 = vec4(src.data[o + 4u], src.data[o + 5u], src.data[o + 6u], src.data[o + 7u]);
	vec4 r2 = vec4(src.data[o + 8u], src.data[o + 9u], src.data[o + 10u], src.data[o + 11u]);
	vec3 c = vec3(dot(r0.xyz, params.center) + r0.w, dot(r1.xyz, params.center) + r1.w, dot(r2.xyz, params.center) + r2.w);
	float s = sqrt(max(max(dot(vec3(r0.x, r1.x, r2.x), vec3(r0.x, r1.x, r2.x)), dot(vec3(r0.y, r1.y, r2.y), vec3(r0.y, r1.y, r2.y))), dot(vec3(r0.z, r1.z, r2.z), vec3(r0.z, r1.z, r2.z))));
	float rad = params.radius * s;
	for (int p = 0; p < 6; p++) {
		if (dot(params.planes[p].xyz, c) - params.planes[p].w > rad) {
			return;
		}
	}

	// Projected radius in pixels. Orthographic: no depth division.
	float depth = lp.misc.y > 0.5 ? 1.0 : max(dot(c - lp.cam_pos.xyz, lp.cam_fwd.xyz), 1e-4);
	float r_px = rad * lp.misc.x / depth;

	uint nl = uint(lp.misc.z);
	uint prev = min(state.data[i], nl - 1u);
	uint p = prev;
	float h = lp.thresholds.w;
	// Finer: step to level p-1 only when the radius is clearly above the boundary (boundary * (1 + h)).
	for (int it = 0; it < 3; it++) {
		if (p > 0u && r_px >= npe_threshold(p - 1u) * (1.0 + h)) {
			p--;
		}
	}
	// Coarser: step to level p+1 only when the radius is clearly below the boundary (boundary * (1 - h)).
	for (int it = 0; it < 3; it++) {
		if (p + 1u < nl && r_px < npe_threshold(p) * (1.0 - h)) {
			p++;
		}
	}

	state.data[i] = p;
	if (p != prev) {
		atomicAdd(state.data[params.count], 1u);
	}
	atomicAdd(state.data[params.count + 1u + p], 1u);

	if (p == 0u) {
		uint slot = atomicAdd(cmd0.data[1], 1u);
		uint d = slot * params.stride;
		for (uint k = 0u; k < params.stride; k++) {
			dst0.data[d + k] = src.data[o + k];
		}
	} else if (p == 1u) {
		uint slot = atomicAdd(cmd1.data[1], 1u);
		uint d = slot * params.stride;
		for (uint k = 0u; k < params.stride; k++) {
			dst1.data[d + k] = src.data[o + k];
		}
	} else if (p == 2u) {
		uint slot = atomicAdd(cmd2.data[1], 1u);
		uint d = slot * params.stride;
		for (uint k = 0u; k < params.stride; k++) {
			dst2.data[d + k] = src.data[o + k];
		}
	} else {
		uint slot = atomicAdd(cmd3.data[1], 1u);
		uint d = slot * params.stride;
		for (uint k = 0u; k < params.stride; k++) {
			dst3.data[d + k] = src.data[o + k];
		}
	}
}
