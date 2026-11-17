#[compute]

#version 450

#VERSION_DEFINES

// NPE: GPU frustum culling + compaction for indirect MultiMeshes (3D transform, optional colour/custom data).
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer Src {
	float data[];
}
src;
layout(set = 0, binding = 1, std430) restrict writeonly buffer Dst {
	float data[];
}
dst;
layout(set = 0, binding = 2, std430) restrict buffer Cmd {
	uint data[];
}
cmd;

#ifdef NPE_HIZ
// Hi-Z variant: previous frame's depth pyramid (reverse-Z, level 0 = depth, each level = min of children).
layout(set = 0, binding = 3) uniform sampler2D hiz;
layout(set = 0, binding = 4, std430) restrict readonly buffer HizParams {
	mat4 prev_view; // world -> previous camera view
	mat4 prev_proj; // previous camera projection, including the depth correction used for rendering
	vec2 size; // level 0 size in texels
	uint mip_count;
	float margin; // world units added to the sphere radius (allowance for camera parallax since the pyramid was built)
}
hiz_params;
#endif

layout(push_constant, std430) uniform Params {
	vec4 planes[6]; // xyz = normal (outward), w = d ; outside if dot(n, p) - d > r
	vec3 center; // mesh AABB centre, local space
	float radius; // mesh AABB bounding-sphere radius, local space
	uint stride; // floats per instance
	uint count;
	uint aux; // pass 0: float bits of min-size factor k (cull if radius < k * view depth); pass 1: surface count
	uint pass_index;
}
params;

#ifdef NPE_KEEP
// Keep-alive state, one buffer per multimesh (NPE_KEEP variants only). data[0] = frame id of this frame
// (written by the CPU before the dispatch), data[1] = keep frames N, data[4 + i] = frame id of the last frame
// in which instance i passed the Hi-Z test (0 = never). Stamps are only refreshed by a real Hi-Z pass.
layout(set = 0, binding = 5, std430) restrict buffer Keep {
	uint data[];
}
keep;
#endif

#if defined(NPE_REJECT) || defined(NPE_PHASE2)
// Two-phase Hi-Z rejected list. data[0] = entry count, data[1 + j] = instance index. Phase 1 (NPE_REJECT) appends
// the instances that Hi-Z rejected (after frustum and size passed); phase 2 (NPE_PHASE2) reads them back and tests
// them against the pyramid built from this frame's depth.
layout(set = 0, binding = 6, std430) restrict buffer Rej {
	uint data[];
}
rej;
#endif

#ifdef NPE_HIZ
// True if the bounding sphere is fully behind the previous frame's depth in its projected footprint.
// The sphere is projected with the previous camera, so the test is in the same space as the pyramid.
// Conservative: any uncertainty (sphere touching the near plane, footprint outside the previous frame) returns false.
bool npe_hiz_occluded(vec3 cw, float rad) {
	float r = rad + hiz_params.margin;
	vec3 cv = (hiz_params.prev_view * vec4(cw, 1.0)).xyz;
	float zn = cv.z + r; // nearest point of the sphere along -z (camera looks down -z)
	if (zn >= -0.001) {
		return false;
	}
	vec2 mn = vec2(1e30);
	vec2 mx = vec2(-1e30);
	for (int k = 0; k < 8; k++) {
		vec3 sg = vec3((k & 1) != 0 ? 1.0 : -1.0, (k & 2) != 0 ? 1.0 : -1.0, (k & 4) != 0 ? 1.0 : -1.0);
		vec4 clip = hiz_params.prev_proj * vec4(cv + r * sg, 1.0); // all corners are in front since zn < 0
		vec2 ndc = clip.xy / clip.w;
		mn = min(mn, ndc);
		mx = max(mx, ndc);
	}
	// Part of the sphere was outside the previous frame: the pyramid says nothing about it, so keep it.
	if (any(lessThan(mn, vec2(-1.0))) || any(greaterThan(mx, vec2(1.0)))) {
		return false;
	}
	ivec2 size = ivec2(hiz_params.size);
	// Footprint in level 0 texels, widened by one texel for TAA jitter and rounding.
	ivec2 t0 = clamp(ivec2(floor((mn * 0.5 + 0.5) * hiz_params.size)) - ivec2(1), ivec2(0), size - ivec2(1));
	ivec2 t1 = clamp(ivec2(floor((mx * 0.5 + 0.5) * hiz_params.size)) + ivec2(1), ivec2(0), size - ivec2(1));
	int lod = 0;
	int top = int(hiz_params.mip_count) - 1;
	while (lod < top && (((t1.x >> lod) - (t0.x >> lod)) > 1 || ((t1.y >> lod) - (t0.y >> lod)) > 1)) {
		lod++;
	}
	// Level sizes are floor(size >> lod) with a minimum of 1; the last texel of a level covers any tail.
	ivec2 lsz = max(size >> lod, ivec2(1));
	ivec2 a = min(t0 >> lod, lsz - ivec2(1));
	ivec2 b = min(t1 >> lod, lsz - ivec2(1));
	float far_occ = min(min(texelFetch(hiz, ivec2(a.x, a.y), lod).r, texelFetch(hiz, ivec2(b.x, a.y), lod).r), min(texelFetch(hiz, ivec2(a.x, b.y), lod).r, texelFetch(hiz, ivec2(b.x, b.y), lod).r));
	// Nearest sphere point in the previous projection. Reverse-Z: larger value = nearer.
	vec4 zc = hiz_params.prev_proj * vec4(0.0, 0.0, zn, 1.0);
	float raw_near = zc.z / zc.w;
	return raw_near < far_occ;
}
#endif

// World-space centre and radius of the instance whose transform starts at float offset o.
void npe_sphere(uint o, out vec3 c, out float rad) {
	vec4 r0 = vec4(src.data[o + 0u], src.data[o + 1u], src.data[o + 2u], src.data[o + 3u]);
	vec4 r1 = vec4(src.data[o + 4u], src.data[o + 5u], src.data[o + 6u], src.data[o + 7u]);
	vec4 r2 = vec4(src.data[o + 8u], src.data[o + 9u], src.data[o + 10u], src.data[o + 11u]);
	c = vec3(dot(r0.xyz, params.center) + r0.w, dot(r1.xyz, params.center) + r1.w, dot(r2.xyz, params.center) + r2.w);
	float s = sqrt(max(max(dot(vec3(r0.x, r1.x, r2.x), vec3(r0.x, r1.x, r2.x)), dot(vec3(r0.y, r1.y, r2.y), vec3(r0.y, r1.y, r2.y))), dot(vec3(r0.z, r1.z, r2.z), vec3(r0.z, r1.z, r2.z))));
	rad = params.radius * s;
}

void main() {
	uint i = gl_GlobalInvocationID.x;
	if (params.pass_index == 1u) {
		if (i < params.aux) {
			cmd.data[i * 5u + 1u] = cmd.data[1];
		}
		return;
	}
#ifdef NPE_PHASE2
	// Phase 2 of two-phase Hi-Z: the instances phase 1 rejected, tested against this frame's pyramid.
	// Frustum and size were already tested in phase 1, so only the Hi-Z test runs here.
	if (i >= rej.data[0]) {
		return;
	}
	uint inst = rej.data[1u + i];
	vec3 c2;
	float rad2;
	npe_sphere(inst * params.stride, c2, rad2);
	if (npe_hiz_occluded(c2, rad2)) {
		return;
	}
	uint slot2 = atomicAdd(cmd.data[1], 1u);
	uint d2 = slot2 * params.stride;
	uint o2 = inst * params.stride;
	for (uint k = 0u; k < params.stride; k++) {
		dst.data[d2 + k] = src.data[o2 + k];
	}
#else
	if (i >= params.count) {
		return;
	}
	uint o = i * params.stride;
	vec3 c;
	float rad;
	npe_sphere(o, c, rad);
	for (int p = 0; p < 6; p++) {
		if (dot(params.planes[p].xyz, c) - params.planes[p].w > rad) {
			return;
		}
	}
	float k = uintBitsToFloat(params.aux);
	if (k > 0.0 && rad < k * (params.planes[0].w - dot(params.planes[0].xyz, c))) {
		return; // too small on screen
	}
	bool hidden = false;
#ifdef NPE_HIZ
	hidden = npe_hiz_occluded(c, rad); // behind the previous frame's depth
#endif
#ifdef NPE_KEEP
	// Keep-alive: an instance that passed Hi-Z within the last keep frames is drawn even if Hi-Z now rejects it.
	// Its stamp is not refreshed by the keep-alive draw, so it expires keep frames after its last real pass.
	uint frame_id = keep.data[0];
	uint stamp = keep.data[4u + i];
	bool recent = stamp != 0u && (frame_id - stamp) <= keep.data[1];
	if (hidden) {
		if (!recent) {
			return;
		}
		hidden = false;
	} else {
		keep.data[4u + i] = frame_id;
	}
#endif
#ifdef NPE_REJECT
	// Two-phase phase 1: remember the instance so phase 2 can test it against this frame's depth.
	if (hidden) {
		uint j = atomicAdd(rej.data[0], 1u);
		rej.data[1u + j] = i;
		return;
	}
#endif
	if (hidden) {
		return;
	}
	uint slot = atomicAdd(cmd.data[1], 1u);
	uint d = slot * params.stride;
	for (uint k = 0u; k < params.stride; k++) {
		dst.data[d + k] = src.data[o + k];
	}
#endif
}
