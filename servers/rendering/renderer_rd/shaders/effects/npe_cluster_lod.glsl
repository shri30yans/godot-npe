#[compute]

#version 450

#VERSION_DEFINES

// NPE: cluster-DAG LOD cut for one mesh instance. One thread per cluster: frustum test on the cluster's own
// bounding sphere, then the cut test (self error projects to <= tol, parent error projects to > tol). Selected
// clusters are compacted into the instance's index buffer; the reservation is an atomic add on the indexCount
// of the indirect draw command, so the draw only covers the selected triangles.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// Per cluster, 4 x vec4: own sphere (xyz, r), self sphere, parent sphere (both object space), then
// (self_error, parent_error, index offset as float bits, index count as float bits). Errors are object space.
layout(set = 0, binding = 0, std430) restrict readonly buffer Clu {
	vec4 d[];
}
clu;

layout(set = 0, binding = 1, std430) restrict readonly buffer Src {
	uint i[];
}
src;

layout(set = 0, binding = 2, std430) restrict writeonly buffer Dst {
	uint i[];
}
dst;

// Indirect indexed draw command: [0] indexCount (atomic reservation), [1] instanceCount (1), [2..4] zero.
layout(set = 0, binding = 3, std430) restrict buffer Cmd {
	uint v[];
}
cmd;

layout(set = 0, binding = 4, std140) uniform Params {
	mat4 model; // object -> world
	vec4 planes[6]; // Godot planes: xyz = normal (outward), w = d; outside if dot(n, p) - d > r
	vec4 cam; // xyz = camera position (world), w = pixel scale: pixels = error * w / distance
	vec4 p; // x = tol_px, y = max axis scale of model, z = cluster count
}
P;

void main() {
	uint c = gl_GlobalInvocationID.x;
	if (c >= uint(P.p.z)) {
		return;
	}
	vec4 own = clu.d[c * 4u + 0u];
	vec4 ss = clu.d[c * 4u + 1u];
	vec4 ps = clu.d[c * 4u + 2u];
	vec4 e = clu.d[c * 4u + 3u];
	float smax = P.p.y;

	vec3 ow = (P.model * vec4(own.xyz, 1.0)).xyz;
	float orad = own.w * smax;
	for (int k = 0; k < 6; k++) {
		if (dot(P.planes[k].xyz, ow) - P.planes[k].w > orad) {
			return;
		}
	}

	vec3 sc = (P.model * vec4(ss.xyz, 1.0)).xyz;
	vec3 pc = (P.model * vec4(ps.xyz, 1.0)).xyz;
	float ds = max(length(P.cam.xyz - sc) - ss.w * smax, 1e-3);
	float dp = max(length(P.cam.xyz - pc) - ps.w * smax, 1e-3);
	float pxs = e.x * smax * P.cam.w / ds;
	float pxp = e.y * smax * P.cam.w / dp;
	if (!(pxs <= P.p.x && pxp > P.p.x)) {
		return;
	}

	uint off = floatBitsToUint(e.z);
	uint cnt = floatBitsToUint(e.w);
	uint base = atomicAdd(cmd.v[0], cnt);
	for (uint k = 0u; k < cnt; k++) {
		dst.i[base + k] = src.i[off + k];
	}
}
