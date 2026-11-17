#[compute]

#version 450

#VERSION_DEFINES

// NPE: clustered omni and spot light lists for the Mobile renderer (opt-in, rendering/npe/clustered_lights).
// One invocation per 16x16 pixel tile tests every omni light and every spot light against the four side planes
// of the tile's view frustum, using each light's bounding sphere. The planes pass through the eye, so no depth
// bounds are used: the lists are conservative and the fragment shader still evaluates each listed light exactly.
//
// Buffer layout (must match npe_clustered_lights.cpp and scene_forward_mobile_inc.glsl):
//   header, 8 uints:
//     [0] tile_count_x, [1] tile_count_y (written by the CPU)
//     [2] omni tiles that overflowed, [3] spot tiles that overflowed (atomic, reset by the CPU every frame)
//     [4] omni (tile, light) entries dropped by the cap, [5] spot entries dropped (atomic, reset by the CPU)
//   then one record of 130 uints per tile:
//     [0] omni count, [1..64] omni light indices, two per uint (16 bits each, low half first)
//     [65] spot count, [66..129] spot light indices, packed the same way
// Lights beyond NPE_LIST_MAX per type and tile are dropped; the fragment shader never sees them.

#include "../light_data_inc.glsl"

#define NPE_TILE_SIZE 16
#define NPE_TILE_HEADER_UINTS 8
#define NPE_LIST_MAX 128 // lights per tile and light type
#define NPE_LIST_UINTS 65 // count + NPE_LIST_MAX packed 16-bit indices
#define NPE_TILE_RECORD_UINTS 130 // omni list, then spot list

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer OmniLights {
	LightData data[];
}
omni_lights;

layout(set = 0, binding = 1, std430) restrict buffer TileLights {
	uint data[];
}
tile_lights;

layout(set = 0, binding = 2, std430) restrict readonly buffer SpotLights {
	LightData data[];
}
spot_lights;

layout(push_constant, std430) uniform Params {
	mat4 inv_projection;
	uint omni_light_count;
	uint tile_count_x;
	uint tile_count_y;
	uint screen_width;
	uint screen_height;
	uint spot_light_count;
	uint pad1;
	uint pad2;
}
params;

// Pixel (0,0) is the top-left corner of the target; NDC +1 is the top of the view.
vec2 pixel_to_ndc(vec2 p_pixel) {
	return vec2(p_pixel.x / float(params.screen_width) * 2.0 - 1.0, 1.0 - p_pixel.y / float(params.screen_height) * 2.0);
}

// Any point on the view ray through an NDC position (z = 0.5 is inside the depth range).
vec3 ndc_to_view_ray(vec2 p_ndc) {
	vec4 v = params.inv_projection * vec4(p_ndc, 0.5, 1.0);
	return v.xyz / v.w;
}

// Read-modify-write of one 16-bit slot. Only this invocation writes the records of its tile.
void store_packed_index(uint p_list_base, uint p_n, uint p_light) {
	uint word = p_list_base + 1u + (p_n >> 1u);
	uint shift = (p_n & 1u) * 16u;
	uint v = tile_lights.data[word];
	tile_lights.data[word] = (v & ~(0xFFFFu << shift)) | (p_light << shift);
}

void main() {
	uvec2 tile = gl_GlobalInvocationID.xy;
	if (tile.x >= params.tile_count_x || tile.y >= params.tile_count_y) {
		return;
	}

	vec2 p0 = vec2(tile * uint(NPE_TILE_SIZE));
	vec2 p1 = min(p0 + vec2(float(NPE_TILE_SIZE)), vec2(float(params.screen_width), float(params.screen_height)));

	// Ray directions through the tile corners: top-left, top-right, bottom-right, bottom-left.
	vec3 ray[4];
	ray[0] = ndc_to_view_ray(pixel_to_ndc(vec2(p0.x, p0.y)));
	ray[1] = ndc_to_view_ray(pixel_to_ndc(vec2(p1.x, p0.y)));
	ray[2] = ndc_to_view_ray(pixel_to_ndc(vec2(p1.x, p1.y)));
	ray[3] = ndc_to_view_ray(pixel_to_ndc(vec2(p0.x, p1.y)));
	vec3 center_ray = ray[0] + ray[1] + ray[2] + ray[3];

	// Inward-facing unit normals of the four side planes (they all pass through the eye).
	vec3 normal[4];
	for (int k = 0; k < 4; k++) {
		vec3 n = normalize(cross(ray[k], ray[(k + 1) % 4]));
		normal[k] = (dot(n, center_ray) < 0.0) ? -n : n;
	}

	uint base = uint(NPE_TILE_HEADER_UINTS) + (tile.y * params.tile_count_x + tile.x) * uint(NPE_TILE_RECORD_UINTS);
	uint omni_base = base;
	uint spot_base = base + uint(NPE_LIST_UINTS);

	uint omni_n = 0u;
	uint omni_dropped = 0u;
	for (uint i = 0u; i < params.omni_light_count; i++) {
		vec3 c = omni_lights.data[i].position; // view space
		float r = 1.0 / max(omni_lights.data[i].inv_radius, 1e-6);
		bool inside = true;
		for (int k = 0; k < 4; k++) {
			if (dot(normal[k], c) < -r) {
				inside = false;
				break;
			}
		}
		if (inside) {
			if (omni_n < uint(NPE_LIST_MAX)) {
				store_packed_index(omni_base, omni_n, i);
				omni_n++;
			} else {
				omni_dropped++;
			}
		}
	}
	tile_lights.data[omni_base] = omni_n;

	uint spot_n = 0u;
	uint spot_dropped = 0u;
	for (uint i = 0u; i < params.spot_light_count; i++) {
		vec3 c = spot_lights.data[i].position; // view space
		float r = 1.0 / max(spot_lights.data[i].inv_radius, 1e-6);
		bool inside = true;
		for (int k = 0; k < 4; k++) {
			if (dot(normal[k], c) < -r) {
				inside = false;
				break;
			}
		}
		if (inside) {
			if (spot_n < uint(NPE_LIST_MAX)) {
				store_packed_index(spot_base, spot_n, i);
				spot_n++;
			} else {
				spot_dropped++;
			}
		}
	}
	tile_lights.data[spot_base] = spot_n;

	if (omni_dropped > 0u) {
		atomicAdd(tile_lights.data[2], 1u);
		atomicAdd(tile_lights.data[4], omni_dropped);
	}
	if (spot_dropped > 0u) {
		atomicAdd(tile_lights.data[3], 1u);
		atomicAdd(tile_lights.data[5], spot_dropped);
	}
}
