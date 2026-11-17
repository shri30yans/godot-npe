#pragma once

#include "core/math/plane.h"
#include "core/math/projection.h"
#include "core/math/vector3.h"
#include "servers/rendering/renderer_rd/shaders/effects/npe_mm_lod.glsl.gen.h"

namespace RendererRD {

// NPE: GPU level-of-detail split for an instance list (opt-in, rendering/npe/gpu_lod). One compute dispatch
// frustum-tests every instance, selects its level from the projected bounding-sphere radius (pixels) with
// hysteresis, and compacts it into that level's buffer. Each level then draws through its own indirect
// command. Per-instance levels persist between frames in a state buffer (see npe_mm_lod.glsl).
class NpeMultimeshLod {
public:
	static constexpr uint32_t MAX_LEVELS = 4;

	struct Input {
		RID src; // source instance buffer, stride floats per instance
		uint32_t stride = 0;
		uint32_t count = 0;
		RID state; // count + 8 uints, see npe_mm_lod.glsl
		uint32_t level_count = 0;
		RID dst[MAX_LEVELS]; // compacted transform buffer per level (count * stride floats)
		RID cmd[MAX_LEVELS]; // indirect command buffer per level
		uint32_t surface_count[MAX_LEVELS] = {};
		Plane planes[6];
		Vector3 center; // mesh AABB centre, local space (level 0 mesh)
		float radius = 0.0f; // mesh AABB bounding-sphere radius, local space
		Vector3 cam_pos;
		Vector3 cam_fwd;
		float pixel_scale = 0.0f; // 0.5 * viewport height * proj[1][1]
		bool orthogonal = false;
		float thresholds[MAX_LEVELS - 1] = {}; // boundary radii in pixels, decreasing, level l covers [t[l], t[l-1])
		float hysteresis = 0.0f; // fraction, e.g. 0.1 = switch 10% past a boundary
	};

	NpeMultimeshLod();
	~NpeMultimeshLod();

	// Must be called outside any render/draw list.
	void update(const Input &p_in);

private:
	struct PushConstant { // Matches Params in npe_mm_lod.glsl (128 bytes).
		float planes[6][4];
		float center[3];
		float radius;
		uint32_t stride;
		uint32_t count;
		uint32_t aux;
		uint32_t pass_index;
	};

	struct LodParams { // Matches LodParams in npe_mm_lod.glsl (std430, 64 bytes).
		float cam_pos[4];
		float cam_fwd[4];
		float thresholds[4];
		float misc[4];
	};

	NpeMmLodShaderRD shader;
	RID shader_version;
	RID pipeline;
	RID params_buffer;
};

} // namespace RendererRD
