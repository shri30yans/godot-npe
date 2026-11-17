#pragma once

#include "core/math/plane.h"
#include "core/math/projection.h"
#include "core/math/transform_3d.h"
#include "servers/rendering/renderer_rd/shaders/effects/npe_mm_cull.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/npe_mm_hiz.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

namespace RendererRD {

// NPE: GPU frustum culling and compaction for indirect MultiMeshes. Writes visible instances to a
// second buffer and the visible count into the indirect draw command (instanceCount of every surface).
// Optional Hi-Z: a depth pyramid of the previous frame rejects instances whose bounding sphere is fully
// behind it. The sphere is projected with the previous camera, so the test works while the camera moves;
// see hiz_query() for the cut limits and the parallax margin.
class NpeMultimeshCull {
public:
	// Previous-frame Hi-Z data for cull(). Filled by hiz_query().
	struct HiZInput {
		RID pyramid; // sampled view over all mip levels of the pyramid
		uint32_t mip_count = 0;
		Size2i size; // level 0 size
		Projection prev_view; // world -> previous view
		Projection prev_proj; // previous projection as rendered (depth correction and jitter included)
		float margin = 0.0f; // world units added to each sphere radius for the Hi-Z test only
	};

	// Extra sphere radius for the Hi-Z test: margin = hiz_margin_base + hiz_margin_per_metre * camera move (m).
	// Set from rendering/npe/gpu_cull_hiz_margin and rendering/npe/gpu_cull_hiz_motion_margin.
	float hiz_margin_base = 0.0f;
	float hiz_margin_per_metre = 0.0f;

	NpeMultimeshCull();
	~NpeMultimeshCull();

	// Keep-alive state of one multimesh (see npe_mm_cull.glsl, NPE_KEEP). The buffer holds a 16-byte header
	// and one uint stamp per instance; it must be zero-initialised and at least (4 + instances) uints.
	struct KeepInput {
		RID buffer;
		uint32_t frame = 0; // render frame number; the stamp written is frame + 1 so that 0 means "never"
		uint32_t keep_frames = 0; // N: an instance that passed Hi-Z within the last N frames is still drawn
	};

	// Two-phase Hi-Z (rendering/npe/gpu_cull_hiz_two_phase). Phase 1 (cull() with p_two) appends the instances that
	// Hi-Z rejected to `rejected`; cull_phase2() later tests them against the pyramid built from this frame's depth.
	struct TwoPhase {
		RID rejected; // uint buffer, (instances + 1) uints: [0] = count, [1 + j] = instance index
		RID culled2; // phase-2 survivors (instance data, same stride as the multimesh)
		RID cmd2; // phase-2 indirect command (same layout as the multimesh command buffer)
	};

	// Must be called outside any render/draw list. p_hiz and p_keep may be null (frustum and size culling only).
	// p_two (needs p_hiz) makes phase 1 record Hi-Z rejects; keep-alive is ignored when it is set.
	void cull(RID p_src, RID p_dst, RID p_cmd, const Plane *p_planes, const Vector3 &p_center, float p_radius, uint32_t p_stride, uint32_t p_count, uint32_t p_surface_count, float p_min_size_k = 0.0f, const HiZInput *p_hiz = nullptr, const KeepInput *p_keep = nullptr, const TwoPhase *p_two = nullptr);

	// Two-phase phase 2: tests the instances recorded by phase 1 (p_two.rejected) against the pyramid built by the
	// last hiz_build() and appends the visible ones to p_two.culled2 / p_two.cmd2. Outside render passes.
	void cull_phase2(RID p_src, const TwoPhase &p_two, uint32_t p_stride, uint32_t p_count, uint32_t p_surface_count);

	// Returns true and fills r_in if the stored pyramid may be used for a camera with this state.
	bool hiz_query(RID p_depth, Size2i p_size, const Projection &p_proj, const Transform3D &p_xform, HiZInput &r_in) const;

	// Builds the depth pyramid from p_depth (reverse-Z, rendered this frame) and stores the camera state for the next frame.
	// p_proj_rendered includes depth correction and jitter; p_proj is the unjittered projection (used for the camera-change test).
	void hiz_build(RenderSceneBuffersRD *p_rb, RID p_depth, Size2i p_size, const Projection &p_proj_rendered, const Projection &p_proj, const Transform3D &p_xform);

private:
	struct PushConstant {
		float planes[6][4];
		float center[3];
		float radius;
		uint32_t stride;
		uint32_t count;
		uint32_t aux;
		uint32_t pass_index;
	};

	struct HizParams { // Matches HizParams in npe_mm_cull.glsl (std430, 144 bytes).
		float prev_view[16];
		float prev_proj[16];
		float size[2];
		uint32_t mip_count;
		float margin;
	};

	struct HizBuildPush { // Matches Params in npe_mm_hiz.glsl (32 bytes).
		int32_t dst_size[2];
		int32_t src_size[2];
		uint32_t copy_mode;
		uint32_t pad[3];
	};

	// Camera-cut limits for reusing the previous frame's pyramid. A cut reveals instances that were hidden
	// one frame earlier, which Hi-Z can only show one frame late, so Hi-Z is skipped for that frame.
	static constexpr float HIZ_CUT_MOVE = 0.5f; // world units per frame
	static constexpr float HIZ_CUT_COS = 0.984808f; // cos(10 degrees) between view axes per frame

	NpeMmCullShaderRD shader;
	RID shader_version;
	// Variant index: 0 frustum + size, 1 + Hi-Z, 2 + keep-alive stamps, 3 + both, 4 + Hi-Z with phase-1 reject list, 5 phase 2.
	RID pipelines[6];

	NpeMmHizShaderRD hiz_shader;
	RID hiz_shader_version;
	RID hiz_pipeline;
	RID nearest_sampler;
	RID hiz_params_buffer;

	// State of the last built pyramid.
	bool hiz_valid = false;
	RID hiz_depth;
	Size2i hiz_size;
	Projection hiz_proj;
	Transform3D hiz_xform;
	HiZInput hiz_in;
};

} // namespace RendererRD
