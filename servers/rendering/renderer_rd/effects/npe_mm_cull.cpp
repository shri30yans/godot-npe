#include "npe_mm_cull.h"

#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

NpeMultimeshCull::NpeMultimeshCull() {
	Vector<String> modes;
	modes.push_back(""); // 0
	modes.push_back("\n#define NPE_HIZ\n"); // 1
	modes.push_back("\n#define NPE_KEEP\n"); // 2
	modes.push_back("\n#define NPE_HIZ\n#define NPE_KEEP\n"); // 3
	modes.push_back("\n#define NPE_HIZ\n#define NPE_REJECT\n"); // 4
	modes.push_back("\n#define NPE_HIZ\n#define NPE_PHASE2\n"); // 5
	shader.initialize(modes);
	shader_version = shader.version_create();
	for (int m = 0; m < 6; m++) {
		pipelines[m] = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, m));
	}

	Vector<String> hiz_modes;
	hiz_modes.push_back("");
	hiz_shader.initialize(hiz_modes);
	hiz_shader_version = hiz_shader.version_create();
	hiz_pipeline = RD::get_singleton()->compute_pipeline_create(hiz_shader.version_get_shader(hiz_shader_version, 0));

	RD::SamplerState ss;
	ss.mag_filter = RD::SAMPLER_FILTER_NEAREST;
	ss.min_filter = RD::SAMPLER_FILTER_NEAREST;
	ss.mip_filter = RD::SAMPLER_FILTER_NEAREST;
	ss.repeat_u = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
	ss.repeat_v = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
	ss.repeat_w = RD::SAMPLER_REPEAT_MODE_CLAMP_TO_EDGE;
	nearest_sampler = RD::get_singleton()->sampler_create(ss);
	hiz_params_buffer = RD::get_singleton()->storage_buffer_create(sizeof(HizParams));
}

NpeMultimeshCull::~NpeMultimeshCull() {
	shader.version_free(shader_version);
	hiz_shader.version_free(hiz_shader_version);
}

void NpeMultimeshCull::cull(RID p_src, RID p_dst, RID p_cmd, const Plane *p_planes, const Vector3 &p_center, float p_radius, uint32_t p_stride, uint32_t p_count, uint32_t p_surface_count, float p_min_size_k, const HiZInput *p_hiz, const KeepInput *p_keep, const TwoPhase *p_two) {
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(cache);
	const bool use_hiz = p_hiz != nullptr && p_hiz->pyramid.is_valid() && p_hiz->mip_count > 0;
	const bool use_reject = use_hiz && p_two != nullptr && p_two->rejected.is_valid();
	const bool use_keep = !use_reject && p_keep != nullptr && p_keep->buffer.is_valid(); // two-phase replaces keep-alive
	const int mode = use_reject ? 4 : ((use_hiz ? 1 : 0) | (use_keep ? 2 : 0));
	RID shader_rid = shader.version_get_shader(shader_version, mode);
	RID pipeline = pipelines[mode];

	// Reset the visible counter (instanceCount is the 2nd uint of the first command).
	uint32_t zero = 0;
	RD::get_singleton()->buffer_update(p_cmd, sizeof(uint32_t), sizeof(uint32_t), &zero);
	if (use_reject) {
		RD::get_singleton()->buffer_update(p_two->rejected, 0, sizeof(uint32_t), &zero); // rejected count
	}

	PushConstant pc = {};
	for (int i = 0; i < 6; i++) {
		pc.planes[i][0] = p_planes[i].normal.x;
		pc.planes[i][1] = p_planes[i].normal.y;
		pc.planes[i][2] = p_planes[i].normal.z;
		pc.planes[i][3] = p_planes[i].d;
	}
	pc.center[0] = p_center.x;
	pc.center[1] = p_center.y;
	pc.center[2] = p_center.z;
	pc.radius = p_radius;
	pc.stride = p_stride;
	pc.count = p_count;
	memcpy(&pc.aux, &p_min_size_k, sizeof(float));

	RD::Uniform u_src(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_src);
	RD::Uniform u_dst(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_dst);
	RD::Uniform u_cmd(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_cmd);

	LocalVector<RD::Uniform> uniforms;
	uniforms.push_back(u_src);
	uniforms.push_back(u_dst);
	uniforms.push_back(u_cmd);
	if (use_hiz) {
		HizParams hp = {};
		for (int c = 0; c < 4; c++) {
			for (int r = 0; r < 4; r++) {
				hp.prev_view[c * 4 + r] = p_hiz->prev_view.columns[c][r];
				hp.prev_proj[c * 4 + r] = p_hiz->prev_proj.columns[c][r];
			}
		}
		hp.size[0] = float(p_hiz->size.x);
		hp.size[1] = float(p_hiz->size.y);
		hp.mip_count = p_hiz->mip_count;
		hp.margin = p_hiz->margin;
		RD::get_singleton()->buffer_update(hiz_params_buffer, 0, sizeof(HizParams), &hp);

		uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>{ nearest_sampler, p_hiz->pyramid }));
		uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, hiz_params_buffer));
	}
	if (use_keep) {
		// Header: frame id (stored as frame + 1 so that 0 stays "never") and keep frames N. Written before the dispatch.
		uint32_t header[4] = { p_keep->frame + 1u, p_keep->keep_frames, 0u, 0u };
		RD::get_singleton()->buffer_update(p_keep->buffer, 0, sizeof(header), header);
		uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, p_keep->buffer));
	}
	if (use_reject) {
		uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, p_two->rejected));
	}
	RID set = cache->get_cache_vec(shader_rid, 0, uniforms);

	RD::ComputeListID cl = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(cl, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(cl, set, 0);
	pc.pass_index = 0;
	RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(cl, p_count, 1, 1);
	if (p_surface_count > 1) {
		RD::get_singleton()->compute_list_add_barrier(cl);
		pc.pass_index = 1;
		pc.aux = p_surface_count;
		RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		RD::get_singleton()->compute_list_dispatch_threads(cl, p_surface_count, 1, 1);
	}
	RD::get_singleton()->compute_list_end();
}

void NpeMultimeshCull::cull_phase2(RID p_src, const TwoPhase &p_two, uint32_t p_stride, uint32_t p_count, uint32_t p_surface_count) {
	ERR_FAIL_COND_MSG(!hiz_valid, "NPE two-phase Hi-Z: no pyramid built for this frame.");
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(cache);
	RID shader_rid = shader.version_get_shader(shader_version, 5);

	// Reset the phase-2 visible counter (instanceCount is the 2nd uint of the first command).
	uint32_t zero = 0;
	RD::get_singleton()->buffer_update(p_two.cmd2, sizeof(uint32_t), sizeof(uint32_t), &zero);

	// Phase 2 tests against the pyramid built this frame from the current camera: no parallax margin.
	HizParams hp = {};
	for (int c = 0; c < 4; c++) {
		for (int r = 0; r < 4; r++) {
			hp.prev_view[c * 4 + r] = hiz_in.prev_view.columns[c][r];
			hp.prev_proj[c * 4 + r] = hiz_in.prev_proj.columns[c][r];
		}
	}
	hp.size[0] = float(hiz_in.size.x);
	hp.size[1] = float(hiz_in.size.y);
	hp.mip_count = hiz_in.mip_count;
	hp.margin = 0.0f;
	RD::get_singleton()->buffer_update(hiz_params_buffer, 0, sizeof(HizParams), &hp);

	PushConstant pc = {};
	pc.stride = p_stride;
	pc.count = p_count;
	pc.pass_index = 0;

	LocalVector<RD::Uniform> uniforms;
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_src));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_two.culled2));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_two.cmd2));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>{ nearest_sampler, hiz_in.pyramid }));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, hiz_params_buffer));
	uniforms.push_back(RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, p_two.rejected));
	RID set = cache->get_cache_vec(shader_rid, 0, uniforms);

	RD::ComputeListID cl = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(cl, pipelines[5]);
	RD::get_singleton()->compute_list_bind_uniform_set(cl, set, 0);
	RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(cl, p_count, 1, 1);
	if (p_surface_count > 1) {
		RD::get_singleton()->compute_list_add_barrier(cl);
		pc.pass_index = 1;
		pc.aux = p_surface_count;
		RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		RD::get_singleton()->compute_list_dispatch_threads(cl, p_surface_count, 1, 1);
	}
	RD::get_singleton()->compute_list_end();
}

bool NpeMultimeshCull::hiz_query(RID p_depth, Size2i p_size, const Projection &p_proj, const Transform3D &p_xform, HiZInput &r_in) const {
	if (!hiz_valid || hiz_depth != p_depth || hiz_size != p_size) {
		return false;
	}
	// Camera cut or teleport: skip Hi-Z for this frame. The pyramid is rebuilt from this frame's depth after the draw.
	const float move = p_xform.origin.distance_to(hiz_xform.origin);
	if (move > HIZ_CUT_MOVE) {
		return false;
	}
	if (p_xform.basis.get_column(2).dot(hiz_xform.basis.get_column(2)) < HIZ_CUT_COS) {
		return false;
	}
	for (int c = 0; c < 4; c++) {
		for (int r = 0; r < 4; r++) {
			if (Math::abs(p_proj.columns[c][r] - hiz_proj.columns[c][r]) > 1e-6f) {
				return false; // FOV, aspect or clip planes changed: treat as a cut
			}
		}
	}
	r_in = hiz_in;
	r_in.margin = hiz_margin_base + hiz_margin_per_metre * move;
	return true;
}

void NpeMultimeshCull::hiz_build(RenderSceneBuffersRD *p_rb, RID p_depth, Size2i p_size, const Projection &p_proj_rendered, const Projection &p_proj, const Transform3D &p_xform) {
	ERR_FAIL_NULL(p_rb);
	ERR_FAIL_COND(p_size.x <= 0 || p_size.y <= 0);
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(cache);

	static const StringName scope = SNAME("NPE_HIZ");
	static const StringName tex_name = SNAME("npe_hiz");

	// Same level count as the RD texture: floor(log2(max dimension)) + 1, level m has size max(1, size >> m).
	uint32_t mips = 1;
	while ((MAX(p_size.x, p_size.y) >> mips) > 0) {
		mips++;
	}

	p_rb->create_texture(scope, tex_name, RD::DATA_FORMAT_R32_SFLOAT, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT, RD::TEXTURE_SAMPLES_1, p_size, 1, mips);
	RID shader_rid = hiz_shader.version_get_shader(hiz_shader_version, 0);

	RD::get_singleton()->draw_command_begin_label("NPE Hi-Z pyramid");
	RD::ComputeListID cl = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(cl, hiz_pipeline);
	for (uint32_t m = 0; m < mips; m++) {
		Size2i dst_size(MAX(1, p_size.x >> m), MAX(1, p_size.y >> m));
		Size2i src_size = m == 0 ? p_size : Size2i(MAX(1, p_size.x >> (m - 1)), MAX(1, p_size.y >> (m - 1)));
		RID src = m == 0 ? p_depth : p_rb->get_texture_slice(scope, tex_name, 0, m - 1);
		RID dst = p_rb->get_texture_slice(scope, tex_name, 0, m);

		HizBuildPush pc = {};
		pc.dst_size[0] = dst_size.x;
		pc.dst_size[1] = dst_size.y;
		pc.src_size[0] = src_size.x;
		pc.src_size[1] = src_size.y;
		pc.copy_mode = m == 0 ? 1u : 0u;

		RD::Uniform u_src(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>{ nearest_sampler, src });
		RD::Uniform u_dst(RD::UNIFORM_TYPE_IMAGE, 1, dst);
		RD::get_singleton()->compute_list_bind_uniform_set(cl, cache->get_cache(shader_rid, 0, u_src, u_dst), 0);
		RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(HizBuildPush));
		RD::get_singleton()->compute_list_dispatch_threads(cl, dst_size.x, dst_size.y, 1);
		if (m + 1 < mips) {
			RD::get_singleton()->compute_list_add_barrier(cl);
		}
	}
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();

	hiz_valid = true;
	hiz_depth = p_depth;
	hiz_size = p_size;
	hiz_proj = p_proj;
	hiz_xform = p_xform;
	hiz_in.pyramid = p_rb->get_texture_slice(scope, tex_name, 0, 0, 1, mips);
	hiz_in.mip_count = mips;
	hiz_in.size = p_size;
	hiz_in.prev_view = Projection(p_xform.affine_inverse());
	hiz_in.prev_proj = p_proj_rendered;
}
