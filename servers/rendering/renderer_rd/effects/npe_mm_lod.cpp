#include "npe_mm_lod.h"

#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

NpeMultimeshLod::NpeMultimeshLod() {
	Vector<String> modes;
	modes.push_back("");
	shader.initialize(modes);
	shader_version = shader.version_create();
	pipeline = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, 0));
	params_buffer = RD::get_singleton()->storage_buffer_create(sizeof(LodParams));
}

NpeMultimeshLod::~NpeMultimeshLod() {
	RD::get_singleton()->free_rid(params_buffer);
	shader.version_free(shader_version);
}

void NpeMultimeshLod::update(const Input &p_in) {
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(cache);
	ERR_FAIL_COND(p_in.level_count < 2 || p_in.level_count > MAX_LEVELS);
	ERR_FAIL_COND(p_in.count == 0);
	RD *rd = RD::get_singleton();

	// Reset the per-level instance counters (instanceCount is the 2nd uint of each command) and the frame stats.
	const uint32_t zero = 0;
	for (uint32_t l = 0; l < p_in.level_count; l++) {
		ERR_FAIL_COND(p_in.surface_count[l] == 0);
		rd->buffer_update(p_in.cmd[l], sizeof(uint32_t), sizeof(uint32_t), &zero);
	}
	const uint32_t stats_zero[5] = {};
	rd->buffer_update(p_in.state, p_in.count * sizeof(uint32_t), sizeof(stats_zero), stats_zero);

	LodParams lp = {};
	lp.cam_pos[0] = p_in.cam_pos.x;
	lp.cam_pos[1] = p_in.cam_pos.y;
	lp.cam_pos[2] = p_in.cam_pos.z;
	lp.cam_fwd[0] = p_in.cam_fwd.x;
	lp.cam_fwd[1] = p_in.cam_fwd.y;
	lp.cam_fwd[2] = p_in.cam_fwd.z;
	for (int j = 0; j < MAX_LEVELS - 1; j++) {
		lp.thresholds[j] = p_in.thresholds[j];
	}
	lp.thresholds[3] = p_in.hysteresis;
	lp.misc[0] = p_in.pixel_scale;
	lp.misc[1] = p_in.orthogonal ? 1.0f : 0.0f;
	lp.misc[2] = float(p_in.level_count);
	rd->buffer_update(params_buffer, 0, sizeof(LodParams), &lp);

	PushConstant pc = {};
	for (int i = 0; i < 6; i++) {
		pc.planes[i][0] = p_in.planes[i].normal.x;
		pc.planes[i][1] = p_in.planes[i].normal.y;
		pc.planes[i][2] = p_in.planes[i].normal.z;
		pc.planes[i][3] = p_in.planes[i].d;
	}
	pc.center[0] = p_in.center.x;
	pc.center[1] = p_in.center.y;
	pc.center[2] = p_in.center.z;
	pc.radius = p_in.radius;
	pc.stride = p_in.stride;
	pc.count = p_in.count;

	// Unused level bindings must still be valid buffers: they alias level 0 and the shader never writes them.
	RD::Uniform u_src(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_in.src);
	RD::Uniform u_dst0(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, p_in.dst[0]);
	RD::Uniform u_dst1(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_in.level_count > 1 ? p_in.dst[1] : p_in.dst[0]);
	RD::Uniform u_dst2(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_in.level_count > 2 ? p_in.dst[2] : p_in.dst[0]);
	RD::Uniform u_dst3(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_in.level_count > 3 ? p_in.dst[3] : p_in.dst[0]);
	RD::Uniform u_cmd0(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, p_in.cmd[0]);
	RD::Uniform u_cmd1(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, p_in.level_count > 1 ? p_in.cmd[1] : p_in.cmd[0]);
	RD::Uniform u_cmd2(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, p_in.level_count > 2 ? p_in.cmd[2] : p_in.cmd[0]);
	RD::Uniform u_cmd3(RD::UNIFORM_TYPE_STORAGE_BUFFER, 8, p_in.level_count > 3 ? p_in.cmd[3] : p_in.cmd[0]);
	RD::Uniform u_state(RD::UNIFORM_TYPE_STORAGE_BUFFER, 9, p_in.state);
	RD::Uniform u_params(RD::UNIFORM_TYPE_STORAGE_BUFFER, 10, params_buffer);
	RID set = cache->get_cache(shader.version_get_shader(shader_version, 0), 0, u_src, u_dst0, u_dst1, u_dst2, u_dst3, u_cmd0, u_cmd1, u_cmd2, u_cmd3, u_state, u_params);

	RD::get_singleton()->draw_command_begin_label("NPE LOD split");
	RD::ComputeListID cl = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(cl, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(cl, set, 0);
	RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(cl, p_in.count, 1, 1);
	for (uint32_t l = 0; l < p_in.level_count; l++) {
		RD::get_singleton()->compute_list_add_barrier(cl);
		pc.pass_index = l + 1;
		pc.aux = p_in.surface_count[l];
		RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		RD::get_singleton()->compute_list_dispatch_threads(cl, p_in.surface_count[l], 1, 1);
	}
	RD::get_singleton()->compute_list_end();
	RD::get_singleton()->draw_command_end_label();
}
