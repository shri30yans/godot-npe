/**************************************************************************/
/*  taa.h                                                                 */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "npe_tu.h"

#include "core/config/project_settings.h"
#include "servers/rendering/renderer_rd/effects/copy_effects.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

NpeTU::NpeTU() {
	Vector<String> modes;
	modes.push_back("");
	shader.initialize(modes);
	shader_version = shader.version_create();
	pipeline = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, 0));
	jitter_y_sign = GLOBAL_DEF("rendering/npe/tu_jitter_y_sign", 1.0f);
	base_weight = GLOBAL_DEF("rendering/npe/tu_base_weight", 0.12f);
	gamma = GLOBAL_DEF("rendering/npe/tu_clip_gamma", 0.8f);
	sharpness = GLOBAL_DEF("rendering/npe/tu_sharpness", 0.0f);
	// NPE: opt-in disocclusion and reactive terms (default off, so existing results are unchanged).
	// Read every frame in upscale(), so they can be toggled at run time.
	GLOBAL_DEF("rendering/npe/tu_depth_clip", false);
	GLOBAL_DEF("rendering/npe/tu_depth_clip_tolerance", 0.05f);
	GLOBAL_DEF("rendering/npe/tu_reactive_mask", false);
	// NPE: jitter phase count override for the temporal upscaler, read in RendererViewport (0 = FSR2 rule).
	GLOBAL_DEF("rendering/npe/tu_jitter_phases", 0);
	// NPE: variance-adaptive history weight (default 0 = off, unchanged behaviour). See npe_tu.glsl.
	GLOBAL_DEF("rendering/npe/tu_static_adapt", 0.0f);
	// NPE: diagnostic knobs for the static-edge flicker bisect (defaults reproduce the shipped path exactly).
	// tu_dbg_kernel: current-frame sample weights, 0 = Gaussian of sub-pixel distance (shipped), 1 = nearest texel, 2 = bilinear tent.
	// tu_dbg_sigma2: variance of the Gaussian in render pixels^2 (shipped 0.35), used by kernel 0 only.
	// tu_dbg_hist_bilinear: history fetch, false = Catmull-Rom (shipped), true = hardware bilinear.
	GLOBAL_DEF("rendering/npe/tu_dbg_kernel", 0);
	GLOBAL_DEF("rendering/npe/tu_dbg_sigma2", 0.35f);
	GLOBAL_DEF("rendering/npe/tu_dbg_hist_bilinear", false);
	// tu_dbg_sd_floor: added to the neighbourhood sd before the clamp (shipped 0). tu_dbg_stat_taps9: clamp statistics over 3x3 taps.
	GLOBAL_DEF("rendering/npe/tu_dbg_sd_floor", 0.0f);
	GLOBAL_DEF("rendering/npe/tu_dbg_stat_taps9", false);
	// NPE: stable resolve (opt-in, default off). Sets the clamp statistics to the 3x3 taps and adds a 0.02 sd floor,
	// so the clamp no longer switches on and off with the 2x2 sample phase on aliased static edges. See npe/reports/14-goal-status.md.
	GLOBAL_DEF("rendering/npe/tu_stable_resolve", false);
	// NPE: stabilisation mode (opt-in, default 0 = shipped path). See npe_tu.glsl for the four variants.
	// 0 shipped, 1 count (1/N accumulation), 2 histvar (history-variance clamp), 3 floor (quadrature sd floor), 4 count + histvar.
	GLOBAL_DEF("rendering/npe/tu_stabilise_mode", 0);
	reactive_ubo = RD::get_singleton()->uniform_buffer_create(sizeof(ReactiveUniforms));
}

NpeTU::~NpeTU() {
	shader.version_free(shader_version);
	if (reactive_ubo.is_valid()) {
		RD::get_singleton()->free_rid(reactive_ubo);
	}
}

void NpeTU::upscale(const Parameters &p_params) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	CopyEffects *copy_effects = CopyEffects::get_singleton();
	ERR_FAIL_NULL(copy_effects);
	Ref<RenderSceneBuffersRD> rb = p_params.render_buffers;
	ERR_FAIL_COND(rb.is_null());

	Size2i internal_size = rb->get_internal_size();
	Size2i target_size = rb->get_target_size();

	bool just_allocated = false;
	if (!rb->has_texture(SNAME("npe_tu"), SNAME("history"))) {
		uint32_t usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		rb->create_texture(SNAME("npe_tu"), SNAME("history"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, target_size);
		rb->create_texture(SNAME("npe_tu"), SNAME("temp"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, target_size);
		// NPE: per-pixel accumulated sample count, ping-pong with the history (same parity).
		rb->create_texture(SNAME("npe_tu"), SNAME("count"), RD::DATA_FORMAT_R16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, target_size);
		rb->create_texture(SNAME("npe_tu"), SNAME("count_temp"), RD::DATA_FORMAT_R16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, target_size);
		just_allocated = true;
	}
	// NPE: ping-pong instead of copying the output back into history every frame.
	uint64_t pkey = uint64_t((uintptr_t)rb.ptr()) * 8 + p_params.view;
	uint32_t &ping = ping_state[pkey];
	if (just_allocated) {
		ping = 0;
	}
	RID tex_a = rb->get_texture_slice(SNAME("npe_tu"), SNAME("history"), p_params.view, 0);
	RID tex_b = rb->get_texture_slice(SNAME("npe_tu"), SNAME("temp"), p_params.view, 0);
	RID history = ping ? tex_b : tex_a;
	RID temp = ping ? tex_a : tex_b;
	RID cnt_a = rb->get_texture_slice(SNAME("npe_tu"), SNAME("count"), p_params.view, 0);
	RID cnt_b = rb->get_texture_slice(SNAME("npe_tu"), SNAME("count_temp"), p_params.view, 0);
	RID cnt_in = ping ? cnt_b : cnt_a;
	RID cnt_out = ping ? cnt_a : cnt_b;
	ping ^= 1;

	// NPE: reactive rectangles for this frame and the previous one (the previous set is tested at the history position).
	const bool depth_clip_on = GLOBAL_GET("rendering/npe/tu_depth_clip");
	const bool reactive_on = GLOBAL_GET("rendering/npe/tu_reactive_mask");
	const float depth_clip_tol = GLOBAL_GET("rendering/npe/tu_depth_clip_tolerance");
	Vector<Rect2> &prev_rects_slot = prev_reactive_rects[pkey];
	const Vector<Rect2> prev_rects = prev_rects_slot;
	prev_rects_slot = reactive_on ? p_params.reactive_rects : Vector<Rect2>();
	ReactiveUniforms ru = {};
	for (int k = 0; k < 16; k++) {
		const Rect2 c = (reactive_on && k < p_params.reactive_rects.size()) ? p_params.reactive_rects[k] : Rect2(2, 2, -3, -3);
		const Rect2 p = (reactive_on && k < prev_rects.size()) ? prev_rects[k] : Rect2(2, 2, -3, -3);
		ru.cur[k][0] = c.position.x;
		ru.cur[k][1] = c.position.y;
		ru.cur[k][2] = c.position.x + c.size.x;
		ru.cur[k][3] = c.position.y + c.size.y;
		ru.prev[k][0] = p.position.x;
		ru.prev[k][1] = p.position.y;
		ru.prev[k][2] = p.position.x + p.size.x;
		ru.prev[k][3] = p.position.y + p.size.y;
	}
	ru.info[0] = depth_clip_on ? 1.0f : 0.0f;
	ru.info[1] = depth_clip_tol;
	ru.info[2] = reactive_on ? 1.0f : 0.0f;
	ru.info[3] = float(GLOBAL_GET("rendering/npe/tu_static_adapt"));
	ru.dbg[0] = float(int(GLOBAL_GET("rendering/npe/tu_dbg_kernel")));
	ru.dbg[1] = float(GLOBAL_GET("rendering/npe/tu_dbg_sigma2"));
	ru.dbg[2] = bool(GLOBAL_GET("rendering/npe/tu_dbg_hist_bilinear")) ? 1.0f : 0.0f;
	const bool stable_resolve = GLOBAL_GET("rendering/npe/tu_stable_resolve");
	ru.dbg[3] = stable_resolve ? 0.02f : float(GLOBAL_GET("rendering/npe/tu_dbg_sd_floor"));
	ru.dbg2[0] = (stable_resolve || bool(GLOBAL_GET("rendering/npe/tu_dbg_stat_taps9"))) ? 1.0f : 0.0f;
	ru.dbg2[1] = float(CLAMP(int(GLOBAL_GET("rendering/npe/tu_stabilise_mode")), 0, 4));
	ru.dbg2[2] = 0.0f;
	ru.dbg2[3] = 0.0f;
	RD::get_singleton()->buffer_update(reactive_ubo, 0, sizeof(ReactiveUniforms), &ru);

	RID shader_rid = shader.version_get_shader(shader_version, 0);
	ERR_FAIL_COND(shader_rid.is_null());
	RID linear = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID nearest = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	PushConstant pc = {};
	pc.render_size[0] = internal_size.x;
	pc.render_size[1] = internal_size.y;
	pc.display_size[0] = target_size.x;
	pc.display_size[1] = target_size.y;
	pc.jitter[0] = p_params.jitter.x;
	pc.jitter[1] = p_params.jitter.y * jitter_y_sign;
	pc.z_near = p_params.z_near;
	pc.z_far = p_params.z_far;
	pc.reset = (p_params.reset || just_allocated) ? 1.0f : 0.0f;
	pc.base_weight = base_weight;
	pc.gamma = gamma;
	pc.sharpness = sharpness;

	RD::Uniform u_color(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, { nearest, p_params.color });
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, { nearest, p_params.depth });
	RD::Uniform u_velocity(RD::UNIFORM_TYPE_IMAGE, 2, { p_params.velocity });
	RD::Uniform u_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, { linear, history });
	RD::Uniform u_history_out(RD::UNIFORM_TYPE_IMAGE, 4, { temp });
	RD::Uniform u_output(RD::UNIFORM_TYPE_IMAGE, 5, { p_params.output });
	RD::Uniform u_rects(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 6, { reactive_ubo });
	RD::Uniform u_count_in(RD::UNIFORM_TYPE_IMAGE, 7, { cnt_in });
	RD::Uniform u_count_out(RD::UNIFORM_TYPE_IMAGE, 8, { cnt_out });

	RD::ComputeListID cl = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(cl, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(cl, uniform_set_cache->get_cache(shader_rid, 0, u_color, u_depth, u_velocity, u_history, u_history_out, u_output, u_rects, u_count_in, u_count_out), 0);
	RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(cl, target_size.x, target_size.y, 1);
	RD::get_singleton()->compute_list_end();

}
