#include "npe_clustered_lights.h"

#include "core/string/print_string.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

NpeClusteredLights::NpeClusteredLights(bool p_log_overflow) :
		log_overflow(p_log_overflow) {
	Vector<String> modes;
	modes.push_back("");
	shader.initialize(modes);
	shader_version = shader.version_create();
	pipeline = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, 0));

	// Placeholder until the first update() sizes the buffer for the render target.
	allocated_uints = HEADER_UINTS;
	tile_buffer = RD::get_singleton()->storage_buffer_create(allocated_uints * sizeof(uint32_t));
}

NpeClusteredLights::~NpeClusteredLights() {
	RD::get_singleton()->free_rid(tile_buffer);
	RD::get_singleton()->free_rid(pipeline);
	shader.version_free(shader_version);
}

void NpeClusteredLights::_log_overflow_counters() {
	// Counters written by the previous update()'s dispatch; the GPU work is complete once this read returns.
	Vector<uint8_t> raw = RD::get_singleton()->buffer_get_data(tile_buffer, 0, 6 * sizeof(uint32_t));
	if (raw.size() < int(6 * sizeof(uint32_t))) {
		return;
	}
	const uint32_t *c = reinterpret_cast<const uint32_t *>(raw.ptr());
	print_line(vformat("NPE clustered lights (previous frame): omni overflow tiles=%d dropped=%d, spot overflow tiles=%d dropped=%d",
			c[2], c[4], c[3], c[5]));
}

bool NpeClusteredLights::update(RID p_omni_light_buffer, uint32_t p_omni_light_count, RID p_spot_light_buffer, uint32_t p_spot_light_count, const Projection &p_inv_projection, const Size2i &p_screen_size) {
	ERR_FAIL_COND_V(p_screen_size.x <= 0 || p_screen_size.y <= 0, false);
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL_V(cache, false);

	if (log_overflow && update_count > 0 && update_count % 60 == 0) {
		_log_overflow_counters();
	}
	update_count++;

	const uint32_t tiles_x = (uint32_t(p_screen_size.x) + TILE_SIZE - 1) / TILE_SIZE;
	const uint32_t tiles_y = (uint32_t(p_screen_size.y) + TILE_SIZE - 1) / TILE_SIZE;
	const uint32_t needed_uints = HEADER_UINTS + tiles_x * tiles_y * TILE_RECORD_UINTS;

	bool reallocated = false;
	if (needed_uints > allocated_uints) {
		// Keep some headroom so that small resizes do not reallocate every time.
		const uint32_t new_uints = MAX(needed_uints, allocated_uints * 2);
		RD::get_singleton()->free_rid(tile_buffer);
		tile_buffer = RD::get_singleton()->storage_buffer_create(new_uints * sizeof(uint32_t));
		allocated_uints = new_uints;
		reallocated = true;
	}

	// Header: grid size in tiles (read by the fragment shader) and zeroed overflow counters (atomics in the shader).
	const uint32_t header[HEADER_UINTS] = { tiles_x, tiles_y, 0, 0, 0, 0, 0, 0 };
	RD::get_singleton()->buffer_update(tile_buffer, 0, sizeof(header), header);

	PushConstant pc = {};
	memcpy(pc.inv_projection, &p_inv_projection.columns[0], sizeof(pc.inv_projection));
	pc.omni_light_count = p_omni_light_count;
	pc.tile_count_x = tiles_x;
	pc.tile_count_y = tiles_y;
	pc.screen_width = uint32_t(p_screen_size.x);
	pc.screen_height = uint32_t(p_screen_size.y);
	pc.spot_light_count = p_spot_light_count;

	RID shader_rid = shader.version_get_shader(shader_version, 0);
	RD::Uniform u_omni(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_omni_light_buffer);
	RD::Uniform u_tiles(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, tile_buffer);
	RD::Uniform u_spot(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_spot_light_buffer);

	// Dispatched even with zero lights: every tile record must get its counts written.
	RD::ComputeListID cl = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(cl, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(cl, cache->get_cache(shader_rid, 0, u_omni, u_tiles, u_spot), 0);
	RD::get_singleton()->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(cl, tiles_x, tiles_y, 1);
	RD::get_singleton()->compute_list_end();

	return reallocated;
}
