#pragma once

#include "core/math/projection.h"
#include "core/math/vector2i.h"
#include "servers/rendering/renderer_rd/shaders/forward_mobile/npe_light_tiles.glsl.gen.h"
#include "servers/rendering/rendering_device.h"

namespace RendererRD {

// NPE: opt-in clustered omni and spot lights for the Mobile renderer (project setting rendering/npe/clustered_lights).
// Builds, per frame, a list of omni lights and a list of spot lights for every 16x16 pixel tile of the render target.
// The fragment shader then shades every light of its tile instead of the 16 lights per instance packed into the
// instance data. Each list holds up to MAX_LIGHTS_PER_TILE lights; extra lights are dropped (see the overflow counters).
class NpeClusteredLights {
public:
	static const uint32_t TILE_SIZE = 16;
	static const uint32_t HEADER_UINTS = 8; // grid size, overflow counters (see npe_light_tiles.glsl)
	static const uint32_t MAX_LIGHTS_PER_TILE = 128; // per light type
	static const uint32_t LIST_UINTS = 1 + MAX_LIGHTS_PER_TILE / 2; // count + 16-bit packed indices
	static const uint32_t TILE_RECORD_UINTS = 2 * LIST_UINTS; // omni list, then spot list

	// p_log_overflow: read the overflow counters back about once a second and print them (debug, stalls the GPU).
	NpeClusteredLights(bool p_log_overflow);
	~NpeClusteredLights();

	// Rebuilds the tile lists. Must be called outside any draw or compute list.
	// p_omni_light_count / p_spot_light_count: entries 0..count-1 of each light buffer are valid for this frame.
	// Returns true when the tile buffer was reallocated, so uniform sets that reference it must be rebuilt.
	bool update(RID p_omni_light_buffer, uint32_t p_omni_light_count, RID p_spot_light_buffer, uint32_t p_spot_light_count, const Projection &p_inv_projection, const Size2i &p_screen_size);

	RID get_tile_buffer() const { return tile_buffer; }

private:
	struct PushConstant {
		float inv_projection[16];
		uint32_t omni_light_count;
		uint32_t tile_count_x;
		uint32_t tile_count_y;
		uint32_t screen_width;
		uint32_t screen_height;
		uint32_t spot_light_count;
		uint32_t pad1;
		uint32_t pad2;
	};

	void _log_overflow_counters();

	NpeLightTilesShaderRD shader;
	RID shader_version;
	RID pipeline;
	RID tile_buffer;
	uint32_t allocated_uints = 0;
	bool log_overflow = false;
	uint64_t update_count = 0;
};

} // namespace RendererRD
