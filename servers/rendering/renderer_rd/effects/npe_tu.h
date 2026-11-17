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

#pragma once

#include "core/templates/hash_map.h"
#include "core/math/rect2.h"
#include "core/templates/vector.h"

#include "servers/rendering/renderer_rd/shaders/effects/npe_tu.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

namespace RendererRD {

// NPE-TU: single-pass temporal upscaler (jitter-weighted reconstruction, Catmull-Rom history,
// depth-tagged disocclusion, variance clipping). Original design; see npe/reports/10-npe-tu-upscaler.md.
class NpeTU {
public:
	struct Parameters {
		Ref<RenderSceneBuffersRD> render_buffers;
		uint32_t view = 0;
		RID color, depth, velocity, output;
		Vector2 jitter; // render pixels
		float z_near = 0.1f;
		float z_far = 100.0f;
		bool reset = false;
		// NPE: screen-space uv rectangles (xy = min, zw = max) covering this frame's alpha-blended draws.
		// Only filled when rendering/npe/tu_reactive_mask is on. Previous-frame rectangles are kept internally.
		Vector<Rect2> reactive_rects;
	};

	NpeTU();
	~NpeTU();

	void upscale(const Parameters &p_params);

private:
	struct PushConstant {
		float render_size[2];
		float display_size[2];
		float jitter[2];
		float z_near;
		float z_far;
		float reset;
		float base_weight;
		float gamma;
		float sharpness;
	};

	struct ReactiveUniforms {
		float cur[16][4];
		float prev[16][4];
		float info[4];
		float dbg[4]; // diagnostic kernel / history selectors (see npe_tu.cpp)
		float dbg2[4]; // diagnostic clamp-statistics selector (see npe_tu.cpp)
	};

	NpeTuShaderRD shader;
	RID shader_version;
	RID pipeline;
	RID reactive_ubo;
	float jitter_y_sign = 1.0f;
	float base_weight = 0.5f;
	float gamma = 0.8f;
	float sharpness = 0.0f;
	HashMap<uint64_t, uint32_t> ping_state; // per render-buffers/view history ping-pong parity
	HashMap<uint64_t, Vector<Rect2>> prev_reactive_rects; // NPE: previous frame's alpha-draw rectangles
};

} // namespace RendererRD
