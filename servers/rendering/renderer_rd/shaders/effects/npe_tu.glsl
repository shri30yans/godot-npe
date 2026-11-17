#[compute]

#version 450

#VERSION_DEFINES

// NPE-TU: temporal upscaler (original design, see npe/reports/10-npe-tu-upscaler.md).
#define GROUP_SIZE 8
layout(local_size_x = GROUP_SIZE, local_size_y = GROUP_SIZE, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D color_buffer; // internal resolution, linear HDR
layout(set = 0, binding = 1) uniform sampler2D depth_buffer; // internal resolution, reversed Z (1 = near)
layout(rg16f, set = 0, binding = 2) uniform restrict readonly image2D velocity_buffer; // uv units, prev = uv + velocity
layout(set = 0, binding = 3) uniform sampler2D history_buffer; // display resolution, Karis space + log depth tag
layout(rgba16f, set = 0, binding = 4) uniform restrict writeonly image2D history_out;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D output_buffer;
// NPE stabilisation: per-pixel accumulated sample count (display resolution, ping-pong with history).
layout(r16f, set = 0, binding = 7) uniform restrict readonly image2D count_in;
layout(r16f, set = 0, binding = 8) uniform restrict writeonly image2D count_out;
// NPE: reactive rectangles (uv space, xy = min, zw = max) and feature flags. Unused slots are empty (2,2,-1,-1).
layout(std140, set = 0, binding = 6) uniform ReactiveRects {
	vec4 cur[16]; // alpha-blended draw regions of this frame
	vec4 prev[16]; // same for the previous frame, tested at the reprojected (history) position
	vec4 info; // x: depth-clip on, y: depth-clip tolerance (relative), z: reactive mask on
	vec4 dbg; // diagnostic: x: current kernel (0 gaussian, 1 nearest, 2 bilinear), y: gaussian sigma^2, z: bilinear history, w: extra sd floor
	vec4 dbg2; // diagnostic: x: clamp statistics over all 3x3 taps (1) instead of the 2x2 nearest (0); y: stabilise mode (rendering/npe/tu_stabilise_mode)
}
rr;

layout(push_constant, std430) uniform Params {
	vec2 render_size;
	vec2 display_size;
	vec2 jitter; // render pixels, y already sign-corrected on the CPU
	float z_near;
	float z_far;
	float reset;
	float base_weight;
	float gamma;
	float sharpness;
}
params;

float lin_z(float d) {
	return params.z_near * params.z_far / (params.z_near + d * (params.z_far - params.z_near));
}
vec3 to_k(vec3 c) {
	return c / (1.0 + max(max(c.r, c.g), c.b));
}
vec3 from_k(vec3 c) {
	return c / max(1.0 - max(max(c.r, c.g), c.b), 1e-3);
}
vec3 ycc(vec3 c) {
	return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
vec3 iycc(vec3 y) {
	return vec3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z);
}
bool in_rects(vec2 p, bool use_prev) {
	for (int k = 0; k < 16; k++) {
		vec4 r = use_prev ? rr.prev[k] : rr.cur[k];
		if (p.x >= r.x && p.x <= r.z && p.y >= r.y && p.y <= r.w) {
			return true;
		}
	}
	return false;
}

void main() {
	ivec2 o = ivec2(gl_GlobalInvocationID.xy);
	ivec2 od = ivec2(params.display_size);
	ivec2 id = ivec2(params.render_size);
	if (any(greaterThanEqual(o, od))) {
		return;
	}
	vec2 uv = (vec2(o) + 0.5) / params.display_size;
	vec2 rp = uv * params.render_size;
	ivec2 base = ivec2(floor(rp - 0.5 + params.jitter));

	const int kmode = int(rr.dbg.x + 0.5);
	const float sigma2 = rr.dbg.y;
	vec3 sum = vec3(0.0);
	float wsum = 0.0;
	vec3 m1 = vec3(0.0);
	vec3 m2 = vec3(0.0);
	float mn = 0.0;
	float z_closest = 0.0; // reversed Z: larger = closer
	ivec2 z_pos = base;
	// NPE: 3x3 footprint = nearest 2x2 plus the closer outer tap per axis (4x4 outer taps carry <5% weight).
	vec2 fr = rp - 0.5 + params.jitter - vec2(base);
	ivec2 oo = ivec2(fr.x < 0.5 ? -1 : 2, fr.y < 0.5 ? -1 : 2);
	for (int jj = 0; jj < 3; jj++) {
		for (int ii = 0; ii < 3; ii++) {
			int i = ii < 2 ? ii : oo.x;
			int j = jj < 2 ? jj : oo.y;
			ivec2 q = clamp(base + ivec2(i, j), ivec2(0), id - 1);
			vec2 d = vec2(base + ivec2(i, j)) + 0.5 - params.jitter - rp;
			float w;
			if (kmode == 1) {
				w = (abs(d.x) <= 0.5 && abs(d.y) <= 0.5) ? 1.0 : 0.0;
			} else if (kmode == 2) {
				w = max(1.0 - abs(d.x), 0.0) * max(1.0 - abs(d.y), 0.0);
			} else {
				w = exp(-dot(d, d) / (2.0 * sigma2));
			}
			vec3 c = to_k(max(texelFetch(color_buffer, q, 0).rgb, vec3(0.0)));
			sum += c * w;
			wsum += w;
			if ((i >= 0 && i <= 1 && j >= 0 && j <= 1) || rr.dbg2.x > 0.5) {
				vec3 y = ycc(c);
				m1 += y;
				m2 += y * y;
				mn += 1.0;
			}
			float dz = texelFetch(depth_buffer, q, 0).x;
			if (dz > z_closest) {
				z_closest = dz;
				z_pos = q;
			}
		}
	}
	vec3 cur = sum / max(wsum, 1e-5);
	vec3 mu = m1 / mn;
	vec3 sd = sqrt(max(m2 / mn - mu * mu, vec3(0.0))) + vec3(0.004, 0.002, 0.002) + vec3(rr.dbg.w);

	vec2 mv = imageLoad(velocity_buffer, z_pos).xy;
	vec2 puv = uv + mv;
	float z_cur = lin_z(max(z_closest, 1e-7));

	float w_cur = 1.0;
	vec3 out_k = cur;
	float a_out = log2(z_cur) * 0.1;
	// NPE stabilise modes (rendering/npe/tu_stabilise_mode -> rr.dbg2.y; 0 = shipped path, arithmetic unchanged):
	//   1 count:   per-pixel accumulated sample count N (count texture). History weight = (1 + clip + speed) / N,
	//              N capped at 1/base_weight, so the floor equals base_weight and a clamp hit is scaled by 1/N.
	//   2 histvar: clamp box widened to max(sd, std of the history's own 3x3 neighbourhood at the reprojected texel).
	//   3 floor:   clamp sd floored in quadrature, sqrt(sd^2 + 0.02^2), so a near-zero sd on an aliased edge does not saturate the clip.
	//   4 count + histvar.
	const int smode = int(rr.dbg2.y + 0.5);
	const float n_cap = 1.0 / max(params.base_weight, 1e-3);
	bool on_screen = all(greaterThan(puv, vec2(0.0))) && all(lessThan(puv, vec2(1.0)));
	ivec2 ti = clamp(ivec2(floor(puv * params.display_size - 0.5)), ivec2(0), od - 1);
	float n_new = 1.0;
	if (params.reset < 0.5 && on_screen) {
		vec2 pp = puv * params.display_size;
		vec2 tc = floor(pp - 0.5) + 0.5;
		vec2 f = pp - tc;
		vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
		vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
		vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
		vec2 w3 = f * f * (-0.5 + 0.5 * f);
		vec2 w12 = w1 + w2;
		vec2 off12 = w2 / w12;
		vec2 t0 = (tc - 1.0) / params.display_size;
		vec2 t3 = (tc + 2.0) / params.display_size;
		vec2 t12 = (tc + off12) / params.display_size;
		vec4 h;
		if (rr.dbg.z > 0.5) {
			h = textureLod(history_buffer, puv, 0.0); // diagnostic: hardware bilinear history
		} else {
			h = textureLod(history_buffer, vec2(t12.x, t0.y), 0.0) * (w12.x * w0.y) +
					textureLod(history_buffer, vec2(t0.x, t12.y), 0.0) * (w0.x * w12.y) +
					textureLod(history_buffer, vec2(t12.x, t12.y), 0.0) * (w12.x * w12.y) +
					textureLod(history_buffer, vec2(t3.x, t12.y), 0.0) * (w3.x * w12.y) +
					textureLod(history_buffer, vec2(t12.x, t3.y), 0.0) * (w12.x * w3.y);
			h /= (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
		}
		float hz = textureLod(history_buffer, puv, 0.0).a;
		float dz_rel = abs(exp2(hz * 10.0) - z_cur) / z_cur;
		float depth_ok = 1.0 - smoothstep(0.03, 0.10, dz_rel);

		vec3 hy = ycc(max(h.rgb, vec3(0.0)));
		vec3 dir = hy - mu;
		vec3 sd_c = sd;
		if (smode == 2 || smode == 4) {
			vec3 hm1 = vec3(0.0);
			vec3 hm2 = vec3(0.0);
			for (int bj = -1; bj <= 1; bj++) {
				for (int bi = -1; bi <= 1; bi++) {
					vec3 yh = ycc(max(texelFetch(history_buffer, clamp(ti + ivec2(bi, bj), ivec2(0), od - 1), 0).rgb, vec3(0.0)));
					hm1 += yh;
					hm2 += yh * yh;
				}
			}
			vec3 hmu = hm1 / 9.0;
			sd_c = max(sd, sqrt(max(hm2 / 9.0 - hmu * hmu, vec3(0.0))));
		} else if (smode == 3) {
			sd_c = sqrt(sd * sd + vec3(0.02 * 0.02));
		}
		vec3 clipped = hy;
		vec3 ex = max(abs(dir) / max(params.gamma * sd_c, vec3(1e-5)), vec3(1e-5));
		float mx = max(ex.x, max(ex.y, ex.z));
		if (mx > 1.0) {
			clipped = mu + dir / mx;
		}
		float clip_dist = clamp(length(hy - clipped) / (length(sd_c) + 1e-3), 0.0, 1.0);
		float speed = length(mv * params.display_size);
		// NPE variance-adaptive history (opt-in, rr.info.w = rendering/npe/tu_static_adapt, default 0 = off):
		// where the neighbourhood is high-variance but nothing moves (still camera, zero velocity), the
		// clamp-driven part of the current-frame weight is suppressed. Such variance is sub-pixel sampling
		// of static content, so the clamp rejects history that is actually correct and flickers.
		float s_static = 0.0;
		if (rr.info.w > 0.0) {
			float still = 1.0 - smoothstep(0.02, 0.25, speed);
			float busy = smoothstep(0.02, 0.2, sd.x);
			s_static = clamp(rr.info.w, 0.0, 1.0) * still * busy;
		}
		float clip_term = 0.5 * clip_dist * (1.0 - s_static);
		float speed_term = 0.10 * clamp(speed, 0.0, 1.0);
		if (smode == 1 || smode == 4) {
			n_new = min(imageLoad(count_in, ti).r + 1.0, n_cap);
			w_cur = (1.0 + clip_term + speed_term) / n_new;
		} else {
			w_cur = params.base_weight + clip_term + speed_term;
		}
		w_cur = mix(1.0, clamp(w_cur, params.base_weight, 1.0), depth_ok);
		n_new = mix(1.0, n_new, depth_ok);
		// NPE depth-clip (opt-in, rendering/npe/tu_depth_clip): reject history whose reprojected depth
		// disagrees with the depth of this output pixel's own surface by more than a relative tolerance.
		// Uses the pixel's own depth, not the closest 3x3 sample (z_closest), which hides revealed background
		// next to a near occluder.
		if (rr.info.x > 0.5) {
			ivec2 sp = clamp(ivec2(floor(rp)), ivec2(0), id - 1);
			float z_self = lin_z(max(texelFetch(depth_buffer, sp, 0).x, 1e-7));
			float hz_lin = exp2(hz * 10.0);
			if (abs(hz_lin - z_self) > rr.info.y * z_self) {
				w_cur = 1.0;
				n_new = 1.0;
			}
		}
		// NPE reactive mask (opt-in): alpha-blended draw regions of this frame, and of the previous
		// frame at the history position (the trail left behind by a moving blended object), take the current sample only.
		if (rr.info.z > 0.5 && (in_rects(uv, false) || in_rects(puv, true))) {
			w_cur = 1.0;
			n_new = 1.0;
		}
		out_k = mix(iycc(clipped), cur, w_cur);
		a_out = mix(a_out, h.a, 0.5 * (1.0 - w_cur));
	}
	imageStore(history_out, o, vec4(out_k, a_out));
	imageStore(count_out, o, vec4(n_new, 0.0, 0.0, 0.0));
	if (params.sharpness <= -1.0) { // debug: r,g = velocity in display pixels /8 + 0.5 ; b = w_cur
		imageStore(output_buffer, o, vec4(mv * params.display_size * 0.125 + 0.5, w_cur, 1.0));
		return;
	}
	vec3 sharp = out_k + params.sharpness * (out_k - iycc(mu)) * (1.0 - w_cur);
	imageStore(output_buffer, o, vec4(from_k(max(sharp, vec3(0.0))), 1.0));
}
