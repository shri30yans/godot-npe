/**************************************************************************/
/*  npe_texture_usage.cpp                                                 */
/**************************************************************************/

#include "npe_texture_usage.h"

#include "core/math/math_funcs.h"
#include "core/math/vector4.h"
#include "core/variant/variant.h"

#include <float.h>

namespace {

struct NpeTextureEntry {
	Callable upgrade;
	int full_size = 0;
	int current_size = 0;
	int requested_size = 0; // Largest desired size already handed to the owner.
	float desired = 0.0f; // Largest texel need seen since the last update().
	bool used = false;
	bool pending = false;
};

HashMap<RID, NpeTextureEntry> entries;
bool camera_on = false;
Vector2 camera_vp;

// Instances at or behind the near plane are treated as needing full resolution.
const float NPE_NEAR_EPS = 1e-4f;
const float NPE_FULL_NEED = 1e6f;

} // namespace

void NpeTextureUsage::register_texture(const RID &p_rid, const Callable &p_upgrade, int p_full_size, int p_current_size) {
	NpeTextureEntry &e = entries[p_rid];
	e.upgrade = p_upgrade;
	e.full_size = p_full_size;
	e.current_size = p_current_size;
	e.requested_size = p_current_size;
	e.desired = 0.0f;
	e.used = false;
	e.pending = false;
}

void NpeTextureUsage::unregister_texture(const RID &p_rid) {
	entries.erase(p_rid);
}

void NpeTextureUsage::finish_upgrade(const RID &p_rid, int p_new_size) {
	NpeTextureEntry *e = entries.getptr(p_rid);
	if (!e) {
		return;
	}
	if (p_new_size > 0) {
		e->current_size = p_new_size;
	}
	e->pending = false;
}

bool NpeTextureUsage::is_active() {
	return entries.size() > 0;
}

void NpeTextureUsage::begin_camera(const Vector2 &p_viewport_px) {
	camera_on = true;
	camera_vp = p_viewport_px;
}

void NpeTextureUsage::end_camera() {
	camera_on = false;
}

bool NpeTextureUsage::camera_active() {
	return camera_on;
}

Vector2 NpeTextureUsage::camera_viewport_px() {
	return camera_vp;
}

void NpeTextureUsage::mark(const RID &p_rid, float p_texels) {
	NpeTextureEntry *e = entries.getptr(p_rid);
	if (e) {
		e->used = true;
		e->desired = MAX(e->desired, p_texels);
	}
}

float NpeTextureUsage::projected_texels(const AABB &p_aabb, const Projection &p_view_projection, const Vector2 &p_viewport_px) {
	float min_x = FLT_MAX, min_y = FLT_MAX;
	float max_x = -FLT_MAX, max_y = -FLT_MAX;
	for (int i = 0; i < 8; i++) {
		const Vector3 corner = p_aabb.get_endpoint(i);
		const Vector4 clip = p_view_projection.xform(Vector4(corner.x, corner.y, corner.z, 1.0f));
		if (clip.w <= NPE_NEAR_EPS) {
			return NPE_FULL_NEED;
		}
		const float nx = clip.x / clip.w;
		const float ny = clip.y / clip.w;
		min_x = MIN(min_x, nx);
		max_x = MAX(max_x, nx);
		min_y = MIN(min_y, ny);
		max_y = MAX(max_y, ny);
	}
	// NDC spans 2 units across the viewport.
	const float px_w = (max_x - min_x) * 0.5f * p_viewport_px.x;
	const float px_h = (max_y - min_y) * 0.5f * p_viewport_px.y;
	return MAX(px_w, px_h);
}

void NpeTextureUsage::update() {
	for (KeyValue<RID, NpeTextureEntry> &kv : entries) {
		NpeTextureEntry &e = kv.value;
		if (e.used && !e.pending && e.current_size < e.full_size && e.desired > float(e.requested_size)) {
			int desired = int(Math::ceil(e.desired));
			e.requested_size = desired;
			e.pending = true;
			if (e.upgrade.is_valid()) {
				e.upgrade.call(desired);
			} else {
				e.pending = false;
			}
		}
		e.used = false;
		e.desired = 0.0f;
	}
}

int NpeTextureUsage::get_entry_count() {
	return entries.size();
}

int NpeTextureUsage::get_pending_count() {
	int n = 0;
	for (const KeyValue<RID, NpeTextureEntry> &kv : entries) {
		if (kv.value.pending) {
			n++;
		}
	}
	return n;
}
