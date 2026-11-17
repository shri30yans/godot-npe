/**************************************************************************/
/*  npe_texture_usage.h                                                   */
/**************************************************************************/

#ifndef NPE_TEXTURE_USAGE_H
#define NPE_TEXTURE_USAGE_H

#include "core/math/aabb.h"
#include "core/math/projection.h"
#include "core/variant/callable.h"
#include "core/templates/hash_map.h"
#include "core/templates/rid.h"
#include "core/math/vector2.h"

// NPE usage-driven texture streaming (CPU approximation, main thread only).
//
// Textures that were loaded at a reduced resolution register here. While the main camera is rendered, the scene
// cull reports every visible mesh instance; for each texture referenced by its materials we record the projected
// size of the instance in texels (an estimate of how many texels the texture needs on screen). Once per frame,
// update() asks the texture owner to upgrade any texture whose estimated need exceeds what is resident.
// Textures that are never visible are never marked and therefore never upgraded.
class NpeTextureUsage {
public:
	// Called by the owner when a texture was created at a reduced size.
	// p_upgrade is invoked as upgrade(int p_desired_texels) on the main thread. The owner must later call
	// finish_upgrade() (directly or via call_deferred) to report the new resident size.
	static void register_texture(const RID &p_rid, const Callable &p_upgrade, int p_full_size, int p_current_size);
	static void unregister_texture(const RID &p_rid);
	static void finish_upgrade(const RID &p_rid, int p_new_size); // p_new_size <= 0 keeps the current size.

	static bool is_active();

	// Scene cull hooks.
	static void begin_camera(const Vector2 &p_viewport_px);
	static void end_camera();
	static bool camera_active();
	static Vector2 camera_viewport_px();
	static void mark(const RID &p_rid, float p_texels);
	static float projected_texels(const AABB &p_aabb, const Projection &p_view_projection, const Vector2 &p_viewport_px);

	// Called once per frame before the scene is culled: promotes textures based on last frame's usage.
	static void update();

	static int get_entry_count();
	static int get_pending_count();
};

#endif // NPE_TEXTURE_USAGE_H
