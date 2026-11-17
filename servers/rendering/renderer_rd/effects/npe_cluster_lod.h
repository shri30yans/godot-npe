#pragma once

#include "core/math/plane.h"
#include "core/math/transform_3d.h"
#include "core/templates/hash_map.h"
#include "core/templates/vector.h"
#include "servers/rendering/renderer_rd/shaders/effects/npe_cluster_lod.glsl.gen.h"

namespace RendererRD {

// NPE: GPU cluster-DAG LOD (opt-in, rendering/npe/gpu_cluster_lod). A mesh may carry a cluster DAG: clusters of
// triangles over the mesh's surface 0 vertex array, each with a self error and a parent error (object space).
// Every frame and per instance a compute pass selects the cut (self error <= tol px < parent error px) inside
// the view frustum, compacts the selected triangles into an instance-owned index buffer and writes the
// indexCount of an indirect draw command. The Mobile forward pass draws that buffer instead of surface 0.
//
// Cluster layout (set_dag input, 17 floats per cluster):
//   [0..3] own sphere (xyz, r), [4..7] self sphere, [8..11] parent sphere (object space),
//   [12] self error, [13] parent error, [14] level, [15] index offset, [16] index count.
// Indices: triangle list over the mesh's surface 0 vertex array, ordered per cluster (offset/count).
class NpeClusterLod {
public:
	NpeClusterLod();
	~NpeClusterLod();

	// Stores (or replaces) the DAG of a mesh. Returns false on malformed input.
	bool set_dag(RID p_mesh, const PackedFloat32Array &p_clusters, const PackedInt32Array &p_indices);
	bool has_dag(RID p_mesh) const;

	// Per frame, before any draw list. Runs the cut for one instance and refreshes its index buffer and command.
	// p_planes: 6 world-space planes of the main camera. p_proj_px: pixels per unit of error at distance 1.
	void update(const void *p_instance, RID p_mesh, const Transform3D &p_xform, const Plane *p_planes, const Vector3 &p_cam_pos, float p_proj_px, float p_tol_px, uint64_t p_frame);

	// True if update() ran for this instance in p_frame. Returns the index array and indirect command to draw with.
	bool get_output(const void *p_instance, uint64_t p_frame, RID &r_index_array, RID &r_cmd) const;

	// Frees the outputs of instances that were not updated for a while (their GeometryInstance may be gone).
	void retire_outputs(uint64_t p_frame);

private:
	struct PushParams { // Matches Params in npe_cluster_lod.glsl (std140, 192 bytes).
		float model[16];
		float planes[24];
		float cam[4];
		float p[4];
	};

	struct Dag {
		RID clusters; // storage: 4 x vec4 per cluster
		RID indices; // storage: uint32 source indices
		uint32_t cluster_count = 0;
		uint32_t index_total = 0; // sum of all cluster index counts; capacity of every instance output
		uint32_t gen = 0; // bumped by set_dag(); outputs built for an older generation are rebuilt
	};

	struct Output {
		RID mesh;
		uint32_t gen = 0;
		RID index_buffer; // index buffer (uint32, index_total entries), compute-written
		RID index_array;
		RID cmd; // indirect indexed draw command: indexCount (reserved by the cut), instanceCount = 1
		RID ubuf;
		RID uset;
		uint64_t frame = 0;
	};

	void _free_output(Output &p_out);
	void _free_dag(Dag &p_dag);

	NpeClusterLodShaderRD shader;
	RID shader_version;
	RID pipeline;

	HashMap<RID, Dag> dags;
	HashMap<const void *, Output> outputs;
	uint32_t dag_gen_counter = 0;
};

} // namespace RendererRD
