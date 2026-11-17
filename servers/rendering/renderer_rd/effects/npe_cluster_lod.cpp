#include "npe_cluster_lod.h"

#include <cstring>

using namespace RendererRD;

NpeClusterLod::NpeClusterLod() {
	Vector<String> modes;
	modes.push_back("");
	shader.initialize(modes);
	shader_version = shader.version_create();
	pipeline = RD::get_singleton()->compute_pipeline_create(shader.version_get_shader(shader_version, 0));
}

NpeClusterLod::~NpeClusterLod() {
	for (KeyValue<const void *, Output> &E : outputs) {
		_free_output(E.value);
	}
	outputs.clear();
	for (KeyValue<RID, Dag> &E : dags) {
		_free_dag(E.value);
	}
	dags.clear();
	RD::get_singleton()->free_rid(pipeline);
	shader.version_free(shader_version);
}

void NpeClusterLod::_free_output(Output &p_out) {
	RD *rd = RD::get_singleton();
	rd->free_rid(p_out.uset);
	rd->free_rid(p_out.ubuf);
	rd->free_rid(p_out.cmd);
	rd->free_rid(p_out.index_array);
	rd->free_rid(p_out.index_buffer);
}

void NpeClusterLod::_free_dag(Dag &p_dag) {
	RD::get_singleton()->free_rid(p_dag.indices);
	RD::get_singleton()->free_rid(p_dag.clusters);
}

bool NpeClusterLod::set_dag(RID p_mesh, const PackedFloat32Array &p_clusters, const PackedInt32Array &p_indices) {
	ERR_FAIL_COND_V_MSG(p_clusters.is_empty() || p_clusters.size() % 17 != 0, false, "NPE cluster LOD: clusters must hold 17 floats per cluster.");
	ERR_FAIL_COND_V_MSG(p_indices.is_empty() || p_indices.size() % 3 != 0, false, "NPE cluster LOD: indices must be a triangle list.");
	const uint32_t n = p_clusters.size() / 17;
	const int32_t idx_count = p_indices.size();

	// Per cluster 4 x vec4: spheres and errors as floats; index offset and count stored as raw uint bits.
	Vector<uint8_t> cbytes;
	cbytes.resize(n * 16 * sizeof(float));
	float *w = reinterpret_cast<float *>(cbytes.ptrw());
	const float *r = p_clusters.ptr();
	uint32_t index_total = 0;
	for (uint32_t c = 0; c < n; c++) {
		const float *s = r + c * 17;
		float *d = w + c * 16;
		for (int k = 0; k < 4; k++) {
			d[k] = s[k];
			d[4 + k] = s[4 + k];
			d[8 + k] = s[8 + k];
		}
		d[12] = s[12];
		d[13] = s[13];
		const uint32_t off = uint32_t(s[15]);
		const uint32_t cnt = uint32_t(s[16]);
		ERR_FAIL_COND_V_MSG(cnt % 3 != 0 || uint64_t(off) + cnt > uint64_t(idx_count), false, "NPE cluster LOD: cluster index range is invalid.");
		memcpy(&d[14], &off, sizeof(uint32_t));
		memcpy(&d[15], &cnt, sizeof(uint32_t));
		index_total += cnt;
	}

	Vector<uint8_t> ibytes;
	ibytes.resize(idx_count * sizeof(int32_t));
	memcpy(ibytes.ptrw(), p_indices.ptr(), ibytes.size());

	Dag dag;
	dag.clusters = RD::get_singleton()->storage_buffer_create(cbytes.size(), cbytes);
	dag.indices = RD::get_singleton()->storage_buffer_create(ibytes.size(), ibytes);
	dag.cluster_count = n;
	dag.index_total = index_total;
	dag.gen = ++dag_gen_counter;

	Dag *old = dags.getptr(p_mesh);
	if (old) {
		_free_dag(*old);
	}
	dags[p_mesh] = dag;
	return true;
}

bool NpeClusterLod::has_dag(RID p_mesh) const {
	return dags.has(p_mesh);
}

void NpeClusterLod::update(const void *p_instance, RID p_mesh, const Transform3D &p_xform, const Plane *p_planes, const Vector3 &p_cam_pos, float p_proj_px, float p_tol_px, uint64_t p_frame) {
	const Dag *dag = dags.getptr(p_mesh);
	if (!dag) {
		return;
	}

	Output *out = outputs.getptr(p_instance);
	if (out && (out->mesh != p_mesh || out->gen != dag->gen)) {
		_free_output(*out);
		outputs.erase(p_instance);
		out = nullptr;
	}
	if (!out) {
		Output o;
		o.mesh = p_mesh;
		o.gen = dag->gen;
		const uint32_t total = dag->index_total;
		o.index_buffer = RD::get_singleton()->index_buffer_create(total, RD::INDEX_BUFFER_FORMAT_UINT32, Span<uint8_t>(), false, RD::BUFFER_CREATION_AS_STORAGE_BIT);
		o.index_array = RD::get_singleton()->index_array_create(o.index_buffer, 0, total);
		o.cmd = RD::get_singleton()->storage_buffer_create(5 * sizeof(uint32_t), Vector<uint8_t>(), RD::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT);
		o.ubuf = RD::get_singleton()->uniform_buffer_create(sizeof(PushParams));

		Vector<RD::Uniform> uniforms;
		RD::Uniform u0;
		u0.uniform_type = RD::UNIFORM_TYPE_STORAGE_BUFFER;
		u0.binding = 0;
		u0.append_id(dag->clusters);
		uniforms.push_back(u0);
		RD::Uniform u1;
		u1.uniform_type = RD::UNIFORM_TYPE_STORAGE_BUFFER;
		u1.binding = 1;
		u1.append_id(dag->indices);
		uniforms.push_back(u1);
		RD::Uniform u2;
		u2.uniform_type = RD::UNIFORM_TYPE_STORAGE_BUFFER;
		u2.binding = 2;
		u2.append_id(o.index_buffer);
		uniforms.push_back(u2);
		RD::Uniform u3;
		u3.uniform_type = RD::UNIFORM_TYPE_STORAGE_BUFFER;
		u3.binding = 3;
		u3.append_id(o.cmd);
		uniforms.push_back(u3);
		RD::Uniform u4;
		u4.uniform_type = RD::UNIFORM_TYPE_UNIFORM_BUFFER;
		u4.binding = 4;
		u4.append_id(o.ubuf);
		uniforms.push_back(u4);
		o.uset = RD::get_singleton()->uniform_set_create(uniforms, shader.version_get_shader(shader_version, 0), 0);

		outputs[p_instance] = o;
		out = outputs.getptr(p_instance);
	}
	out->frame = p_frame;

	PushParams pp = {};
	for (int c = 0; c < 3; c++) {
		const Vector3 col = p_xform.basis.get_column(c);
		pp.model[c * 4 + 0] = col.x;
		pp.model[c * 4 + 1] = col.y;
		pp.model[c * 4 + 2] = col.z;
		pp.model[c * 4 + 3] = 0.0f;
	}
	pp.model[12] = p_xform.origin.x;
	pp.model[13] = p_xform.origin.y;
	pp.model[14] = p_xform.origin.z;
	pp.model[15] = 1.0f;
	for (int k = 0; k < 6; k++) {
		pp.planes[k * 4 + 0] = p_planes[k].normal.x;
		pp.planes[k * 4 + 1] = p_planes[k].normal.y;
		pp.planes[k * 4 + 2] = p_planes[k].normal.z;
		pp.planes[k * 4 + 3] = p_planes[k].d;
	}
	pp.cam[0] = p_cam_pos.x;
	pp.cam[1] = p_cam_pos.y;
	pp.cam[2] = p_cam_pos.z;
	pp.cam[3] = p_proj_px;
	float smax = 0.0f;
	for (int c = 0; c < 3; c++) {
		smax = MAX(smax, p_xform.basis.get_column(c).length());
	}
	pp.p[0] = p_tol_px;
	pp.p[1] = smax;
	pp.p[2] = float(dag->cluster_count);
	pp.p[3] = 0.0f;

	RD::get_singleton()->buffer_update(out->ubuf, 0, sizeof(PushParams), &pp);
	// Reset the draw command: indexCount is reserved by the cut, instanceCount is 1.
	const uint32_t cmd_init[5] = { 0, 1, 0, 0, 0 };
	RD::get_singleton()->buffer_update(out->cmd, 0, sizeof(cmd_init), cmd_init);

	RD::ComputeListID list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(list, pipeline);
	RD::get_singleton()->compute_list_bind_uniform_set(list, out->uset, 0);
	RD::get_singleton()->compute_list_dispatch(list, (dag->cluster_count + 63) / 64, 1, 1);
	RD::get_singleton()->compute_list_end();
}

bool NpeClusterLod::get_output(const void *p_instance, uint64_t p_frame, RID &r_index_array, RID &r_cmd) const {
	const Output *out = outputs.getptr(p_instance);
	if (!out || out->frame != p_frame) {
		return false;
	}
	r_index_array = out->index_array;
	r_cmd = out->cmd;
	return true;
}

void NpeClusterLod::retire_outputs(uint64_t p_frame) {
	Vector<const void *> stale;
	for (const KeyValue<const void *, Output> &E : outputs) {
		if (E.value.frame + 60 < p_frame) {
			stale.push_back(E.key);
		}
	}
	for (const void *key : stale) {
		Output *out = outputs.getptr(key);
		_free_output(*out);
		outputs.erase(key);
	}
}
