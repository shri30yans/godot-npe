#pragma once
// NPE: global change counter used to decide whether cached directional shadows are still valid.
#include <atomic>
#include <cstdint>
inline std::atomic<uint64_t> g_npe_shadow_epoch{ 0 };
inline std::atomic<bool> g_npe_dynamic_caster_seen{ false };
