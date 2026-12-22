/*
 * test_x_mv_bulk_emu.cpp - the checks of test_x_mv_emu.cpp for the bulk
 * form of the ring (x_mv_ring.h with X_MV_CPASYNC = 0: lane 0 issues
 * cp.async.bulk copies that complete on one mbarrier per stage, the lanes
 * wait on its phase parity) instead of the default per-lane cp.async.
 * Shorter sweep (K 2048 and 4096, 6 CTA orders each); the mutants run in
 * test_x_mv_emu.cpp (for the default form).
 */
#define X_MV_CPASYNC 0
#define XMV_TEST_NAME "x_mv_bulk_emu"
#define XMV_FULL 0
#include "test_x_mv_emu.cpp"
