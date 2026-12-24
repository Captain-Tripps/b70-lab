// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Captain-Tripps - https://github.com/Captain-Tripps/b70-lab
// Written for a SYCL port of Project Maya's ds4 engine (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors; Copyright (c) 2026 Niko1221 and the Strata contributors). See LICENSE and LICENSES/ in the repo.
// If you reuse this, keep this notice and please link the repo.
//
// ds4_busy_api.inc - ds4_busy.inc for the model file (outside the unnamed namespace)
bool busy_fits(int tg, int td, int D, int FF) {
    return tg == kIQ1_ST && D == 5120 && (td == kIQ1_SE || td == kIQ2_XE ? FF == kSeCols : (td == kIQ1_S || td == kIQ2_XXS) && (FF == 512 || FF == 768));
}
bool busy_gate_up(const std::vector<BusyEnt>& e, const uint16_t* x, int rows, int D, int FF, size_t t0, size_t t1, float limit, uint16_t* h,
                  dpct::queue_ptr s) {
    const BusyEnt* d = xb::put_ents(e, s);
    if (d == nullptr) return false;
    xb::gate_up(d, (int) e.size(), x, rows, D, FF, t0, t1, limit, h, s);
    return true;
}
bool busy_down(const std::vector<BusyEnt>& e, const uint16_t* h, int rows, int FF, int td, size_t t2, float* y, dpct::queue_ptr s) {
    const BusyEnt* d = xb::put_ents(e, s);
    if (d == nullptr) return false;
    if (td == kIQ2_XE) xb::down2<2, 1, 8, true, true>(d, (int) e.size(), h, rows, t2, y, s);
    else if (td == kIQ2_XXS && FF == 768) xb::down2<3, 1, 8, false, true>(d, (int) e.size(), h, rows, t2, y, s);
    else if (td == kIQ2_XXS) xb::down2<2, 1, 8, false, true>(d, (int) e.size(), h, rows, t2, y, s);
    else if (FF == kSeCols) xb::down2<2, 1, 8, true>(d, (int) e.size(), h, rows, t2, y, s);
    else if (FF == 768) xb::down2<3, 1, 8>(d, (int) e.size(), h, rows, t2, y, s);
    else xb::down2<2, 1, 8>(d, (int) e.size(), h, rows, t2, y, s);
    return true;
}
void busy_init(dpct::queue_ptr s) { (void) xb::put_ents({}, s); (void) xb::code_table(*s); if (xb::tab16()) { (void) xb::eight_table(*s); (void) xb::half_table(*s); } }
