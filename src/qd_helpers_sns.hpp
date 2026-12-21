// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Visibility regions at the TRP: the stochastic model of spatial non-stationarity of TR 38.901 v19.5.0 clause
// 7.6.14.1.3. Drawing the regions (ssf_rays) and the element amplitudes sqrt(alpha) (gbsm_channel).
//
// Region of one ray, 4 values (gbsm_rays::vis_region): [0] azimuth of the visible side in [rad] (GCS), [1] vertical
// side (+1 upper, -1 lower), [2] a/W, [3] b/H. A cluster that is not affected has a/W = b/H = 1 (alpha = 1 everywhere).
// The region is stored relative to the array size and to the direction of the cluster, so the same region applies to
// every array (e.g. the sectors of a site): each array maps the visible side to its own horizontal and vertical axes.

#ifndef qd_helpers_sns_hpp
#define qd_helpers_sns_hpp

#include "qd_helpers_arrayant.hpp"
#include "qd_helpers_shared.hpp"

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <vector>

// Roll-off factor C of Table 7.6.14.1.2-3, the same for all scenarios
constexpr double qd_sns_C = 13.0;

// SNS columns of the shared "cluster" set for N NLOS clusters: 4 per NLOS cluster, 4 for LOS, 1 for Pr_sns.
// Column layout from the first SNS column s0 = 10·N of the set (qd_gbsm_sns_col): x_n at s0 + n, delta_n at
// s0 + N + n, the draw of a at s0 + 2·N + n, the corner at s0 + 3·N + n for NLOS cluster n; the same four for LOS at
// s0 + 4·N to s0 + 4·N + 3; Pr_sns at s0 + 4·N + 4. All Uniform(0, 1) except delta (Normal(0, 1)).

// Whether a cluster is affected (Step I): x < Pr_sns with Pr_sns from the normal N(mu, sigma^2) truncated to [0, 1] and
// drawn from the uniform value u by the inverse CDF. Both sides are compared through the CDF, which is exact and needs
// no inverse: x < Pr  <=>  Phi((x - mu)/sigma) < Phi(-mu/sigma) + u·(Phi((1 - mu)/sigma) - Phi(-mu/sigma)), x in [0, 1];
// sigma = 0 gives Pr = mu clipped to [0, 1]
// Used by:
// - qd_helpers_sns.hpp (qd_sns_regions)
static inline bool qd_sns_affected(double x, double u, double mu, double sigma)
{
    if (!(sigma > 0.0))
        return x < std::min(std::max(mu, 0.0), 1.0);
    auto cdf = [](double v) { return 0.5 * std::erfc(-v / std::sqrt(2.0)); };
    const double lo = cdf(-mu / sigma), hi = cdf((1.0 - mu) / sigma);
    return cdf((x - mu) / sigma) < lo + u * (hi - lo);
}

// Scenario parameters of the model (Tables 7.6.14.1.2-1 and -2)
struct qd_sns_par
{
    double mu = 0.0, sigma = 0.0, A = 0.0, B = 0.0, R = 0.0, delta_std = 0.0;
};

// Regions of the clusters of one link at one frequency
// - P [n_cl]: cluster powers (linear; LOS as an additional cluster with its K-factor share, sub-clusters summed);
//   aod [n_cl]: departure azimuth of each cluster in [rad]; rnd [n_cl, 4]: x_n, delta_n, the draw of a, the corner
//   (columns as in the set); u_pr: the uniform value of Pr_sns
// - Writes the region of each cluster to reg [4, n_cl]
// Used by:
// - ssf_rays.cpp (ssf_rays)
static inline void qd_sns_regions(const qd_sns_par &p, const arma::vec &P, const arma::vec &aod, const arma::mat &rnd,
                                  double u_pr, arma::mat &reg)
{
    const arma::uword n = P.n_elem;
    reg.set_size(4, n);
    double p_max = 0.0;
    for (arma::uword i = 0; i < n; ++i)
        p_max = std::max(p_max, P(i));
    for (arma::uword i = 0; i < n; ++i)
    {
        double *r = reg.colptr(i);
        r[0] = 0.0, r[1] = 1.0, r[2] = 1.0, r[3] = 1.0;
        if (!qd_sns_affected(rnd(i, 0), u_pr, p.mu, p.sigma)) // Step I: not affected
            continue;
        // Step II: V = A·exp(-(max P - P_n)/R) + B + delta, P in dB; A = 0 (InH, InF) drops the term; V in [0, 1]
        double V = p.B + p.delta_std * rnd(i, 1);
        if (p.A != 0.0 && p.R > 0.0 && P(i) > 0.0 && p_max > 0.0)
            V += p.A * std::exp(-10.0 * std::log10(p_max / P(i)) / p.R);
        V = std::min(std::max(V, 0.0), 1.0);
        const double aw = V + (1.0 - V) * rnd(i, 2); // a/W ~ U(V, 1)
        r[2] = aw;
        r[3] = aw > 0.0 ? std::min(V / aw, 1.0) : 0.0; // b/H = V / (a/W)
        // Corner: one uniform value gives two independent equiprobable bits; horizontal: left (+90 deg) or right
        // (-90 deg) of the departure direction of the cluster; vertical: upper or lower part
        const double uc = rnd(i, 3);
        const bool left = uc < 0.5, upper = std::fmod(2.0 * uc, 1.0) < 0.5;
        r[0] = std::remainder(aod(i) + (left ? 1.5707963267948966 : -1.5707963267948966), 6.283185307179586);
        r[1] = upper ? 1.0 : -1.0;
    }
}

// Element amplitudes sqrt(alpha) of eq. (7.6-58) for the regions of the paths, one array, one orientation
// - pos [3, n_el]: element positions (local); R [9]: rotation matrix local -> GCS of the array orientation (column-major)
// - reg [4, n_path]: region of each path (vis_region); writes amp [n_el, n_path]
// - Axes: horizontal = direction of the largest horizontal spread (qd_arrayant_axes), vertical = local z; W, H their
//   spans. The visible side of a region maps to the end of the horizontal axis that points to its azimuth (projection
//   in the GCS; a tie takes the upper end) and to the end of the vertical axis on its vertical side
// Used by:
// - gbsm_channel.cpp (gbsm_channel)
static inline void qd_sns_amplitudes(const arma::mat &pos, double ux, double uy, double h_lo, double h_hi, double v_lo,
                                     double v_hi, const double *R, const arma::mat &reg, arma::mat &amp)
{
    const arma::uword n_el = pos.n_cols, n_path = reg.n_cols;
    amp.ones(n_el, n_path);
    const double W = h_hi - h_lo, H = v_hi - v_lo;
    // Horizontal axis and vertical axis in the GCS
    const double gx = R[0] * ux + R[3] * uy, gy = R[1] * ux + R[4] * uy; // R·[ux, uy, 0], x and y
    const double gz_up = R[8];                                            // z of R·[0, 0, 1]
    std::vector<double> h(n_el), v(n_el);
    for (arma::uword e = 0; e < n_el; ++e)
        h[e] = ux * pos(0, e) + uy * pos(1, e), v[e] = pos(2, e);
    for (arma::uword j = 0; j < n_path; ++j)
    {
        const double *r = reg.colptr(j);
        if (r[2] >= 1.0 && r[3] >= 1.0)
            continue;
        const bool hi_h = gx * std::cos(r[0]) + gy * std::sin(r[0]) >= 0.0;
        const bool hi_v = gz_up * r[1] >= 0.0;
        const double a = r[2] * W, b = r[3] * H;
        const double x0 = hi_h ? h_hi : h_lo, xa = hi_h ? h_hi - a : h_lo + a, xA = hi_h ? h_lo : h_hi;
        const double y0 = hi_v ? v_hi : v_lo, yb = hi_v ? v_hi - b : v_lo + b, yB = hi_v ? v_lo : v_hi;
        const double D = std::hypot(xA - xa, yB - yb);
        if (!(D > 0.0)) // The region covers the array
            continue;
        const double tol = 1e-12 * (W + H);
        double *A = amp.colptr(j);
        for (arma::uword e = 0; e < n_el; ++e)
        {
            const bool in_x = std::abs(h[e] - x0) <= a + tol, in_y = std::abs(v[e] - y0) <= b + tol;
            double dist = 0.0;
            if (in_x && in_y)
                continue;
            else if (!in_x && in_y)
                dist = std::abs(h[e] - xa);
            else if (in_x && !in_y)
                dist = std::abs(v[e] - yb);
            else
                dist = std::hypot(h[e] - xa, v[e] - yb);
            A[e] = std::exp(-0.5 * qd_sns_C * dist / D); // sqrt(alpha)
        }
    }
}

// Regions of the cluster slots of one link at one frequency (ssf_rays slot layout: 0 LOS, 1 GR if G = 1, then the N
// NLOS clusters); the GR slot takes the region of the LOS slot
// - P [n_slot], aod [n_slot]: slot powers (linear) and departure azimuths in [rad]; rnd: shared "cluster" set
//   [n_link, 14·N + 5], row l, its SNS columns from s0
// - Writes reg [4, n_slot]
// Used by:
// - ssf_rays.cpp (ssf_rays)
static inline void qd_sns_link_regions(const qd_sns_par &p, const arma::vec &P, const arma::vec &aod, arma::uword G,
                                       arma::uword N, const arma::mat &rnd, arma::uword s0, arma::uword l, arma::mat &reg)
{
    const arma::uword n_slot = 1 + G + N, n_cl = N + 1; // clusters: LOS and the NLOS clusters
    arma::vec Pc(n_cl), ac(n_cl);
    arma::mat rc(n_cl, 4);
    Pc(0) = P(0) + (G == 1 ? P(1) : 0.0), ac(0) = aod(0); // LOS: the whole K-factor share (the GR ray takes part of it)
    for (int j = 0; j < 4; ++j)
        rc(0, j) = rnd(l, s0 + 4 * N + j);
    for (arma::uword n = 0; n < N; ++n)
    {
        Pc(1 + n) = P(1 + G + n), ac(1 + n) = aod(1 + G + n);
        for (arma::uword j = 0; j < 4; ++j)
            rc(1 + n, j) = rnd(l, s0 + j * N + n);
    }
    arma::mat r;
    qd_sns_regions(p, Pc, ac, rc, rnd(l, s0 + 4 * N + 4), r);
    reg.set_size(4, n_slot);
    reg.col(0) = r.col(0);
    if (G == 1)
        reg.col(1) = r.col(0);
    for (arma::uword n = 0; n < N; ++n)
        reg.col(1 + G + n) = r.col(1 + n);
}

// Complex Tx element gains sqrt(alpha) of the paths of one link for one array and one orientation, the input
// tx_element_gain of get_channels_planar / get_channels_spherical
// - pos [3, n_el] element positions (empty: all at the origin, alpha = 1); orientation [3] (bank, tilt, heading) in
//   [rad]; reg [4, n_path] the regions of the paths; frame [3, n] the element positions that set the axes and spans
//   (nullptr: pos), e.g. those of the full array when pos holds the elements of one port
// - Returns false and leaves G empty if every path is seen by all elements; else G [n_el, n_path]. A path with the
//   region of the path before it (the rays of a cluster) reuses its evaluation
// Used by:
// - gbsm_channel.cpp (gbsm_channel)
template <typename dtype>
static inline bool qd_sns_tx_gain(const arma::Mat<dtype> &pos_in, arma::uword n_el, const double *orientation,
                                  const arma::mat &reg, arma::cx_mat &G, const arma::mat *frame = nullptr)
{
    G.reset();
    const arma::uword n_path = reg.n_cols;
    bool any = false;
    for (arma::uword j = 0; j < n_path && !any; ++j)
        any = reg(2, j) < 1.0 || reg(3, j) < 1.0;
    if (!any || pos_in.n_cols != n_el || n_el == 0)
        return false;
    const arma::mat pos = arma::conv_to<arma::mat>::from(pos_in);
    double ux, uy, h_lo, h_hi, v_lo, v_hi;
    qd_arrayant_axes(frame != nullptr ? *frame : pos, ux, uy, h_lo, h_hi, v_lo, v_hi);
    if (h_hi - h_lo <= 0.0 && v_hi - v_lo <= 0.0) // A point array: all elements see all paths
        return false;
    double R[9];
    qd_rotation_matrix(orientation, R);
    G.set_size(n_el, n_path);
    long long last = -1; // the last path with an evaluated region (the rays of a cluster are adjacent)
    arma::mat amp;
    for (arma::uword j = 0; j < n_path; ++j)
    {
        const double *r = reg.colptr(j);
        if (r[2] >= 1.0 && r[3] >= 1.0)
        {
            G.col(j).ones();
            continue;
        }
        if (last >= 0)
        {
            const double *q = reg.colptr((arma::uword)last);
            if (q[0] == r[0] && q[1] == r[1] && q[2] == r[2] && q[3] == r[3])
            {
                G.col(j) = G.col((arma::uword)last);
                continue;
            }
        }
        qd_sns_amplitudes(pos, ux, uy, h_lo, h_hi, v_lo, v_hi, R, reg.cols(j, j), amp);
        G.col(j) = arma::cx_vec(amp.col(0), arma::vec(n_el, arma::fill::zeros));
        last = (long long)j;
    }
    return true;
}

#endif
