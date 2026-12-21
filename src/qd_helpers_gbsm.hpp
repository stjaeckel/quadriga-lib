// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Helpers shared by the sources of the geometry-based stochastic model functions (quadriga_gbsm.hpp)
//
// Units: positions in [m], rows {x, y, z}; carrier frequencies in [Hz].
//
// LSP order of the mean / std values and of the cross-correlation matrix: 0 DS, 1 KF, 2 SF, 3 ASD, 4 ASA, 5 ESD,
// 6 ESA, 7 XPR. Units of mean and std: DS in log10(s); ASD, ASA, ESD, ESA in log10(deg); KF, SF, XPR in dB.

#ifndef qd_helpers_gbsm_hpp
#define qd_helpers_gbsm_hpp

#include "qd_helpers_shared.hpp"

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Magnitudes a_k of the ray offsets of TR 38.901 Table 7.5-3 (TR ray 2k - 1: +a_k, ray 2k: -a_k), per unit rms
// cluster spread
static const double qd_table_7_5_3[10] = {0.0447, 0.1413, 0.2492, 0.3715, 0.5129,
                                          0.6797, 0.8844, 1.1481, 1.5195, 2.1551};

// Positions as [3, n] on the memory of 'pos', without a copy: [1, 3] (one item) becomes [3, 1], a matrix without
// elements [3, 0] (no items); any other size is kept and left to qd_gbsm_check_links
// Used by:
// - gbsm_channel.cpp
// - lsp_generate.cpp
// - path_loss.cpp
// - gbsm_phases.cpp
// - qd_helpers_gbsm.hpp
// - ssf_clusters.cpp
// - ssf_rays.cpp
static inline arma::mat qd_gbsm_cols(const arma::mat &pos)
{
    if (pos.n_elem == 0)
        return arma::mat(3, 0);
    const arma::uword n_rows = (pos.n_rows == 1 && pos.n_cols == 3) ? 3 : pos.n_rows;
    return arma::mat(const_cast<double *>(pos.memptr()), n_rows, pos.n_elem / n_rows, false, true);
}

// Number of links of 'rx_pos' as the GBSM functions count them: the columns after qd_gbsm_cols; output sizes of
// the wrappers
// Used by:
// - api_mex/gbsm_draw.cpp
// - api_mex/lsp_generate.cpp
// - api_mex/path_loss.cpp
// - api_mex/ssf_clusters.cpp
// - api_mex/ssf_rays.cpp
// - api_python/qpy_gbsm_phases.cpp
// - api_python/qpy_large_scale.cpp
// - api_python/qpy_ssf.cpp
static inline arma::uword qd_gbsm_n_link(const arma::mat &rx_pos)
{
    return qd_gbsm_cols(rx_pos).n_cols;
}

// Common validation of the link positions after qd_gbsm_cols, in this order: 3 rows of rx_pos and tx_pos, columns
// of tx_pos 1 or n_link (when both are given), finite rx_pos and tx_pos; throws std::invalid_argument
// - nullptr skips the checks of that argument
// Used by:
// - lsp_generate.cpp (lsp_generate)
// - path_loss.cpp (path_loss)
// - gbsm_phases.cpp (gbsm_init, gbsm_draw)
// - ssf_clusters.cpp (ssf_clusters)
// - ssf_rays.cpp (ssf_rays)
static inline void qd_gbsm_check_links(const arma::mat *tx_pos, const arma::mat *rx_pos)
{
    if (rx_pos != nullptr && rx_pos->n_rows != 3)
        throw std::invalid_argument("Input 'rx_pos' must have 3 rows.");
    if (tx_pos != nullptr && tx_pos->n_rows != 3)
        throw std::invalid_argument("Input 'tx_pos' must have 3 rows.");
    if (rx_pos != nullptr && tx_pos != nullptr && tx_pos->n_cols != 1 && tx_pos->n_cols != rx_pos->n_cols)
        throw std::invalid_argument("Number of columns in 'tx_pos' must be 1 or match the number of columns in "
                                    "'rx_pos'.");
    if (rx_pos != nullptr && !rx_pos->is_finite())
        throw std::invalid_argument("Input 'rx_pos' must be finite.");
    if (tx_pos != nullptr && !tx_pos->is_finite())
        throw std::invalid_argument("Input 'tx_pos' must be finite.");
}

// The methods of the GBSM chain as flags: tr = "38.901" or "38.901_LB" (clusters per frequency), mf = "38.901_MF" or
// "38.901_MF_LB" (TR 38.901 clause 7.6.5.1), qd = "quadriga", lb = one of the _LB methods (clause 7.6.2.2); any other
// string throws std::invalid_argument naming the input 'name'; qd_gbsm_method_known checks without throwing
// Used by:
// - gbsm_paths2rays.cpp (qd_gbsm_method)
// - layout_pipeline.cpp (both)
// - gbsm_rays.cpp (qd_gbsm_method_known)
// - ssf_clusters.cpp, ssf_rays.cpp (qd_gbsm_method)
static inline bool qd_gbsm_method_known(const std::string &method)
{
    return method == "38.901" || method == "38.901_MF" || method == "38.901_LB" || method == "38.901_MF_LB" || method == "quadriga";
}
struct qd_gbsm_method_t
{
    bool tr = false, mf = false, qd = false, lb = false;
};
static inline qd_gbsm_method_t qd_gbsm_method(const std::string &method, const std::string &name = "method")
{
    qd_gbsm_method_t m;
    m.lb = method == "38.901_LB" || method == "38.901_MF_LB";
    m.tr = method == "38.901" || method == "38.901_LB";
    m.mf = method == "38.901_MF" || method == "38.901_MF_LB";
    m.qd = method == "quadriga";
    if (!qd_gbsm_method_known(method))
        throw std::invalid_argument("Input '" + name +
                                    "' must be '38.901', '38.901_MF', '38.901_LB', '38.901_MF_LB' or 'quadriga'.");
    return m;
}

// Azimuth in [rad] wrapped to [-pi, pi)
// Used by:
// - qd_helpers_channel.cpp (qd_link_level_cdl)
// - ssf_clusters.cpp (qd_ssf_tr, qd_ssf_mf and 2 more)
// - ssf_rays.cpp (ssf_rays)
static inline double qd_gbsm_wrap(double x)
{
    const double pi = arma::datum::pi;
    return x - 2.0 * pi * std::floor((x + pi) / (2.0 * pi));
}

// Zenith angle in [deg] to elevation in [rad]: wrapped to [0, 360), [180, 360) -> 360 - t (TR 38.901 clause 7.5
// step 7), elevation = 90 - zenith
// Used by:
// - ssf_clusters.cpp (qd_ssf_tr, qd_ssf_mf)
// - ssf_rays.cpp (ssf_rays)
static inline double qd_gbsm_elev(double t)
{
    t -= 360.0 * std::floor(t / 360.0);
    return (90.0 - (t > 180.0 ? 360.0 - t : t)) * arma::datum::pi / 180.0;
}

// Validation of the carrier frequencies in [Hz]: not empty, finite and > 0; throws std::invalid_argument
// Used by:
// - gbsm_paths2rays.cpp
// - los_probability.cpp
// - lsp_generate.cpp
// - o2i_loss.cpp
// - path_loss.cpp
// - gbsm_phases.cpp
// - ssf_rays.cpp
static inline void qd_gbsm_check_fc(const arma::vec &center_freq)
{
    if (center_freq.n_elem == 0)
        throw std::invalid_argument("Input 'center_freq' cannot be empty.");
    for (arma::uword k = 0; k < center_freq.n_elem; ++k)
        if (!(std::isfinite(center_freq[k]) && center_freq[k] > 0.0))
            throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");
}

// True if all values of the ground permittivity are finite with real part >= 1 and imaginary part <= 0
// Used by:
// - gbsm_paths2rays.cpp (gbsm_paths2rays)
// - gbsm_rays.cpp (gbsm_rays::is_valid)
// - qd_helpers_gbsm.hpp (qd_gbsm_check_gr)
template <typename T>
static inline bool qd_gbsm_gr_eps_ok(const T &gr_eps)
{
    return gr_eps.is_finite() && !arma::any(arma::vectorise(arma::real(gr_eps)) < 1.0) &&
           !arma::any(arma::vectorise(arma::imag(gr_eps)) > 0.0);
}

// Validation of the ground permittivity for 'GR_enabled' (ssf_clusters, ssf_rays): [n_link, n_freq], values as
// qd_gbsm_gr_eps_ok, and z >= 0 for the positions tx / rx ([3, n]); empty is allowed for zero links
// Used by:
// - ssf_clusters.cpp (ssf_clusters)
// - ssf_rays.cpp (ssf_rays)
static inline void qd_gbsm_check_gr(const arma::cx_mat &gr_eps, arma::uword n_link, arma::uword n_freq,
                                    const arma::mat &tx, const arma::mat &rx)
{
    if (gr_eps.empty() && n_link > 0)
        throw std::invalid_argument("Input 'gr_eps' is required when 'GR_enabled' is set.");
    if (!gr_eps.empty() && (gr_eps.n_rows != n_link || gr_eps.n_cols != n_freq))
        throw std::invalid_argument("Input 'gr_eps' must have size [n_link, n_freq].");
    if (!qd_gbsm_gr_eps_ok(gr_eps))
        throw std::invalid_argument("Ground permittivity 'gr_eps' must be finite, with real part >= 1 and imaginary part <= 0.");
    if (n_link > 0 && (arma::any(rx.row(2) < 0.0) || arma::any(tx.row(2) < 0.0)))
        throw std::invalid_argument("Ground reflection requires z >= 0 in 'tx_pos' and 'rx_pos'.");
}

// Column layout of the shared "cluster" set (gbsm_draw set table) for N NLOS clusters: 14·N + 5 columns; 0 to 9·N - 1
// the cluster values (ssf_clusters), 9·N to 10·N - 1 the near-field uniforms (ssf_rays "nearfield", TR 38.901 clause
// 7.6.13), from 10·N the 4·N + 5 columns of the visibility regions (ssf_rays "sns", clause 7.6.14.1.3)
// Used by:
// - gbsm_phases.cpp (qd_gbsm_n_gen, qd_gbsm_gen_cluster)
// - ssf_clusters.cpp (ssf_clusters)
// - ssf_rays.cpp (ssf_rays)
static inline arma::uword qd_gbsm_cluster_cols(arma::uword N) { return 14 * N + 5; }
static inline arma::uword qd_gbsm_nf_col(arma::uword N) { return 9 * N; }
static inline arma::uword qd_gbsm_sns_col(arma::uword N) { return 10 * N; }

// Counts of the ray level of a completed scenpar (output of scenpar_validate; a missing key throws
// std::out_of_range): N = NumClusters - 1 NLOS clusters, M = NumSubPaths rays per cluster, G = 1 if GR_enabled > 0
// else 0, n_ray = 1 + G + N·M rays per link (LOS, GR, then ray m of cluster n at 1 + G + n·M + m) and
// n_gen = 14·N·M + N generators of a "ray" set
// Used by:
// - gbsm_phases.cpp (qd_gbsm_n_gen, qd_gbsm_gen_ray)
// - ssf_rays.cpp (ssf_rays)
// - api_mex/ssf_rays.cpp
// - api_python/qpy_ssf.cpp (ssf_rays)
static inline void qd_gbsm_ray_layout(const std::unordered_map<std::string, double> &sp, arma::uword &N,
                                      arma::uword &M, arma::uword &G, arma::uword &n_ray, arma::uword &n_gen)
{
    N = (arma::uword)sp.at("NumClusters") - 1;
    M = (arma::uword)sp.at("NumSubPaths");
    G = (sp.at("GR_enabled") > 0.0) ? 1 : 0;
    n_ray = 1 + G + N * M;
    n_gen = 14 * N * M + N;
}

// Cluster delay spread c_DS in [s] of a completed scenpar at the frequency 'fc' in [Hz] (TR 38.901 Table 7.5-6):
// 3.91 ns if PerClusterDS = 0 (no value in the TR), else
// max(PerClusterDS_min, PerClusterDS + PerClusterDS_gamma·log10(max(fc / 1e9, PerClusterDS_fc_min))) ns
// Used by:
// - gbsm_phases.cpp (gbsm_draw)
// - ssf_rays.cpp (ssf_rays)
static inline double qd_gbsm_cds(const std::unordered_map<std::string, double> &sp, double fc)
{
    const double ds = sp.at("PerClusterDS");
    if (ds == 0.0)
        return 3.91e-9;
    const double f_ghz = std::max(fc / 1.0e9, sp.at("PerClusterDS_fc_min"));
    return 1.0e-9 * std::max(sp.at("PerClusterDS_min"), ds + sp.at("PerClusterDS_gamma") * std::log10(f_ghz));
}

// Reflection coefficients R_par and R_per of the ground at z = 0 (TR 38.901 eqs. (7.6-38), (7.6-39)) for the
// permittivity eps = gr_eps (eq. (7.6-40), imaginary part <= 0), Tx and Rx heights h_t, h_r >= 0 and the 2D
// distance d2D in [m]: cos(theta) = -(h_t + h_r)/d_GR' and sin²(theta) = (d2D/d_GR')² with d_GR' = max(d_GR, 1e-5),
// d_GR = sqrt(d2D² + (h_t + h_r)²); a zero denominator (grazing incidence with eps = 1) gives that coefficient 0
// Used by:
// - ssf_clusters.cpp (ssf_clusters)
// - ssf_paths.cpp (ssf_paths)
// - ssf_rays.cpp (ssf_rays)
static inline void qd_gbsm_fresnel(std::complex<double> gr_eps, double h_t, double h_r, double d2D,
                                   std::complex<double> &R_par, std::complex<double> &R_per)
{
    const double d_gr = std::max(std::sqrt(d2D * d2D + (h_t + h_r) * (h_t + h_r)), 1e-5);
    const double ct = -(h_t + h_r) / d_gr, s2 = (d2D / d_gr) * (d2D / d_gr);
    const std::complex<double> eps = gr_eps, q = std::sqrt(eps - s2), a = eps * ct, d_par = a - q, d_per = ct - q;
    R_par = (d_par == 0.0) ? std::complex<double>(0.0) : (a + q) / d_par;
    R_per = (d_per == 0.0) ? std::complex<double>(0.0) : (ct + q) / d_per;
}

// Oxygen absorption in [dB/km] at the frequency fc in [Hz]: TR 38.901 Table 7.6.1-1 at 52, 53, ..., 68 GHz, linear
// interpolation, 0 outside
// Used by:
// - layout_pipeline.cpp (attach_terminals)
// - ssf_paths.cpp (ssf_paths)
static inline double qd_gbsm_oxygen(double fc)
{
    const double tab[17] = {0.0, 1.0, 2.2, 4.0, 6.6, 9.7, 12.6, 14.6, 15.0, 14.6, 14.3, 10.5, 6.8, 3.9, 1.9, 1.0, 0.0};
    const double f = fc / 1e9 - 52.0; // division: exact at whole GHz, also with FMA contraction
    if (!(f > 0.0 && f < 16.0))       // index only inside the table: the cast of a larger f overflows int
        return 0.0;
    const int j = (int)f;
    return tab[j] + (f - (double)j) * (tab[j + 1] - tab[j]);
}

// Distance of the points a and b in [m], [3] each
// Used by:
// - gbsm_paths2rays.cpp (gbsm_paths2rays)
// - layout_pipeline.cpp (attach_terminals)
// - gbsm_rays.cpp (qd_rays_end_dist)
// - ssf_paths.cpp (ssf_paths)
static inline double qd_gbsm_dist(const double *a, const double *b)
{
    return qd_calc_length(a[0], a[1], a[2], b[0], b[1], b[2]);
}

// Azimuth and elevation in [rad] from O towards the first of the points P that differs from O; 0 if none differs
// Used by:
// - gbsm_paths2rays.cpp (gbsm_paths2rays)
// - ssf_paths.cpp (ssf_paths)
static inline void qd_gbsm_direction(const double *O, std::initializer_list<const double *> P, double &az, double &el)
{
    az = 0.0, el = 0.0;
    for (const double *x : P)
        if (x[0] != O[0] || x[1] != O[1] || x[2] != O[2])
        {
            const double dx = x[0] - O[0], dy = x[1] - O[1], dz = x[2] - O[2];
            az = std::atan2(dy, dx), el = std::atan2(dz, std::sqrt(dx * dx + dy * dy));
            return;
        }
}

// Specular point G on z = 0 of the ground reflection between T and R (z >= 0): G = T + h_t / (h_t + h_r)·(R' - T)
// with R' = (R_x, R_y, -R_z); both ends on the ground: the midpoint
// Used by:
// - gbsm_rays.cpp (ssf_scatterers)
// - ssf_paths.cpp (ssf_paths)
static inline void qd_gbsm_specular_point(const double *T, const double *R, double *G)
{
    const double h = T[2] + R[2], s = (h > 0.0) ? T[2] / h : 0.5;
    G[0] = T[0] + s * (R[0] - T[0]), G[1] = T[1] + s * (R[1] - T[1]), G[2] = 0.0;
}

// LSP mean and std per link and frequency of a completed scenpar
// - Per link and frequency, with P the key prefix of the LSP (DS, KF, SF, AS_D, AS_A, ES_D, ES_A, XPR):
//     d = max(d2D, 1e-4), h = max(hBS, 1e-4), a = atan(h / d), f' = max(center_freq / 1e9, LSP_fc_min)
//     mu    = P_mu + P_gamma·log10(P_omega + f') + P_epsilon·log10(d) + P_zeta·log10(h) + P_alpha·log10(a)
//     s     = max(0, P_sigma + P_delta·log10(P_omega + f'))
//     sigma = max(0, s + P_kappa·log10(d) + P_tau·log10(h) + P_beta·log10(a))
//   DS: mu += log10(DS_VS_a·DS_VS + DS_VS_b) if DS_VS > 0
//   ESD: mu += ES_D_mu_A·d/1000 + ES_D_mu_B·hUT + ES_D_mu_C·abs(hUT - h) + ES_D_mu_D·max(hUT - h, 0), then
//        mu = max(mu, ES_D_mu_min)
// - The inner limit at 0 is QuaDRiGa's; the outer one is the library's: QuaDRiGa added the distance, height and
//   elevation terms after its limit, so the std could become negative, which flips the sign of the realization and
//   of its cross-correlations. The TR 38.901 files have no _kappa, _tau or _beta terms, so the outer limit never
//   acts for them; the default sf_sigma_dB of path_loss is always >= 0, as lsp_generate requires
// - The keys that do not exist for SF (SF_mu, SF_gamma, SF_epsilon, SF_zeta, SF_alpha) count as 0, so the SF mean
//   is 0. A frequency term with P_gamma = 0 (P_delta = 0) contributes 0 to mu (s)
// - The constructor reads the coefficients and evaluates the frequency terms at 'center_freq' for the LSPs in
//   'lsps' (bit i = LSP i; the others are not evaluated and must not be queried). It throws std::invalid_argument for
//   such an LSP if a multiplying coefficient is not finite (P_sigma, P_gamma, P_delta, P_epsilon, P_zeta,
//   P_alpha, P_kappa, P_tau, P_beta; ES_D_mu_A to ES_D_mu_D for ESD; P_omega of an active frequency term), since
//   Inf·0 gives NaN, or if a frequency term is active (P_gamma or P_delta not 0) but P_omega + f' is not > 0, which
//   would give a NaN mean and hide the NaN of the std in the limit at 0. P_mu and ES_D_mu_min are not checked
//   (an infinite value gives no NaN)
// - 'sp' must hold all keys (output of scenpar_validate), a missing key throws std::out_of_range;
//   'center_freq' in [Hz], finite and > 0 (not validated here)
// - set_link() takes the geometry of one link, get() returns the values of one LSP and frequency for it
class qd_gbsm_lsp_stats
{
public:
    qd_gbsm_lsp_stats(const std::unordered_map<std::string, double> &sp, const arma::vec &center_freq,
                      unsigned lsps = 0xFFu)
        : gamma_f(8 * center_freq.n_elem, 0.0), s_f(8 * center_freq.n_elem, 0.0)
    {
        const char *prefix[8] = {"DS", "KF", "SF", "AS_D", "AS_A", "ES_D", "ES_A", "XPR"};
        auto key = [&](int i, const char *suffix)
        {
            auto it = sp.find(std::string(prefix[i]) + suffix);
            return (it == sp.end()) ? 0.0 : it->second;
        };

        auto finite = [&](int i, const char *suffix)
        {
            if (!std::isfinite(key(i, suffix)))
                throw std::invalid_argument("Scenario parameter '" + std::string(prefix[i]) + suffix +
                                            "' must be finite.");
        };

        const double fc_min = sp.at("LSP_fc_min");
        for (int i = 0; i < 8; ++i)
        {
            const double p_gamma = key(i, "_gamma"), p_omega = key(i, "_omega"), p_sigma = key(i, "_sigma"),
                         p_delta = key(i, "_delta");
            c[i][0] = key(i, "_mu"), c[i][1] = key(i, "_epsilon"), c[i][2] = key(i, "_zeta");
            c[i][3] = key(i, "_alpha"), c[i][4] = key(i, "_kappa"), c[i][5] = key(i, "_tau");
            c[i][6] = key(i, "_beta");
            if (((lsps >> i) & 1u) == 0u)
                continue;
            for (const char *suffix : {"_sigma", "_gamma", "_delta", "_epsilon", "_zeta", "_alpha", "_kappa", "_tau",
                                       "_beta"})
                finite(i, suffix);
            if (i == 5)
                for (const char *suffix : {"_mu_A", "_mu_B", "_mu_C", "_mu_D"})
                    finite(i, suffix);
            const bool active = p_gamma != 0.0 || p_delta != 0.0;
            if (active)
                finite(i, "_omega");
            for (arma::uword k = 0; k < center_freq.n_elem; ++k)
            {
                const double arg = p_omega + std::max(center_freq[k] / 1.0e9, fc_min);
                if (active && !(arg > 0.0))
                    throw std::invalid_argument("Scenario parameter '" + std::string(prefix[i]) +
                                                "_omega' plus the frequency in GHz must be > 0 where " +
                                                (i == 2 ? "'SF_delta' is not 0." // SF has no key SF_gamma
                                                        : "'" + std::string(prefix[i]) + "_gamma' or '" + prefix[i] +
                                                              "_delta' is not 0."));
                double s = p_sigma;
                if (p_gamma != 0.0)
                    gamma_f[k * 8 + i] = p_gamma * std::log10(arg);
                if (p_delta != 0.0)
                    s += p_delta * std::log10(arg);
                s_f[k * 8 + i] = std::max(0.0, s);
            }
        }

        const double ds_vs = sp.at("DS_VS");
        ds_term = (ds_vs > 0.0) ? std::log10(sp.at("DS_VS_a") * ds_vs + sp.at("DS_VS_b")) : 0.0;
        esd[0] = sp.at("ES_D_mu_A"), esd[1] = sp.at("ES_D_mu_B"), esd[2] = sp.at("ES_D_mu_C");
        esd[3] = sp.at("ES_D_mu_D"), esd[4] = sp.at("ES_D_mu_min");
    }

    // Geometry of one link: 2D distance, Tx height hBS and Rx height hUT in [m]
    void set_link(double d2D, double hBS, double hUT)
    {
        d = std::max(d2D, 1e-4), h = std::max(hBS, 1e-4), h_ut = hUT;
        lg_d = std::log10(d), lg_h = std::log10(h), lg_a = std::log10(std::atan(h / d));
    }

    // Mean and std of LSP i at frequency index k for the link of the last set_link call
    void get(arma::uword i, arma::uword k, double &mu, double &sigma) const
    {
        const double *p = c[i];
        mu = p[0] + p[1] * lg_d + p[2] * lg_h + p[3] * lg_a;
        mu += gamma_f[k * 8 + i];
        if (i == 0)
            mu += ds_term;
        else if (i == 5)
        {
            mu += esd[0] * d / 1000.0 + esd[1] * h_ut + esd[2] * std::abs(h_ut - h) + esd[3] * std::max(h_ut - h, 0.0);
            mu = std::max(mu, esd[4]);
        }
        sigma = std::max(0.0, s_f[k * 8 + i] + p[4] * lg_d + p[5] * lg_h + p[6] * lg_a);
    }

private:
    std::vector<double> gamma_f, s_f; // P_gamma·log10(P_omega + f') and s per frequency, [n_freq · 8], index k · 8 + i
    double c[8][7];                   // P_mu, P_epsilon, P_zeta, P_alpha, P_kappa, P_tau, P_beta
    double ds_term = 0.0, esd[5];     // DS V/S term; ES_D_mu_A, _B, _C, _D, _min
    double d = 1.0, h = 1.0, h_ut = 0.0, lg_d = 0.0, lg_h = 0.0, lg_a = 0.0;
};

// Cholesky factorization of a symmetric 8x8 matrix, column-major double[64]: A = L·L^T, L lower triangular with
// zeros above the diagonal; returns false at the first pivot that is not > 0 (NaN included), L is then incomplete
// - Only the lower triangle of A is read; the pivots are formed in ascending order
// Used by:
// - lsp_generate.cpp (lsp_generate)
// - qd_scenpar.cpp (qd_scenpar_xcorr)
static inline bool qd_gbsm_chol8(const double *A, double *L)
{
    for (int i = 0; i < 64; ++i)
        L[i] = 0.0;
    for (int j = 0; j < 8; ++j)
    {
        double d = A[j * 8 + j];
        for (int k = 0; k < j; ++k)
            d -= L[k * 8 + j] * L[k * 8 + j];
        if (!(d > 0.0))
            return false;
        d = std::sqrt(d);
        L[j * 8 + j] = d;
        for (int i = j + 1; i < 8; ++i)
        {
            double s = A[j * 8 + i];
            for (int k = 0; k < j; ++k)
                s -= L[k * 8 + i] * L[k * 8 + j];
            L[j * 8 + i] = s / d;
        }
    }
    return true;
}

// Conf files (src/qd_helpers_gbsm.cpp): the folder of the shipped conf files; the public functions use the folder set by
// CMake, the wrappers the folder they find at run time

// Absolute path of the folder of the shipped conf files: the first of the folders 'rel' relative to the folder of 'file',
// else the folder set by CMake at build time, else (Windows) 'config' next to the running program; a folder counts only
// if it holds a known shipped file; empty if none does
// Used by:
// - qd_helpers_mex_types.hpp (qd_mex_conf_dir)
// - qd_helpers_python_types.hpp (qd_python_conf_dir)
// - qd_scenpar.cpp (conf_file_read, conf_file_list)
std::string qd_conf_shipped_dir(const std::string &file = "", const std::vector<std::string> &rel = {});

// The conf file of a scenario name, the lookup of conf_file_read and the layout functions: the file '<name>.conf' in
// 'dirs', then in 'shipped_dir' (empty: not searched), the first folder wins; else, if a file of 'shipped_dir' has the
// short name 'name', the file of its name found the same way (so a file of that name in 'dirs' replaces it); else the
// first file of 'dirs' with the short name 'name', the files of a folder in byte-wise sorted order. Duplicate short
// names are no error here (the first wins); a file that cannot be opened throws. Empty if none matches
// Used by:
// - qd_helpers_gbsm.cpp (qd_conf_file_path)
// - layout_pipeline.cpp (the confs of the links)
std::string qd_conf_lookup(const std::string &name, const std::vector<std::string> &dirs, const std::string &shipped_dir);

// Path of the file 'fn' of conf_file_read: 'fn' if it is empty, ends in ".conf" or contains '/' or '\'; else the
// file of qd_conf_lookup over 'dirs' and the folder returned by 'shipped_dir' (called only then); throws
// std::invalid_argument if there is none
// Used by:
// - qd_scenpar.cpp (conf_file_read)
// - api_mex/conf_file_read.cpp
// - api_python/qpy_conf_file.cpp (conf_file_read)
std::string qd_conf_file_path(const std::string &fn, const std::vector<std::string> &dirs, std::string (*shipped_dir)());

// List of conf_file_list with the folder of the shipped conf files given as 'shipped_dir' (empty: not searched),
// searched after 'dirs'; a short name of a file in 'shipped_dir' that equals an entry of 'dirs' is skipped
// Used by:
// - qd_scenpar.cpp (conf_file_list)
// - api_mex/conf_file_list.cpp
// - api_python/qpy_conf_file.cpp (conf_file_list)
std::vector<std::string> qd_conf_file_list(const std::vector<std::string> &dirs,
                                           std::vector<std::string> *file_names,
                                           std::vector<std::string> *file_dirs,
                                           bool parse_shortnames,
                                           const std::string &shipped_dir);

// ---- Extra per-ray loss of gbsm_channel ----

namespace quadriga_lib
{
    template <typename dtype>
    class arrayant;
    template <typename dtype>
    class channel;
    class gbsm_rays;
    class flag_list;
    class double_list;
    class double_mat;
}

// Loss per kept ray and snapshot, applied by qd_gbsm_channel after the K rescale and 'ray_loss_dB' (e.g. the blockage
// screens of a layout). Called once per snapshot, possibly from several threads at once. Inputs: snapshot index t,
// positions T, R [3], arrival angles and path types of the kept rays [n_kept] (the ray data in "phase", the moved paths
// in "drift"), their last-bounce scatterers [3, n_kept] or nullptr; output loss_dB [n_kept] in [dB]
// Used by:
// - gbsm_channel.cpp
// - layout_pipeline.cpp
struct qd_ray_loss_hook
{
    virtual ~qd_ray_loss_hook() = default;
    virtual void loss(arma::uword t, const arma::vec &T, const arma::vec &R, const arma::vec &aoa, const arma::vec &eoa,
                      const arma::u32_vec &path_type, const arma::mat *lbs, arma::vec &loss_dB) const = 0;
};

// gbsm_channel with an optional hook (nullptr = none) and the element positions that set the frame of the visibility
// regions (nullptr = those of tx_array; the full array when tx_array holds the elements of one port); defined in
// gbsm_channel.cpp
// Used by:
// - gbsm_channel.cpp
// - layout_pipeline.cpp
quadriga_lib::channel<double> qd_gbsm_channel(const quadriga_lib::arrayant<double> &tx_array, const quadriga_lib::arrayant<double> &rx_array,
                                              const quadriga_lib::gbsm_rays &rays, const quadriga_lib::flag_list &flags, arma::uword i_freq,
                                              const quadriga_lib::double_list &link_gain_dB, const quadriga_lib::double_mat &tx_pos,
                                              const quadriga_lib::double_mat &rx_pos, const quadriga_lib::double_mat &tx_orientation,
                                              const quadriga_lib::double_mat &rx_orientation, const quadriga_lib::double_list &kf_ratio,
                                              const quadriga_lib::double_mat &ray_loss_dB, const qd_ray_loss_hook *hook,
                                              const arma::mat *tx_frame_pos = nullptr);

#endif
