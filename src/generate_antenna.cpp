// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <stdexcept>
#include <cstring>
#include <limits>

#include "quadriga_arrayant.hpp"
#include "quadriga_math.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_arrayant.hpp"
#include "qd_csv.hpp"

// Throws unless the center frequency is positive and finite
static void qd_check_center_freq(double center_freq)
{
    if (!std::isfinite(center_freq) || center_freq <= 0.0)
        throw std::invalid_argument("Input 'center_freq' must be positive and finite.");
}

// Resolved panel tuples of the TR 38.901 panel array: the fill rules of 'panel', 'spacing', 'ports', 'pol' and 'steer'
// in one place (see generate_antenna); 'beams' [n_beams, 3, 1 or Mg Ng] holds the components u_y, u_z of the beam direction
// and the magnitude of the sub-array weights, 0 for a disabled beam; without beams, the panel array has no ports
struct qd_panel_par
{
    arma::uword M = 1, N = 1, Mg = 1, Ng = 1, MP = 1, NP = 1;
    double dV = 0.5, dH = 0.5, dgV = 0.5, dgH = 0.5;
    unsigned pol = 1, model = 1;
    arma::cube beams;
};

// Unit vector toward azimuth 'pan' and elevation '-tilt' in degree
static void qd_steer_direction(double tilt, double pan, double *u)
{
    const double t = tilt * arma::datum::pi / 180.0, p = pan * arma::datum::pi / 180.0;
    u[0] = std::cos(t) * std::cos(p), u[1] = std::cos(t) * std::sin(p), u[2] = -std::sin(t);
}

// Array factor of n elements with the phase step x (in cycles) and the phase reference at their center, which makes it
// real: the sum of cos(2 pi l x) over l = -(n-1)/2 ... (n-1)/2, as sin(n pi r) / sin(pi r) with r = x - round(x)
static inline double qd_array_factor(arma::uword n, double x)
{
    if (n == 1)
        return 1.0;
    const double q = std::nearbyint(x), r = arma::datum::pi * (x - q), s = std::sin(r);
    const double v = s == 0.0 ? double(n) : std::sin(double(n) * r) / s;
    return n % 2 == 0 && std::fmod(q, 2.0) != 0.0 ? -v : v;
}

static qd_panel_par qd_panel_fill(const arma::uvec &panel, const arma::vec &spacing, const arma::uvec &ports,
                                  const arma::uvec &pol, const arma::cube &steer)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    qd_panel_par q;

    if (panel.n_elem > 4)
        throw std::invalid_argument("Input 'panel' must have at most 4 entries.");
    arma::uword *count[4] = {&q.M, &q.N, &q.Mg, &q.Ng};
    for (arma::uword i = 0; i < panel.n_elem; ++i)
        if (panel[i] != 0)
            *count[i] = panel[i];
    if (double(q.M) * double(q.N) * double(q.Mg) * double(q.Ng) > 1.0e7) // Guards the index arithmetic
        throw std::invalid_argument("Input 'panel' must not give more than 1e7 elements per polarization.");

    if (ports.n_elem > 2)
        throw std::invalid_argument("Input 'ports' must have at most 2 entries.");
    q.MP = (ports.n_elem > 0 && ports[0] != 0) ? ports[0] : q.M;
    q.NP = (ports.n_elem > 1 && ports[1] != 0) ? ports[1] : q.N;
    if (q.M % q.MP != 0)
        throw std::invalid_argument("Input 'ports' (M_P) must divide 'panel' (M).");
    if (q.N % q.NP != 0)
        throw std::invalid_argument("Input 'ports' (N_P) must divide 'panel' (N).");

    if (spacing.n_elem > 4)
        throw std::invalid_argument("Input 'spacing' must have at most 4 entries.");
    const char *name[4] = {"d_V", "d_H", "d_gV", "d_gH"};
    double *d[4] = {&q.dV, &q.dH, &q.dgV, &q.dgH};
    for (arma::uword i = 0; i < 4; ++i)
    {
        const double x = i < spacing.n_elem ? spacing[i] : nan;
        if (std::isnan(x)) // Defaults, each from the entries before
            *d[i] = (i == 0) ? 0.5 : (i == 1 ? q.dV : (i == 2 ? double(q.M) * q.dV : double(q.N) * q.dH));
        else if (std::isfinite(x) && x >= 0.0)
            *d[i] = x;
        else
            throw std::invalid_argument(std::string("Input 'spacing' (") + name[i] + ") must be finite and >= 0.");
    }

    if (pol.n_elem > 2)
        throw std::invalid_argument("Input 'pol' must have at most 2 entries.");
    const arma::uword p = (pol.n_elem > 0 && pol[0] != 0) ? pol[0] : 1, model = (pol.n_elem > 1 && pol[1] != 0) ? pol[1] : 1;
    if (p >= 4 && p <= 6)
        throw std::invalid_argument("Input 'pol' (polarization) values 4 to 6 are reserved; elements are combined through 'ports'.");
    if (p > 6)
        throw std::invalid_argument("Input 'pol' (polarization) must be 1, 2 or 3.");
    if (model > 2)
        throw std::invalid_argument("Input 'pol' (model) must be 1 or 2.");
    q.pol = unsigned(p), q.model = unsigned(model);

    const double w_abs = 1.0 / std::sqrt(double(q.M / q.MP) * double(q.N / q.NP));
    if (steer.is_empty())
    {
        q.beams.zeros(1, 3, 1);
        q.beams(0, 2, 0) = w_abs;
        return q;
    }
    if (steer.n_cols > 3)
        throw std::invalid_argument("Input 'steer' must have 1 to 3 columns.");
    if (steer.n_slices != 1 && steer.n_slices != q.Mg * q.Ng)
        throw std::invalid_argument("Input 'steer' must have one slice or one slice per panel.");
    q.beams.zeros(steer.n_rows, 3, steer.n_slices);
    bool any = false;
    for (arma::uword s = 0; s < steer.n_slices; ++s)
        for (arma::uword b = 0; b < steer.n_rows; ++b)
        {
            double v[3] = {0.0, 0.0, 0.0};
            for (arma::uword c = 0; c < steer.n_cols; ++c)
                v[c] = steer(b, c, s);
            if (std::isnan(v[0]) || std::isnan(v[1]) || std::isnan(v[2])) // Disabled beam
                continue;
            any = true;
            if (std::abs(v[0]) > 90.0 || std::abs(v[1]) > 90.0)
                throw std::invalid_argument("Input 'steer' must have tilt and pan values between -90 and 90 degrees.");
            if (std::abs(v[2]) > 300.0)
                throw std::invalid_argument("Input 'steer' must have gain values between -300 and 300 dB.");
            if (v[0] != 0.0 && q.M == q.MP)
                throw std::invalid_argument("Input 'steer' has a non-zero tilt, but 'ports' gives one element per sub-array in the vertical; tilt needs combined elements.");
            if (v[1] != 0.0 && q.N == q.NP)
                throw std::invalid_argument("Input 'steer' has a non-zero pan, but 'ports' gives one element per sub-array in the horizontal; pan needs combined elements.");
            double u[3];
            qd_steer_direction(v[0], v[1], u);
            q.beams(b, 0, s) = u[1], q.beams(b, 1, s) = u[2], q.beams(b, 2, s) = w_abs * std::pow(10.0, 0.05 * v[2]);
        }
    if (!any)
        throw std::invalid_argument("Input 'steer' disables all beams (NaN).");
    return q;
}

// Fill rule of the TR element tuple [phi_3dB, theta_3dB, SLA_V, A_max, G_max] (TR 38.901 Table 7.3-1, Table 7.3-2)
// with the defaults of a table: omitted or NaN entries take the default (theta_3dB = phi_3dB, A_max = SLA_V); an
// omitted G_max takes the default, NaN stays NaN (normalization to the directivity); writes par[5]
static void qd_tr38901_element_fill(const arma::vec &element, double phi_3dB, double SLA_V, double G_max_dBi, double *par)
{
    if (element.n_elem > 5)
        throw std::invalid_argument("Input 'element' must have at most 5 entries.");
    const char *name[4] = {"phi_3dB", "theta_3dB", "SLA_V", "A_max"};
    for (arma::uword i = 0; i < 4; ++i)
    {
        const double dflt = (i == 0) ? phi_3dB : (i == 1 ? par[0] : (i == 2 ? SLA_V : par[2]));
        par[i] = (i < element.n_elem && !std::isnan(element[i])) ? element[i] : dflt;
        if (!(i < 2 ? par[i] > 0.0 : par[i] >= 0.0)) // +Inf: no taper (beamwidths), no limit (SLA_V, A_max)
            throw std::invalid_argument(std::string("Input 'element' (") + name[i] +
                                        (i < 2 ? ") must be > 0 degrees (Inf: no taper)." : ") must be >= 0, an attenuation in dB below the peak (Inf: no limit)."));
    }
    par[4] = element.n_elem > 4 ? element[4] : G_max_dBi;
    if (std::isinf(par[4]))
        throw std::invalid_argument("Input 'element' (G_max) must be finite, or NaN for the directivity.");
}

// Arrayant of n_elements on the regular grid of 'res' degrees (checked here; NaN or <= 0: 1), all fields zero, element
// positions zero, identity port weights; the caller fills the fields and marks the object valid
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_arrayant_grid(double res_in, arma::uword n_elements, const char *name)
{
    const double res = double(dtype(qd_arrayant_grid_resolution(res_in, 1.0, "res"))); // Grid size as in dtype
    const arma::uword no_az = arma::uword(360.0 / res) + 1ULL, no_el = arma::uword(180.0 / res) + 1ULL;
    const dtype pi = dtype(arma::datum::pi), pih = dtype(arma::datum::pi / 2.0);

    quadriga_lib::arrayant<dtype> ant;
    ant.name = name;
    ant.azimuth_grid = arma::linspace<arma::Col<dtype>>(-pi, pi, no_az);
    ant.elevation_grid = arma::linspace<arma::Col<dtype>>(-pih, pih, no_el);
    ant.e_theta.zeros(no_el, no_az, n_elements);
    ant.e_phi.zeros(no_el, no_az, n_elements);
    ant.element_pos.zeros(3, n_elements);
    ant.port_weights.eye(n_elements, n_elements);
    return ant;
}

// Isotropic radiator with vertical polarization
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_arrayant_iso(double res)
{
    auto ant = qd_arrayant_grid<dtype>(res, 1, "iso");
    ant.e_theta.ones();
    qd_arrayant_mark_valid(ant);
    return ant;
}

// Two isotropic radiators with vertical and horizontal polarization
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_arrayant_xpol(double res)
{
    auto ant = qd_arrayant_grid<dtype>(res, 2, "xpol");
    ant.e_theta.slice(0).ones();
    ant.e_phi.slice(1).ones();
    qd_arrayant_mark_valid(ant);
    return ant;
}

// Short dipole with vertical polarization
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_arrayant_dipole(double res)
{
    auto ant = qd_arrayant_grid<dtype>(res, 1, "dipole");
    ant.e_theta.slice(0).set_real(arma::repmat(arma::cos(dtype(0.999999) * ant.elevation_grid) * dtype(std::sqrt(1.499961)), 1, ant.n_azimuth()));
    qd_arrayant_mark_valid(ant);
    return ant;
}

// Half-wave dipole with vertical polarization
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_arrayant_half_wave_dipole(double res)
{
    auto ant = qd_arrayant_grid<dtype>(res, 1, "half-wave-dipole");
    // cos(pi/2 sin(el)) / cos(el), written without the cancellation of cos(pi/2 sin(el)) next to the poles
    const arma::Col<dtype> c = arma::cos(ant.elevation_grid), s = arma::abs(arma::sin(ant.elevation_grid));
    const arma::Col<dtype> f = arma::sin(dtype(arma::datum::pi / 2.0) * arma::square(c) / (dtype(1.0) + s)) / c * dtype(1.280968208215292);
    ant.e_theta.slice(0).set_real(arma::repmat(f, 1, ant.n_azimuth()));
    qd_arrayant_mark_valid(ant);
    return ant;
}

// Vertically polarized element with half-power beamwidths in degrees (> 0, Inf: flat) and the power floor rear_gain_lin in
// [0, 1) relative to the peak, normalized to its directivity; the inputs are checked by qd_custom_element_fill
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_arrayant_custom(double az_3dB_in, double el_3dB_in, double rear_gain_lin_in, double res_in)
{
    const dtype az_3dB = dtype(az_3dB_in), el_3dB = dtype(el_3dB_in), rear_gain_lin = dtype(rear_gain_lin_in);
    quadriga_lib::arrayant<dtype> ant = qd_arrayant_grid<dtype>(res_in, 1, "custom");
    const arma::uword no_az = ant.n_azimuth(), no_el = ant.n_elevation();

    constexpr dtype zero = dtype(0.0), one = dtype(1.0), half = dtype(0.5),
                    limit = dtype(1e-7), step = dtype(-0.382), limit_inf = dtype(1e38);
    const dtype deg2rad = dtype(arma::datum::pi / 360.0);

    arma::Col<dtype> phi_sq = ant.azimuth_grid % ant.azimuth_grid;
    arma::Col<dtype> cos_theta = arma::cos(ant.elevation_grid);
    cos_theta.at(0) = zero, cos_theta.at(no_el - 1) = zero;
    arma::Col<dtype> az_3dB_rad(1), el_3dB_rad(1);
    az_3dB_rad.at(0) = az_3dB * deg2rad;
    el_3dB_rad.at(0) = el_3dB * deg2rad;

    // Calculate azimuth pattern cut; an infinite beamwidth gives a flat cut (exponent 0)
    dtype a = one, d = half, x = limit_inf, delta = limit_inf;
    arma::Col<dtype> C(no_az), D(no_el);
    arma::Mat<dtype> xn; // Pattern value at the 3 dB angle, [1, 1]
    if (std::isinf(az_3dB))
        a = zero;
    for (unsigned lp = 0; lp < 5000 && std::isfinite(az_3dB); ++lp)
    {
        dtype an = (lp == 0) ? a : a + d;
        delta = (lp == 0) ? limit_inf : std::abs(a - an);
        C = rear_gain_lin + (one - rear_gain_lin) * arma::exp(-an * phi_sq);
        quadriga_lib::interp_1D(ant.azimuth_grid, C, az_3dB_rad, xn);
        dtype xm = std::abs(xn.at(0) - half);
        a = xm < x ? an : a;
        d = xm < x ? d : step * d;
        x = xm < x ? xm : x;
        if (delta < limit)
            break;
    }
    C = arma::exp(-a * phi_sq);

    // Calculate elevation pattern cut
    a = std::isinf(el_3dB) ? zero : one, d = half, x = limit_inf, delta = limit_inf;
    for (unsigned lp = 0; lp < 5000 && std::isfinite(el_3dB); ++lp)
    {
        dtype an = (lp == 0) ? a : a + d;
        delta = (lp == 0) ? limit_inf : std::abs(a - an);
        D = arma::pow(cos_theta, an);
        quadriga_lib::interp_1D(ant.elevation_grid, D, el_3dB_rad, xn);
        dtype xm = std::abs(xn.at(0) - half);
        a = xm < x ? an : a;
        d = xm < x ? d : step * d;
        x = xm < x ? xm : x;
        if (delta < limit)
            break;
    }
    D = arma::pow(cos_theta, a);

    // Combined pattern
    std::complex<dtype> *ptr = ant.e_theta.memptr(); // Real-valued pattern
    for (dtype *col = C.begin(); col != C.end(); ++col)
        for (dtype *row = D.begin(); row != D.end(); ++row)
            *ptr++ = std::sqrt(rear_gain_lin + (one - rear_gain_lin) * *row * *col);

    qd_arrayant_mark_valid(ant);

    // Normalize to gain
    const arma::Col<dtype> directivity_dBi = quadriga_lib::calc_directivity(ant);
    dtype directivity = dtype(std::pow(10.0, 0.1 * double(directivity_dBi[0])));
    dtype p_max = arma::real(ant.e_theta.slice(0)).max();
    p_max *= p_max;
    ant.e_theta *= std::sqrt(directivity / p_max);

    return ant;
}

// One-element, vertically polarized TR 38.901 element (Table 7.3-1 shape) from the parameters of qd_tr38901_element_fill:
// field sqrt(10^((G_max + A_dB) / 10)); G_max NaN: the peak power equals the directivity; 'res' in degree, resolved
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_tr38901_element(const double *par, double res)
{
    quadriga_lib::arrayant<dtype> ant = qd_arrayant_grid<dtype>(res, 1, "3gpp");
    const double rad2deg = 180.0 / arma::datum::pi, G_max = std::isnan(par[4]) ? 0.0 : par[4];
    std::complex<dtype> *ptr = ant.e_theta.memptr(); // Real-valued pattern
    for (const dtype az : ant.azimuth_grid)
    {
        const double h = double(az) * rad2deg / par[0], A_H = std::min(12.0 * h * h, par[3]);
        for (const dtype el : ant.elevation_grid)
        {
            const double v = double(el) * rad2deg / par[1], A_V = std::min(12.0 * v * v, par[2]); // theta - 90 deg = -el
            *ptr++ = dtype(std::pow(10.0, 0.05 * (G_max - std::min(A_V + A_H, par[3]))));
        }
    }
    if (std::isnan(par[4]))
    {
        const double directivity = std::pow(10.0, 0.1 * double(quadriga_lib::calc_directivity(ant)[0]));
        const double p_max = double(arma::real(ant.e_theta.slice(0)).max());
        ant.e_theta *= dtype(std::sqrt(directivity) / p_max);
    }
    qd_arrayant_mark_valid(ant);
    return ant;
}

// Polarization of TR 38.901 clause 7.3.2 applied in place to a valid one-element arrayant: 'pol' 1 (vertical), 2
// (zeta = 0 and 90 deg) or 3 (zeta = +45 and -45 deg) gives 1 or 2 elements; 'model' 1 turns the element (pattern and
// polarization) by zeta about its boresight (eq. 7.3-3), 'model' 2 sets F_theta = sqrt(A') cos(zeta), F_phi = sqrt(A') sin(zeta) with
// A' = |F_theta|^2 + |F_phi|^2 of the element (eq. 7.3-4, 7.3-5)
template <typename dtype>
static void qd_apply_polarization(quadriga_lib::arrayant<dtype> &ant, unsigned pol, unsigned model)
{
    const arma::uword n_el = (pol == 1) ? 1 : 2;
    if (n_el == 2)
        quadriga_lib::copy_element(ant, 0, {1});

    if (model == 1)
    {
        const double zeta[2] = {pol == 3 ? arma::datum::pi / 4.0 : 0.0, pol == 3 ? -arma::datum::pi / 4.0 : arma::datum::pi / 2.0};
        for (arma::uword i = 0; i < n_el; ++i)
            if (zeta[i] != 0.0)
                quadriga_lib::rotate_pattern(ant, arma::Col<dtype>{dtype(zeta[i]), dtype(0.0), dtype(0.0)}, "nogrid", arma::uvec{i});
        return;
    }

    const double s = std::sqrt(0.5);
    const double cos_zeta[2] = {pol == 3 ? s : 1.0, pol == 3 ? s : 0.0}, sin_zeta[2] = {pol == 3 ? s : 0.0, pol == 3 ? -s : 1.0};
    const arma::uword n_val = ant.n_elevation() * ant.n_azimuth();
    const std::complex<dtype> *t = ant.e_theta.memptr(), *p = ant.e_phi.memptr();
    arma::vec a(n_val); // sqrt(A')
    for (arma::uword k = 0; k < n_val; ++k)
        a[k] = std::sqrt(double(t[k].real()) * double(t[k].real()) + double(t[k].imag()) * double(t[k].imag()) +
                         double(p[k].real()) * double(p[k].real()) + double(p[k].imag()) * double(p[k].imag()));
    for (arma::uword i = 0; i < n_el; ++i)
    {
        std::complex<dtype> *tr = ant.e_theta.slice_memptr(i), *pr = ant.e_phi.slice_memptr(i);
        for (arma::uword k = 0; k < n_val; ++k)
            tr[k] = dtype(a[k] * cos_zeta[i]), pr[k] = dtype(a[k] * sin_zeta[i]);
    }
}

// The polarization set of an array type: the TR element of 'par' ('tr_element') or the isotropic element on the grid of
// 'res', or the field patterns of 'pattern' ('regular_grid': resampled to a regular grid); a one-element set gets the
// polarizations of 'pol' and 'model'
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_polarized_element(bool tr_element, const double *par, bool element_given,
                                                          const quadriga_lib::arrayant<dtype> &pattern, unsigned pol, unsigned model, double res,
                                                          bool regular_grid = false)
{
    quadriga_lib::arrayant<dtype> elem;
    if (pattern.n_elements() == 0)
    {
        res = qd_arrayant_grid_resolution(res, 1.0, "res");
        elem = tr_element ? qd_tr38901_element<dtype>(par, res) : qd_generate_arrayant_iso<dtype>(res);
    }
    else
    {
        if (element_given)
            throw std::invalid_argument("Inputs 'element' and 'pattern' cannot be given together.");
        elem = pattern;
        const std::string error_message = elem.is_valid(); // Deep check
        if (!error_message.empty())
            throw std::invalid_argument("Input 'pattern' is not valid: " + error_message);
        if (elem.n_elements() > 1 && (pol != 1 || model != 1))
            throw std::invalid_argument("Input 'pol' must be [1, 1] for a 'pattern' with more than one element.");
        if (regular_grid) // Turning an element on its own grid needs samples in all directions
            quadriga_lib::rotate_pattern(elem, arma::Col<dtype>(3, arma::fill::zeros));
    }
    if (elem.n_elements() == 1) // Only the field patterns are used
    {
        elem.element_pos.zeros(3, 1), elem.port_weights.ones(1, 1);
        qd_apply_polarization(elem, pol, model);
    }
    return elem;
}

// Panel array of TR 38.901 clause 7.3 from the polarization set 'elem' (P elements, valid; only its radiation pattern
// is used): positions, sub-array weights and the port order follow from the indices (p, m, n, mg, ng) and the beams, see
// generate_antenna; 'apply_weights' gives the active ports as elements at their sub-array centers, each with the element
// pattern times the array factor of the sub-array
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_arrayant_panel(const quadriga_lib::arrayant<dtype> &elem, double center_freq,
                                                       const qd_panel_par &q, bool apply_weights)
{
    const arma::uword P = elem.n_elements(), K = q.M / q.MP, L = q.N / q.NP, G = q.Mg * q.Ng, B = q.beams.n_rows;
    const arma::uword n_az = elem.n_azimuth(), n_el = elem.n_elevation(), n_val = n_el * n_az;
    const double lambda = qd_speed_of_light / center_freq, two_pi = 2.0 * arma::datum::pi;

    // Largest element coordinates in wavelengths; the factor leaves room for the products with 2 pi in the phases
    const double y_max = 0.5 * (double(q.N - 1) * q.dH + double(q.Ng - 1) * q.dgH), z_max = 0.5 * (double(q.M - 1) * q.dV + double(q.Mg - 1) * q.dgV);
    if (!std::isfinite(dtype(y_max * lambda)) || !std::isfinite(dtype(z_max * lambda)) || !std::isfinite(8.0 * (y_max + z_max)))
        throw std::invalid_argument("Inputs 'spacing' and 'center_freq' give non-finite element positions.");

    const arma::uword n_sub = P * q.MP * q.NP; // Ports of one beam of a panel
    arma::uword n_out = P * q.M * q.N * G;     // Elements or, with 'apply_weights', active ports
    if (apply_weights)
    {
        n_out = 0;
        for (arma::uword s = 0; s < q.beams.n_slices; ++s)
            for (arma::uword b = 0; b < B; ++b)
                n_out += q.beams(b, 2, s) != 0.0 ? n_sub * (G / q.beams.n_slices) : 0;
    }

    quadriga_lib::arrayant<dtype> ant;
    ant.name = "3gpp";
    ant.center_freq = dtype(center_freq);
    ant.azimuth_grid = elem.azimuth_grid;
    ant.elevation_grid = elem.elevation_grid;
    ant.e_theta.set_size(n_el, n_az, n_out);
    ant.e_phi.set_size(n_el, n_az, n_out);
    ant.element_pos.zeros(3, n_out);
    if (apply_weights)
        ant.port_weights.eye(n_out, n_out);
    else
        ant.port_weights.zeros(n_out, n_sub * B * G);

    arma::uword e = 0;
    auto add = [&](arma::uword i_src, const quadriga_lib::arrayant<dtype> &src, double y, double z) // Appends an element
    {
        std::memcpy(ant.e_theta.slice_memptr(e), src.e_theta.slice_memptr(i_src), n_val * sizeof(std::complex<dtype>));
        std::memcpy(ant.e_phi.slice_memptr(e), src.e_phi.slice_memptr(i_src), n_val * sizeof(std::complex<dtype>));
        ant.element_pos(1, e) = dtype(y * lambda), ant.element_pos(2, e) = dtype(z * lambda);
        ++e;
    };

    for (arma::uword g = 0; g < G; ++g)
    {
        const arma::uword s = q.beams.n_slices == 1 ? 0 : g; // Slice of the beams
        const double zg = (double(g % q.Mg) - 0.5 * double(q.Mg - 1)) * q.dgV - 0.5 * double(q.M - 1) * q.dV;
        const double yg = (double(g / q.Mg) - 0.5 * double(q.Ng - 1)) * q.dgH - 0.5 * double(q.N - 1) * q.dH;
        if (!apply_weights)
        {
            const arma::uword e0 = e;
            for (arma::uword n = 0; n < q.N; ++n)
                for (arma::uword m = 0; m < q.M; ++m)
                    for (arma::uword p = 0; p < P; ++p)
                        add(p, elem, double(n) * q.dH + yg, double(m) * q.dV + zg);
            for (arma::uword b = 0; b < B; ++b)
            {
                const double u_y = q.beams(b, 0, s), u_z = q.beams(b, 1, s), w_abs = q.beams(b, 2, s);
                if (w_abs == 0.0) // Disabled: keeps its ports with zero weights
                    continue;
                for (arma::uword n = 0; n < q.N; ++n)
                    for (arma::uword m = 0; m < q.M; ++m)
                    {
                        // Element (k, l) of the sub-array (TXRU); eq. 7.3-1 with the phase reference at the sub-array center
                        const double k = double(m % K) - 0.5 * double(K - 1), l = double(n % L) - 0.5 * double(L - 1);
                        const double phase = -two_pi * (k * q.dV * u_z + l * q.dH * u_y);
                        const std::complex<dtype> w(dtype(w_abs * std::cos(phase)), dtype(w_abs * std::sin(phase)));
                        for (arma::uword p = 0; p < P; ++p)
                            ant.port_weights(e0 + p + P * (m + q.M * n), p + P * (m / K + q.MP * (n / L + q.NP * (b + B * g)))) = w;
                    }
            }
            continue;
        }
        for (arma::uword b = 0; b < B; ++b)
        {
            const double u_y = q.beams(b, 0, s), u_z = q.beams(b, 1, s), w_abs = q.beams(b, 2, s);
            if (w_abs == 0.0)
                continue;
            quadriga_lib::arrayant<dtype> port = elem; // The ports of one sub-array; the others have the same patterns
            for (arma::uword i_az = 0, i = 0; i_az < n_az; ++i_az)
                for (arma::uword i_el = 0; i_el < n_el; ++i_el, ++i)
                {
                    const double az = double(elem.azimuth_grid[i_az]), el = double(elem.elevation_grid[i_el]);
                    const dtype a = dtype(w_abs * qd_array_factor(K, q.dV * (std::sin(el) - u_z)) *
                                          qd_array_factor(L, q.dH * (std::cos(el) * std::sin(az) - u_y)));
                    for (arma::uword p = 0; p < P; ++p)
                        port.e_theta.slice_memptr(p)[i] *= a, port.e_phi.slice_memptr(p)[i] *= a;
                }
            for (arma::uword n = 0; n < q.NP; ++n)
                for (arma::uword m = 0; m < q.MP; ++m)
                    for (arma::uword p = 0; p < P; ++p)
                        add(p, port, (double(n * L) + 0.5 * double(L - 1)) * q.dH + yg, (double(m * K) + 0.5 * double(K - 1)) * q.dV + zg);
        }
    }
    qd_arrayant_mark_valid(ant);
    return ant;
}

// The 3GPP and ULA types: the panel array of qd_arrayant_panel with the TR element ('tr_element') or the isotropic element,
// or with the field patterns of 'pattern'
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_panel_array(bool tr_element, const arma::uvec &panel, double center_freq,
                                                             const arma::vec &spacing, const arma::uvec &ports, const arma::uvec &pol,
                                                             const arma::cube &steer, const arma::vec &element,
                                                             const quadriga_lib::arrayant<dtype> &pattern, double res, bool apply_weights)
{
    qd_check_center_freq(center_freq);
    const qd_panel_par q = qd_panel_fill(panel, spacing, ports, pol, steer);
    double par[5];
    qd_tr38901_element_fill(element, 65.0, 30.0, 8.0, par);
    const auto elem = qd_polarized_element<dtype>(tr_element, par, element.n_elem != 0, pattern, q.pol, q.model, res);
    return qd_arrayant_panel(elem, center_freq, q, apply_weights);
}

// Power loss in dB of the grips of TR 38.901 Table 7.6.14.2-2: [grip 1 to 3][band: below 1 GHz, 1 to 8.4 GHz, 14.5 to
// 15.5 GHz][location label 1 to 8]; NaN: no value in the TR
static const double qd_grip_loss_dB[3][3][8] = {
    {{NAN, NAN, NAN, 13.6, NAN, NAN, NAN, 2.4}, {0.7, 4.1, 3.3, 7.2, 10.8, 9.1, 0.7, 0.6}, {1.0, 2.4, 3.8, 3.6, 3.8, 2.4, 1.0, 1.0}},
    {{NAN, NAN, NAN, 5.8, NAN, NAN, NAN, 5.6}, {11.0, 1.1, 10.5, 5.6, 1.5, 1.4, 1.3, 6.2}, {3.8, 3.8, 3.8, 2.6, 1.0, 1.0, 1.0, 2.6}},
    {{NAN, NAN, NAN, 15.1, NAN, NAN, NAN, 4.9}, {3.7, 4.6, 4.3, 7.8, 11.7, 10.1, 2.9, 4.2}, {4.0, 3.7, 3.3, 3.3, 3.3, 3.7, 4.0, 4.0}}};

// Signs of the coordinates of the location labels 1 to 9: x and y of the handheld (labels 1 to 8), y and z = -x of the CPE
static const int qd_label_sign_x[9] = {-1, 0, 1, 1, 1, 0, -1, -1, 0}, qd_label_sign_y[9] = {-1, -1, -1, 0, 1, 1, 1, 0, 0};

// Field factors 10^(-L/20) of the grip loss L of each label (grip 1 to 3) at center_freq; throws outside the bands of
// the table, and below 1 GHz for labels other than 4 and 8
static arma::vec qd_grip_factors(arma::uword grip, double center_freq, const arma::uvec &labels)
{
    const int band = center_freq < 1.0e9 ? 0 : (center_freq <= 8.4e9 ? 1 : (center_freq >= 14.5e9 && center_freq <= 15.5e9 ? 2 : -1));
    const std::string f = qd_num::format_message(center_freq);
    if (band < 0)
        throw std::invalid_argument("Input 'grip' needs a band of TR 38.901 Table 7.6.14.2-2 (below 1 GHz, 1 to 8.4 GHz or 14.5 to 15.5 GHz), but 'center_freq' is " + f + " Hz.");
    arma::vec s(labels.n_elem);
    for (arma::uword l = 0; l < labels.n_elem; ++l)
    {
        const double L = qd_grip_loss_dB[grip - 1][band][labels[l] - 1];
        if (std::isnan(L))
            throw std::invalid_argument("Input 'grip': below 1 GHz ('center_freq' is " + f + " Hz), TR 38.901 Table 7.6.14.2-2 has values only for 'locations' 4 and 8.");
        s[l] = std::pow(10.0, -0.05 * L);
    }
    return s;
}

// Handheld UT and CPE of TR 38.901 clause 7.3.0: 'P' elements per entry of 'locations', at the TR location labels.
// Handheld (Fig. 7.3-2, Table A.6-1/-2): each element is rolled about its boresight and turned to the bearing of its
// location, which is eq. 7.3-6 to 7.3-8 with the pole of the local frame defined. CPE (Fig. 7.3-6 seen from the front):
// the elements keep their orientation and face +x. A grip (handheld, 1 to 3) scales both field components of the
// elements of each label by the factor of qd_grip_factors at center_freq.
template <typename dtype>
static quadriga_lib::arrayant<dtype> qd_generate_device_array(bool handheld, const arma::vec &element, const arma::uvec &pol,
                                                              const quadriga_lib::arrayant<dtype> &pattern, const arma::vec &device_size,
                                                              const arma::uvec &locations, double res, arma::uword grip, double center_freq)
{
    qd_panel_par q = qd_panel_fill(arma::uvec(), arma::vec(), arma::uvec(), pol, arma::cube());
    if (handheld && q.pol > 1 && (pol.n_elem < 2 || pol[1] == 0)) // Two field patterns of the handheld model are those of Model-2
        q.model = 2;
    double par[5];
    if (handheld)
        qd_tr38901_element_fill(element, 125.0, 22.5, 5.3, par); // TR 38.901 Table 7.3-2
    else
        qd_tr38901_element_fill(element, 90.0, 25.0, 5.0, par); // TR 38.803 Table 5.2.3.3-1
    const auto elem = qd_polarized_element<dtype>(true, par, element.n_elem != 0, pattern, q.pol, q.model, res, handheld);

    if (device_size.n_elem > 3)
        throw std::invalid_argument("Input 'device_size' must have at most 3 entries.");
    double size[3] = {handheld ? 0.15 : 0.0, handheld ? 0.07 : 0.2, handheld ? 0.0 : 0.2};
    for (arma::uword i = 0; i < device_size.n_elem; ++i)
        if (!std::isnan(device_size[i]))
            size[i] = device_size[i];
    for (const double s : size)
        if (!(s >= 0.0 && s <= double(std::numeric_limits<dtype>::max())))
            throw std::invalid_argument("Input 'device_size' must be finite and >= 0.");
    if (handheld && (size[0] == 0.0 || size[1] == 0.0 || size[2] != 0.0))
        throw std::invalid_argument("Input 'device_size' of a handheld UT must have X > 0, Y > 0 and Z = 0.");
    if (!handheld && size[0] != 0.0)
        throw std::invalid_argument("Input 'device_size' of a CPE must have X = 0.");

    const arma::uword n_labels = handheld ? 8 : 9;
    const arma::uvec labels = locations.is_empty() ? arma::uvec(arma::regspace<arma::uvec>(1, n_labels)) : locations;
    if (labels.min() < 1 || labels.max() > n_labels)
        throw std::invalid_argument(std::string("Input 'locations' must have labels from 1 to ") + (handheld ? "8." : "9."));
    const arma::vec grip_factor = grip == 0 ? arma::vec() : qd_grip_factors(grip, center_freq, labels);

    const arma::uword P = elem.n_elements();
    q.M = labels.n_elem, q.MP = labels.n_elem; // One column of elements, placed below
    quadriga_lib::arrayant<dtype> ant = qd_arrayant_panel(elem, 299792458.0, q, false);
    ant.name = handheld ? (grip != 0 ? "3gpp-ut-grip" + std::to_string(grip) : "3gpp-ut") : "3gpp-cpe";

    const double roll = (P == 2 && q.pol != 3 ? 0.25 : 0.5) * arma::datum::pi; // TR 38.901 Table A.6-2 for two field patterns, else A.6-1
    for (arma::uword l = 0; l < labels.n_elem; ++l)
    {
        const arma::uword u = labels[l] - 1;
        const double sx = double(qd_label_sign_x[u]), sy = double(qd_label_sign_y[u]);
        const double x = 0.5 * sx * size[0] + 0.0, y = 0.5 * sy * size[1] + 0.0, z = 0.0 - 0.5 * sx * size[2]; // Handheld Z and CPE X are 0, never -0
        if (handheld)
        {
            const arma::Col<dtype> orientation = {dtype(roll), dtype(0.0), dtype(std::atan2(y, x))};
            quadriga_lib::rotate_pattern(ant, orientation, "nogrid", arma::regspace<arma::uvec>(P * l, P * l + P - 1));
        }
        ant.element_pos.cols(P * l, P * l + P - 1).each_col() = arma::Col<dtype>{dtype(x), dtype(y), dtype(z)};
        if (grip != 0)
        {
            ant.e_theta.slices(P * l, P * l + P - 1) *= dtype(grip_factor[l]);
            ant.e_phi.slices(P * l, P * l + P - 1) *= dtype(grip_factor[l]);
        }
    }
    qd_arrayant_mark_valid(ant);
    return ant;
}

quadriga_lib::arrayant<double> qd_handheld_grip(const quadriga_lib::arrayant<double> &a, arma::uword grip, double center_freq)
{
    if (a.name.compare(0, 12, "3gpp-ut-grip") == 0)
        throw std::invalid_argument("the UT array already has a grip ('" + a.name + "'); generate it without 'grip'.");
    if (a.name != "3gpp-ut")
        throw std::invalid_argument("the UT array must be a handheld UT from generate_antenna('3GPP-UT') without a grip, but its name is '" + a.name + "'.");
    if (grip > 3)
        throw std::invalid_argument("grip must be 0 to 3.");
    // The label of each element from the signs of its position on the device rectangle
    const arma::uword n = a.n_elements();
    const double X = arma::abs(a.element_pos.row(0)).max(), Y = arma::abs(a.element_pos.row(1)).max(), tol = 1e-6 * std::max(X, Y);
    arma::uvec labels(n);
    for (arma::uword e = 0; e < n; ++e)
    {
        const double x = a.element_pos(0, e), y = a.element_pos(1, e), z = a.element_pos(2, e);
        const int sx = std::abs(x) <= tol ? 0 : (x > 0.0 ? 1 : -1), sy = std::abs(y) <= tol ? 0 : (y > 0.0 ? 1 : -1);
        const bool on_grid = std::abs(z) <= tol && (sx == 0 || std::abs(std::abs(x) - X) <= tol) && (sy == 0 || std::abs(std::abs(y) - Y) <= tol);
        labels[e] = 0;
        for (arma::uword u = 0; u < 8 && on_grid; ++u)
            if (qd_label_sign_x[u] == sx && qd_label_sign_y[u] == sy)
                labels[e] = u + 1;
        if (labels[e] == 0)
            throw std::invalid_argument("the UT array has an element that is not at a location of the handheld UT (edited or turned array).");
    }
    quadriga_lib::arrayant<double> out = a;
    if (grip == 0) // no grip: the array as it is, the self-blocking mode of an array without a grip
        return out;
    {
        const arma::vec f = qd_grip_factors(grip, center_freq, labels);
        for (arma::uword e = 0; e < n; ++e)
            out.e_theta.slice(e) *= f[e], out.e_phi.slice(e) *= f[e];
    }
    out.name = "3gpp-ut-grip" + std::to_string(grip);
    qd_arrayant_mark_valid(out);
    return out;
}

// Fill rule of the custom-shape element tuple [az_3dB, el_3dB, floor_dB]: omitted or NaN beamwidths take bw_default,
// floor_dB (attenuation below the peak, positive) omitted or NaN takes Inf = no floor; returns the arguments of
// qd_generate_arrayant_custom
static void qd_custom_element_fill(const arma::vec &element, double bw_default, double &az_3dB, double &el_3dB, double &rear_gain_lin)
{
    if (element.n_elem > 3)
        throw std::invalid_argument("Input 'element' must have at most 3 entries.");
    az_3dB = (element.n_elem > 0 && !std::isnan(element[0])) ? element[0] : bw_default;
    el_3dB = (element.n_elem > 1 && !std::isnan(element[1])) ? element[1] : bw_default;
    if (!(az_3dB > 0.0))
        throw std::invalid_argument("Input 'element' (az_3dB) must be > 0 degrees (Inf: no taper).");
    if (!(el_3dB > 0.0))
        throw std::invalid_argument("Input 'element' (el_3dB) must be > 0 degrees (Inf: no taper).");
    const double floor_dB = (element.n_elem > 2 && !std::isnan(element[2])) ? element[2] : std::numeric_limits<double>::infinity();
    rear_gain_lin = std::pow(10.0, -0.1 * floor_dB); // Inf: 0
    if (!(floor_dB > 0.0) || rear_gain_lin >= 1.0)   // also floor_dB below the double resolution of 1 - 10^(-x/10)
        throw std::invalid_argument("Input 'element' (floor_dB) must be > 0, the attenuation of the floor in dB below the peak (Inf: no floor).");
}

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!MD
# generate_antenna
Generate an antenna array of a given type

- Creates every built-in antenna: single elements, uniform linear arrays, 3GPP TR 38.901 panel arrays, and the
  handheld UT and CPE devices; [[generate_irs]] creates reflecting surfaces. `type` selects the antenna; the other
  inputs set its parameters
- The result is an [[arrayant]] with one pattern per element, the element positions and the port weights. Ports stay
  separate from the elements unless the flag `"combine"` is set; [[apply_port_weights]] combines them later
- Panel inputs use the TR notation: `P` polarizations, `M` rows, `N` columns, `Mg` and `Ng` panels, and `M_P`, `N_P`
  ports per panel and polarization
- Tuple inputs may be partial: entries left off at the end or set to NaN (0 in `panel`, `pol`, `ports`) take their
  default, e.g. `panel = {4, 8}` is one panel of 4 rows and 8 columns; in `steer`, NaN disables a beam
- An input that the selected type does not take throws

## Declaration:
```
quadriga_lib::arrayant<dtype> quadriga_lib::generate_antenna(
    const std::string &type,
    double res = NAN,
    double center_freq = 299792458.0,
    const double_list &element = {},
    const uint_list &panel = {},
    const double_list &spacing = {},
    const uint_list &pol = {},
    const uint_list &ports = {},
    const double_cube &steer = {},
    const double_list &device_size = {},
    const uint_list &locations = {},
    arma::uword grip = 0,
    const quadriga_lib::arrayant<dtype> &pattern = quadriga_lib::arrayant<dtype>(),
    const flag_list &flags = {});
```

## Inputs:
- **`type`** — Antenna type:<br><br>
   | `type`                       | Antenna                                                                    | Inputs besides `res`, `center_freq`                                                |
   | ---------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
   | `iso` (or `omni`)            | Isotropic element, vertical polarization                                   | none                                                                               |
   | `xpol`                       | Two isotropic elements, vertical and horizontal polarization               | none                                                                               |
   | `dipole` (or `short-dipole`) | Short dipole, vertical polarization                                        | none                                                                               |
   | `half-wave-dipole`           | Half-wave dipole, vertical polarization                                    | none                                                                               |
   | `custom`                     | One element with given beamwidths, peak gain equal to its directivity      | `element`                                                                          |
   | `ula`                        | Uniform linear array of isotropic elements                                 | `panel`, `spacing`, `pol`, `ports`, `steer`, `pattern`, `flags`                    |
   | `3GPP` (or `3gpp`)           | Panel array of 3GPP TR 38.901 clause 7.3                                   | `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `pattern`, `flags`         |
   | `3GPP-UT` (or `3gpp-ut`)     | Handheld UT of 3GPP TR 38.901 clause 7.3                                   | `element`, `pol`, `device_size`, `locations`, `grip`, `pattern`                    |
   | `3GPP-CPE` (or `3gpp-cpe`)   | CPE of 3GPP TR 38.901 clause 7.3                                           | `element`, `pol`, `device_size`, `locations`, `pattern`                            |
- **`res`** *(optional)* — Antenna pattern sampling grid resolution in degrees; 0.1 to 90; the grid has
  `floor(360 / res)` azimuth and `floor(180 / res)` elevation steps; NaN or <= 0: 10° for `iso` and `xpol`, 1°
  otherwise; ignored if `pattern` is given
- **`center_freq`** *(optional)* — Center frequency in Hz; positive; NaN: 299792458 (wavelength 1 m)
- **`element`** *(optional)* — Element parameters per type:
  - `custom` `[az_3dB, el_3dB, floor_dB]`: half-power beamwidths in degrees (> 0, Inf: no taper); floor of the power
    pattern as a positive attenuation in dB below the peak (10: 10 dB below the peak; Inf: no floor); default
    `[90, 90, Inf]`
  - `3GPP` `[phi_3dB, theta_3dB, SLA_V, A_max, G_max]` of TR 38.901 Table 7.3-1: beamwidths in degrees (> 0, Inf: no
    taper); SLA_V and A_max as positive attenuations in dB below the peak, as in the TR (>= 0, Inf: no limit); G_max in
    dBi (finite or NaN); default `[65, 65, 30, 30, 8]`; not together with `pattern`
  - `3GPP-UT`: the same tuple, default `[125, 125, 22.5, 22.5, 5.3]` (Table 7.3-2); `3GPP-CPE`: default
    `[90, 90, 25, 25, 5]`; `[Inf, Inf, NaN, NaN, 0]` is isotropic
- **`panel`** *(optional)* — `[M, N, Mg, Ng]`: elements per column, columns per panel, panels per column, panels per
  row; default 1; at most 1e7 elements per polarization (`ula`: `panel = 8` is a vertical column, `[1, 8]` a horizontal
  row)
- **`spacing`** *(optional)* — `[d_V, d_H, d_gV, d_gH]` in wavelengths: vertical and horizontal element spacing,
  vertical and horizontal panel spacing; >= 0 (0 places elements or panels at the same position); default
  `[0.5, d_V, M·d_V, N·d_H]`
- **`pol`** *(optional)* — `[polarization, model]`. Polarization: 1 = one element (ζ = 0°, vertical), 2 = two elements
  (ζ = 0° and 90°), 3 = two elements (ζ = +45° and -45°). Model of TR 38.901 clause 7.3.2: 1 = the element pattern is
  turned by ζ about its boresight (Model-1, eq. 7.3-3), 2 = the power pattern is kept and the field is split by ζ
  (Model-2, eq. 7.3-4, 7.3-5). Default `[1, 1]`; for `3GPP-UT` with polarization 2 or 3 the default model is 2, which
  gives the reference fields of the handheld model (eq. 7.3-6).
- **`ports`** *(optional)* — `[M_P, N_P]`: ports (transceiver units, TXRUs) per column and per row of a panel and
  polarization; must divide `M` and `N`; default `[M, N]` (one port per element)
- **`steer`** *(optional)* — Beams of the sub-arrays, one `[tilt, pan, gain]` per row: azimuth `pan` and elevation
  `-tilt` in degrees, -90 to 90; gain in dB, -300 to 300, scales the port weights (0: unit power). `[n_beams, 1..3]`:
  all panels get all beams; `[n_beams, 1..3, Mg·Ng]`: one slice per panel (order `mg`, `ng`). Omitted columns: 0; NaN
  in a row disables the beam; default: one beam `[0, 0, 0]`. A non-zero tilt needs `M_P < M`, a non-zero pan `N_P < N`
- **`device_size`** *(optional)* — `[X, Y, Z]` in m (depth, width, height); NaN or left off: the default; `3GPP-UT`
  `[0.15, 0.07, 0]` with X, Y > 0 and Z = 0, `3GPP-CPE` `[0, 0.2, 0.2]` with X = 0 and Y, Z >= 0
- **`locations`** *(optional)* — TR location labels (`3GPP-UT` 1 to 8, `3GPP-CPE` 1 to 9), not 0-based indices; any
  order, repeats allowed; default all
- **`grip`** *(optional)* — Grip of a handheld UT (`3GPP-UT`, TR 38.901 clause 7.6.14.2): 0 = none, 1 = one hand,
  2 = dual hand, 3 = head and one hand; a code, not an index; default 0
- **`pattern`** *(optional)* — Element to use instead of the default element: its field patterns (`e_theta`,
  `e_phi` with their grids) are copied to every element position; its `element_pos`, port
  weights and `center_freq` are not used, the generator sets them; a one-element pattern gets the polarizations of
  `pol`, one with several elements is a polarization set used as given and needs `pol` [1, 1]; empty (no elements): the
  element of the type; for `3GPP-UT`, a `pattern` on an irregular grid is first resampled to a regular one
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"combine"`: combine each port into one pattern at its sub-array center, without the ports of disabled beams;
    needs no memory for the element patterns

## Returns:
- `quadriga_lib::arrayant<dtype>` — Antenna array object; panel arrays have `P·M·N·Mg·Ng` elements and
  `P·M_P·N_P·n_beams·Mg·Ng` ports (`ula`, `3GPP`); with the flag `"combine"`, one element per active port

## Example:
```
// Vertically polarized isotropic antenna, 1 degree grid; custom element with 30 x 20 degree beamwidth at 299792458 Hz
auto iso = quadriga_lib::generate_antenna("iso", 1.0);
auto beam = quadriga_lib::generate_antenna("custom", 1.0, NAN, {30.0, 20.0});

// Table 7.8-2, BS config 1: two 4 x 4 panels 2.5 wavelengths apart, +/-45 deg Model-2, one port per polarization
// and panel, 12 degree electrical downtilt
auto bs = quadriga_lib::generate_antenna("3GPP", 1.0, 6.0e9, {}, {4, 4, 1, 2}, {0.5, 0.5, 2.5, 2.5}, {3, 2}, {1, 1},
                                         {12.0, 0.0});

// FR2 panel with 8 beams per polarization and one stored pattern per port
arma::mat beams = {{0, -45}, {0, -15}, {0, 15}, {0, 45}, {15, -45}, {15, -15}, {15, 15}, {15, 45}};
auto fr2 = quadriga_lib::generate_antenna("3GPP", 1.0, 28.0e9, {}, {16, 16}, {}, {3, 2}, {1, 1}, beams, {}, {}, 0,
                                          {}, "combine");

// Handheld UT at the locations (1, 7, 3, 5) of Table 7.8-2A, Config B
auto ut = quadriga_lib::generate_antenna("3GPP-UT", 1.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5});

// The same UT held in one hand (TR 38.901 clause 7.6.14.2)
auto ut_hand = quadriga_lib::generate_antenna("3GPP-UT", 1.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5}, 1);
```

## Notes:
- **Element tuple** (`3GPP`, `3GPP-UT`, `3GPP-CPE`): entries left off at the end or set to NaN take their default, where
  `theta_3dB` defaults to `phi_3dB` and `A_max` to `SLA_V` (e.g. `3GPP` with `[90]` gives `[90, 90, 30, 30, 8]`);
  `G_max` left off takes the default of the type, NaN sets the peak gain to the directivity
- **Element and port order** (panel arrays): polarization fastest, then row `m` (upward along z), column `n` (along
  +y), panel row `mg`, panel column `ng`, centered on the origin; ports: polarization, then `m_p`, `n_p`, beam, `mg`,
  `ng`
- **Beams** (`ula`, `3GPP`): every sub-array has one port per beam and polarization, all on the same elements, as a
  feed network with switched beams. A panel with fewer beams has NaN rows in its slice. A disabled beam keeps its
  ports with zero weights; the flag `"combine"` leaves them out, and the other ports keep their order. Which ports
  are active and how they share the power is up to the caller
- **Sub-array weights** (`ula`, `3GPP`; TR 38.901 eq. 7.3-1, extended along y): a port feeds $K = M / M_P$ by
  $L = N / N_P$ elements. With tilt $\theta_t$, pan $\varphi_p$ and gain $g$, element $(k, l)$ gets

  $$w_{k,l} = \frac{10^{g/20}}{\sqrt{K L}} \exp\left( j 2\pi \left[ \left(k - \tfrac{K-1}{2}\right) d_V \sin\theta_t - \left(l - \tfrac{L-1}{2}\right) d_H \cos\theta_t \sin\varphi_p \right] \right)$$

  This steers the array factor to azimuth $\varphi_p$ and elevation $-\theta_t$: a positive tilt points the beam down, a
  positive pan toward +y. The element pattern can shift the peak of the port pattern slightly
- **Polarization** (TR 38.901 clause 7.3.2): `pol` 2 has the slants $\zeta = 0°$ and $90°$, `pol` 3 $\zeta = +45°$ and
  $-45°$, element 0 first. Model-1 turns the element by $\zeta$ about its boresight (eq. 7.3-3). Model-2 keeps the power
  pattern $A' = \lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ and sets $F_\theta = \sqrt{A'} \cos\zeta$,
  $F_\phi = \sqrt{A'} \sin\zeta$ (eq. 7.3-4, 7.3-5)
- **`3GPP-UT`** (TR 38.901 clause 7.3): `P` elements at each entry of `locations` (Fig. 7.3-2), polarization fastest.
  Each element is rolled about its boresight by 90° (45° for two field patterns: `pol` 2 or a two-element `pattern`)
  and turned to the bearing $\operatorname{atan2}(y, x)$ of its location (Tables A.6-1, A.6-2). `pol` 1 and 2 with
  their default model are the TR model (eq. 7.3-6 to 7.3-8), other values are extensions. For an element symmetric
  under a 180° roll (every `element` tuple), the other z'' direction of Fig. 7.3-7 is the same antenna with a negated
  port weight
- **Grip loss** (`3GPP-UT`, TR 38.901 clause 7.6.14.2): a hand or head next to the device attenuates the antenna at
  each location by the power loss L of Table 7.6.14.2-2 for the grip and the band of `center_freq`: below 1 GHz (only
  locations 4 and 8, the two-antenna device of the TR; one of them or repeats are an extension), 1 to 8.4 GHz, or 14.5
  to 15.5 GHz, limits included. Other frequencies and, below 1 GHz, other locations throw. Both field components of
  each element at a location are scaled by $10^{-L/20}$, so the gain drops by L, while directivity, positions and port
  weights stay. The default `center_freq` (299792458 Hz, also for NaN) is below 1 GHz. An array holds the loss of its
  own `center_freq`; in a layout, [[set_antenna]] with `grip` generates one array per band. The device orientation of
  a grip is set separately; [[set_grip]] draws the grips of a layout and sets both
- **`3GPP-CPE`**: `P` elements at each entry of `locations` (Fig. 7.3-6 seen from the front, in the y-z plane), facing
  +x. TR 38.901 defines no CPE element; the default is the UE element of TR 38.803 Table 5.2.3.3-1

## See also:
- [[arrayant]] (the returned data structure)
- [[generate_irs]] (reflecting surface with its codebook)
- [[apply_port_weights]] (combines the ports into patterns)
- [[rotate_pattern]] (turns an antenna)
- [[calc_directivity]], [[calc_beamwidth]] (check the generated patterns)
- [[qdant_write]] (stores the antenna in a file)
MD!*/

template <typename dtype>
quadriga_lib::arrayant<dtype> quadriga_lib::generate_antenna(const std::string &type, double res, double center_freq,
                                                             const double_list &element_in, const uint_list &panel_in, const double_list &spacing_in,
                                                             const uint_list &pol_in, const uint_list &ports_in, const double_cube &steer_in,
                                                             const double_list &device_size_in, const uint_list &locations_in, arma::uword grip,
                                                             const arrayant<dtype> &pattern, const flag_list &flags)
{
    flags.check({"combine"});
    const bool apply_weights = flags.has("combine");
    const arma::vec &element = element_in.vec();
    const arma::vec &spacing = spacing_in.vec();
    const arma::vec &device_size = device_size_in.vec();
    const arma::uvec &panel = panel_in.vec();
    const arma::uvec &pol = pol_in.vec();
    const arma::uvec &ports = ports_in.vec();
    const arma::uvec &locations = locations_in.vec();
    arma::cube steer_buf;
    const arma::cube &steer = steer_in.get(steer_buf);
    
    // Inputs per type, as bit masks over the optional inputs below
    const char *name[11] = {"panel", "spacing", "ports", "pol", "steer", "element", "pattern", "combine", "device_size", "locations", "grip"};
    const bool given[11] = {!panel.is_empty(), !spacing.is_empty(), !ports.is_empty(), !pol.is_empty(), !steer.is_empty(),
                            !element.is_empty(), pattern.n_elements() != 0, apply_weights, !device_size.is_empty(), !locations.is_empty(), grip != 0};
    const unsigned ula = 0xDF, tgpp = 0xFF, device = 0x8 | 0x20 | 0x40 | 0x100 | 0x200, ut = device | 0x400;
    const bool handheld = type == "3GPP-UT" || type == "3gpp-ut", cpe = type == "3GPP-CPE" || type == "3gpp-cpe";
    unsigned uses;
    const bool iso = type == "iso" || type == "omni";
    if (iso || type == "xpol" || type == "dipole" || type == "short-dipole" || type == "half-wave-dipole")
        uses = 0;
    else if (type == "custom")
        uses = 0x20;
    else if (type == "ula")
        uses = ula;
    else if (type == "3GPP" || type == "3gpp")
        uses = tgpp;
    else if (handheld || cpe)
        uses = handheld ? ut : device;
    else
        throw std::invalid_argument("Input 'type' has an unsupported value '" + type + "'.");
    if (grip > 3)
        throw std::invalid_argument("Input 'grip' must be 0 (none), 1 (one hand), 2 (dual hand) or 3 (head and one hand).");
    for (unsigned i = 0; i < 11; ++i)
        if (given[i] && !(uses & (1u << i)))
            throw std::invalid_argument(std::string(i == 7 ? "Flag '" : "Input '") + name[i] + "' is not used by type '" + type + "'.");

    if (std::isnan(center_freq))
        center_freq = 299792458.0;
    qd_check_center_freq(center_freq);
    if (std::isnan(res) || res <= 0.0)
        res = (iso || type == "xpol") ? 10.0 : 1.0;

    quadriga_lib::arrayant<dtype> ant;
    if (iso)
        ant = qd_generate_arrayant_iso<dtype>(res);
    else if (type == "xpol")
        ant = qd_generate_arrayant_xpol<dtype>(res);
    else if (type == "dipole" || type == "short-dipole")
        ant = qd_generate_arrayant_dipole<dtype>(res);
    else if (type == "half-wave-dipole")
        ant = qd_generate_arrayant_half_wave_dipole<dtype>(res);
    else if (type == "custom")
    {
        double az_3dB, el_3dB, rear_gain_lin;
        qd_custom_element_fill(element, 90.0, az_3dB, el_3dB, rear_gain_lin);
        ant = qd_generate_arrayant_custom<dtype>(az_3dB, el_3dB, rear_gain_lin, res);
    }
    else if (type == "ula")
    {
        ant = qd_generate_panel_array<dtype>(false, panel, center_freq, spacing, ports, pol, steer, {}, pattern, res, apply_weights);
        ant.name = "ula";
    }
    else if (handheld || cpe)
        ant = qd_generate_device_array<dtype>(handheld, element, pol, pattern, device_size, locations, res, grip, center_freq);
    else
        ant = qd_generate_panel_array<dtype>(true, panel, center_freq, spacing, ports, pol, steer, element, pattern, res, apply_weights);

    ant.center_freq = dtype(center_freq);
    return ant;
}

template quadriga_lib::arrayant<float> quadriga_lib::generate_antenna(const std::string &type, double res, double center_freq,
                                                                      const double_list &element, const uint_list &panel, const double_list &spacing,
                                                                      const uint_list &pol, const uint_list &ports, const double_cube &steer,
                                                                      const double_list &device_size, const uint_list &locations, arma::uword grip,
                                                                      const arrayant<float> &pattern, const flag_list &flags);

template quadriga_lib::arrayant<double> quadriga_lib::generate_antenna(const std::string &type, double res, double center_freq,
                                                                       const double_list &element, const uint_list &panel, const double_list &spacing,
                                                                       const uint_list &pol, const uint_list &ports, const double_cube &steer,
                                                                       const double_list &device_size, const uint_list &locations, arma::uword grip,
                                                                       const arrayant<double> &pattern, const flag_list &flags);

// One end of an IRS codebook, 'name' is "tx" or "rx": checks its inputs and returns the positions in the local frame of the
// IRS or, with plane = true, the unit vectors of the directions, [3, n]
static arma::mat qd_irs_end(const arma::mat &pos, const arma::mat &steer, const double *p_irs, const double *o_irs,
                            const std::string &name, bool &plane)
{
    if (pos.is_empty() == steer.is_empty())
        throw std::invalid_argument("Exactly one of the inputs '" + name + "_pos' and 'steer_" + name + "' must be given.");
    plane = pos.is_empty();
    arma::mat out;
    if (plane)
    {
        if (steer.n_cols > 2)
            throw std::invalid_argument("Input 'steer_" + name + "' must have 1 or 2 columns.");
        out.set_size(3, steer.n_rows);
        for (arma::uword i = 0; i < steer.n_rows; ++i)
        {
            const double tilt = steer(i, 0), pan = steer.n_cols == 2 ? steer(i, 1) : 0.0;
            if (!(std::abs(tilt) <= 90.0 && std::abs(pan) <= 90.0))
                throw std::invalid_argument("Input 'steer_" + name + "' must have values between -90 and 90 degrees.");
            qd_steer_direction(tilt, pan, out.colptr(i));
        }
        return out;
    }
    if (pos.n_rows != 3 && !(pos.n_rows == 1 && pos.n_cols == 3))
        throw std::invalid_argument("Input '" + name + "_pos' must have 3 rows.");
    out = pos.n_rows == 3 ? pos : arma::mat(pos.t());
    double T[9]; // Transposed rotation matrix: global to local
    qd_rotation_matrix(o_irs, T, 1, true);
    for (arma::uword i = 0; i < out.n_cols; ++i)
    {
        double *p = out.colptr(i);
        const double x = p[0] - p_irs[0], y = p[1] - p_irs[1], z = p[2] - p_irs[2];
        for (int j = 0; j < 3; ++j)
            p[j] = T[j] * x + T[j + 3] * y + T[j + 6] * z;
    }
    if (!out.is_finite())
        throw std::invalid_argument("Input '" + name + "_pos' must be finite.");
    return out;
}

/*!MD
# generate_irs
Generate a passive reflecting surface (IRS) with a codebook

- Column i of the port weights is the codebook entry `i_irs = i` of [[get_channels_irs]]; it reflects between one Tx and
  one Rx position or direction. An end with one position or direction uses it for all entries
- Each end, Tx and Rx, is given in one of two ways, which can be mixed:
  - `tx_pos`, `rx_pos`: position in global coordinates (spherical wave, also in the near field), with `irs_pos` and
    `irs_orientation` as in [[get_channels_irs]]
  - `steer_tx`, `steer_rx`: direction in the local frame of the IRS, broadside +x (plane wave)
- The weights are reflection coefficients, not a feed network. With the gain $g$ in dB, element $k$ at the local position
  $\mathbf{r}_k$ gets

  $$w_k = 10^{g/20} \, e^{j(\varphi_{tx,k} + \varphi_{rx,k})}, \quad \varphi_k = \tfrac{2\pi}{\lambda} \left( \lvert \mathbf{p} - \mathbf{r}_k \rvert - \lvert \mathbf{p} \rvert \right) \;\text{or}\; \varphi_k = -\tfrac{2\pi}{\lambda} \, \mathbf{r}_k \cdot \mathbf{u}$$

  for an end at the local position $\mathbf{p}$ or in the direction $\mathbf{u}$. This aligns the propagation phases of the
  path pair at `center_freq`, but not sign changes of the polarization coupling across the surface (possible in the near
  field); 0 dB is $\lvert w_k \rvert = 1$, no loss at the element

## Declaration:
```
quadriga_lib::arrayant<dtype> quadriga_lib::generate_irs(
    double res = 5.0,
    double center_freq = 299792458.0,
    const double_list &element = {},
    const uint_list &panel = {},
    const double_list &spacing = {},
    const uint_list &pol = {},
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    const double_mat &irs_pos = {},
    const double_mat &irs_orientation = {},
    const double_list &gain = {},
    const double_mat &steer_tx = {},
    const double_mat &steer_rx = {});
```

## Inputs:
- **`res`** *(optional)* — Pattern grid resolution in degrees, as in [[generate_antenna]]; NaN or <= 0: 5
- **`element`** *(optional)* — Element as for type `custom` of [[generate_antenna]]; default `[120, 120, Inf]`;
  the peak gain is limited by the cell area (Notes)
- **`center_freq`**, **`panel`**, **`spacing`**, **`pol`** *(optional)* — As for type `3GPP` of [[generate_antenna]], but
  `d_V` and `d_H` must be > 0
- **`tx_pos`**, **`rx_pos`** *(optional)* — Tx and Rx positions in m; `[3, n_codebook]`, or `[3, 1]` or `[1, 3]` for all
  codebook entries; for an NLOS path the bounce next to the IRS (Notes)
- **`irs_pos`** *(optional)* — IRS position in m; `[3, 1]` or `[1, 3]`; required with `tx_pos` or `rx_pos`, otherwise
  not allowed
- **`irs_orientation`** *(optional)* — IRS orientation (bank, tilt, heading) in rad; `[3, 1]` or `[1, 3]`; required with
  `tx_pos` or `rx_pos`, otherwise not allowed
- **`gain`** *(optional)* — Reflection gain in dB, -300 to 300, applied once per reflection; negative: loss; one value or
  `[n_codebook]`; empty: 0
- **`steer_tx`**, **`steer_rx`** *(optional)* — Directions toward the Tx and the Rx instead of their positions,
  `[tilt, pan]` per row as in `steer` of [[generate_antenna]] (azimuth `pan`, elevation `-tilt`, in degrees, -90 to 90);
  `[n_codebook, 2]` or `[1, 2]`; one column: pan 0

## Returns:
- `quadriga_lib::arrayant<dtype>` — IRS array with `P·M·N·Mg·Ng` elements and port weights `[n_elements, n_codebook]`; the
  polarizations at a position have the same weight

## Example:
```
// 32 x 32 elements at 28 GHz, one Tx and two Rx positions, 1 dB reflection loss
arma::mat rx_pos = {{12.0, 13.0}, {-4.0, -3.0}, {1.5, 1.5}};
auto irs = quadriga_lib::generate_irs(5.0, 28.0e9, {}, {32, 32}, {}, {}, {40.0, 10.0, 10.0}, rx_pos,
                                      {10.0, -5.0, 3.0}, {0.0, 0.0, 0.6}, -1.0);
```

## Notes:
- **NLOS paths**: the wave seen by the IRS comes from the bounce next to it: pass the last-bounce position of segment 1
  as `tx_pos` and the first-bounce position of segment 2 as `rx_pos`
- **Use**: only as the IRS array of [[get_channels_irs]]. The weights do not split a port power, so a Tx or Rx antenna
  with these weights has too much gain
- **Element gain**: the peak gain is the directivity of the element, but at most that of its cell, $4\pi \, a_V a_H$
  with the cell size `a_V` by `a_H` in wavelengths: `d_V` by `d_H`, or for overlapping or interleaved panels the
  covered area divided by the number of element positions (duplicates count), the same for all elements. The default
  element is capped up to about 0.53 by 0.53. With capped elements, the surface at 0 dB and normal incidence reflects
  each polarization of its elements like a metal plate of the covered area; larger cells reflect less. Other angles
  follow the element pattern: with the default element, the specular reflection stays within the projected area up to
  about 60° and exceeds it towards grazing, with wide elements or a floor earlier. Mutual coupling is not modeled; a
  positive `gain` is an active surface
- **Grid**: the patterns are smooth, so 5° is enough; very large surfaces of wide elements can use 10°

## See also:
- [[get_channels_irs]] (channels over the IRS)
- [[generate_antenna]] (Tx and Rx antennas)
MD!*/

template <typename dtype>
quadriga_lib::arrayant<dtype> quadriga_lib::generate_irs(double res, double center_freq, const double_list &element_in,
                                                         const uint_list &panel, const double_list &spacing, const uint_list &pol,
                                                         const double_mat &tx_pos_in, const double_mat &rx_pos_in, const double_mat &irs_pos_in,
                                                         const double_mat &irs_orientation_in, const double_list &gain_in,
                                                         const double_mat &steer_tx_in, const double_mat &steer_rx_in)
{
    const arma::mat tx_pos = tx_pos_in.view<double>();
    const arma::mat rx_pos = rx_pos_in.view<double>();
    const arma::mat irs_pos = irs_pos_in.view<double>();
    const arma::mat irs_orientation = irs_orientation_in.view<double>();
    const arma::mat steer_tx = steer_tx_in.view<double>();
    const arma::mat steer_rx = steer_rx_in.view<double>();
    if (std::isnan(center_freq))
        center_freq = 299792458.0;
    qd_check_center_freq(center_freq);
    res = qd_arrayant_grid_resolution(res, 5.0, "res");
    qd_panel_par q = qd_panel_fill(panel.vec(), spacing.vec(), arma::uvec(), pol.vec(), arma::cube());
    if (q.dV == 0.0 || q.dH == 0.0)
        throw std::invalid_argument("Input 'spacing' (d_V, d_H) of an IRS must be > 0.");
    q.beams.reset(); // No ports, the codebook is set below
    double az_3dB, el_3dB, rear_gain_lin;
    qd_custom_element_fill(element_in.vec(), 120.0, az_3dB, el_3dB, rear_gain_lin);

    // Both ends in the local frame
    const double *p_irs = nullptr, *o_irs = nullptr;
    if (!tx_pos.is_empty() || !rx_pos.is_empty())
    {
        if (irs_pos.is_empty() || irs_orientation.is_empty())
            throw std::invalid_argument("Inputs 'irs_pos' and 'irs_orientation' are required with 'tx_pos' or 'rx_pos'.");
        p_irs = qd_xyz(irs_pos, "irs_pos"), o_irs = qd_xyz(irs_orientation, "irs_orientation");
    }
    else if (!irs_pos.is_empty() || !irs_orientation.is_empty())
        throw std::invalid_argument("Inputs 'irs_pos' and 'irs_orientation' are only used with 'tx_pos' or 'rx_pos'.");
    bool plane[2];
    const arma::mat end[2] = {qd_irs_end(tx_pos, steer_tx, p_irs, o_irs, "tx", plane[0]), qd_irs_end(rx_pos, steer_rx, p_irs, o_irs, "rx", plane[1])};
    const arma::vec gain = gain_in.vec().is_empty() ? arma::vec(1, arma::fill::zeros) : gain_in.vec();
    for (const double g : gain)
        if (!(std::abs(g) <= 300.0))
            throw std::invalid_argument("Input 'gain' must have values between -300 and 300 dB.");
    const arma::uword n_codebook = std::max({end[0].n_cols, end[1].n_cols, gain.n_elem});
    for (const arma::uword n : {end[0].n_cols, end[1].n_cols, gain.n_elem})
        if (n != 1 && n != n_codebook)
            throw std::invalid_argument("The Tx end, the Rx end and 'gain' must each have one entry or the same number of entries.");

    // An element collects and reflects at most the power on its cell: peak gain 4 pi a_V a_H, with the mean cell size in
    // wavelengths along each axis, the length that the panels cover together per element (d_V, d_H without overlap)
    const double L_V = double(q.M) * q.dV, L_H = double(q.N) * q.dH;
    const double a_V = (L_V + double(q.Mg - 1) * std::min(q.dgV, L_V)) / double(q.M * q.Mg);
    const double a_H = (L_H + double(q.Ng - 1) * std::min(q.dgH, L_H)) / double(q.N * q.Ng);
    auto pattern = qd_generate_arrayant_custom<dtype>(az_3dB, el_3dB, rear_gain_lin, res);
    const double peak = double(arma::abs(pattern.e_theta).max()), cell = std::sqrt(4.0 * arma::datum::pi * a_V * a_H);
    if (peak > cell)
        pattern.e_theta *= dtype(cell / peak);
    qd_apply_polarization(pattern, q.pol, q.model);
    auto ant = qd_arrayant_panel(pattern, center_freq, q, false);

    const double k0 = 2.0 * arma::datum::pi * center_freq / qd_speed_of_light;
    ant.port_weights.set_size(ant.n_elements(), n_codebook);
    for (arma::uword i = 0; i < n_codebook; ++i)
    {
        const double w_abs = std::pow(10.0, 0.05 * gain[gain.n_elem == 1 ? 0 : i]);
        for (arma::uword k = 0; k < ant.n_elements(); ++k)
        {
            const double y = double(ant.element_pos(1, k)), z = double(ant.element_pos(2, k)); // x = 0
            double phase = 0.0;
            for (int j = 0; j < 2; ++j)
            {
                const double *p = end[j].colptr(end[j].n_cols == 1 ? 0 : i);
                const double dot = y * p[1] + z * p[2];
                if (plane[j])
                    phase -= k0 * dot;
                else // |p - r| - |p| without the cancellation for distant positions
                {
                    const double sum = std::hypot(p[0], p[1] - y, p[2] - z) + std::hypot(p[0], p[1], p[2]);
                    phase += sum == 0.0 ? 0.0 : k0 * (y * y + z * z - 2.0 * dot) / sum;
                }
            }
            if (!std::isfinite(phase))
                throw std::invalid_argument("Inputs 'tx_pos' and 'rx_pos' are too large.");
            ant.port_weights(k, i) = std::complex<dtype>(dtype(w_abs * std::cos(phase)), dtype(w_abs * std::sin(phase)));
        }
    }
    ant.name = "irs";
    qd_arrayant_mark_valid(ant);
    return ant;
}

template quadriga_lib::arrayant<float> quadriga_lib::generate_irs(double res, double center_freq, const double_list &element, const uint_list &panel,
                                                                  const double_list &spacing, const uint_list &pol, const double_mat &tx_pos,
                                                                  const double_mat &rx_pos, const double_mat &irs_pos, const double_mat &irs_orientation,
                                                                  const double_list &gain, const double_mat &steer_tx, const double_mat &steer_rx);

template quadriga_lib::arrayant<double> quadriga_lib::generate_irs(double res, double center_freq, const double_list &element, const uint_list &panel,
                                                                  const double_list &spacing, const uint_list &pol, const double_mat &tx_pos,
                                                                  const double_mat &rx_pos, const double_mat &irs_pos, const double_mat &irs_orientation,
                                                                  const double_list &gain, const double_mat &steer_tx, const double_mat &steer_rx);
