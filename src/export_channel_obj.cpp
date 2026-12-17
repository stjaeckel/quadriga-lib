// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "quadriga_tools.hpp"
#include "qd_number_format.hpp"
#include "qd_helpers_shared.hpp"

#include <cmath>
#include <limits>

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# export_channel_obj
Export propagation paths to a Wavefront OBJ file for 3D visualization

- Writes the paths of ray-traced channels as tubes to an OBJ file and their colors to an MTL file of the same name
  (`.mtl` instead of `.obj`), e.g. for Blender; existing files are overwritten
- Path gain in dB: with coefficients $10 \log_{10} \sum_{r,t} \lvert a_{r,t} \rvert^2$ over all antenna pairs, else
  from `polmat` (sum of the squared entries) times `path_gain` as in [[calc_channel_gain]] or, without it, times the
  free-space gain of the length of the drawn path
- The gain, clipped to `[gain_min_dB, gain_max_dB]`, sets the color (64 steps of `colormap`) and the radius (linear
  from 0 at `gain_min_dB` to `radius_max` at `gain_max_dB`, at least `radius_min`); a path with a radius up to
  0.1 mm is written as a polyline
- Paths below `gain_min_dB` or with a NaN gain, paths with non-finite coordinates and paths whose points all lie
  within twice their tube radius of the start point are left out

## Declaration:
```
void quadriga_lib::export_channel_obj(
    const std::string &fn,
    const channel<dtype> &chan,
    arma::uword max_paths = 0,
    double gain_max_dB = -60.0,
    double gain_min_dB = -140.0,
    const std::string &colormap = "jet",
    const uint_list &i_snap = {},
    double radius_max = 0.05,
    double radius_min = 0.01,
    arma::uword n_edges = 5);
```

## Inputs:
- **`fn`** — Path of the OBJ file, ending in `.obj`
- **`chan`** — Channel, valid and not empty (see [[channel]]), with `center_freq`, `n_interact`, `interact_coord` and
  `coeff` or `polmat`; without `coeff` and `path_gain`, `center_freq` must be positive and finite
- **`max_paths`** *(optional)* — Number of the strongest paths per snapshot to export; 0 = all
- **`gain_max_dB`** *(optional)* — Gain in dB of the largest radius and the last color, finite
- **`gain_min_dB`** *(optional)* — Gain in dB of the first color, finite and below `gain_max_dB`; weaker paths are
  left out
- **`colormap`** *(optional)* — Name of the colormap, see [[colormap]]
- **`i_snap`** *(optional)* — 0-based indices of the snapshots to export, each below `n_snap`; omitted = all
- **`radius_max`** *(optional)* — Tube radius in m at `gain_max_dB`, finite, >= 0
- **`radius_min`** *(optional)* — Smallest tube radius in m, finite, >= 0; at most `radius_max` (a larger value is
  reduced to it)
- **`n_edges`** *(optional)* — Vertices of the tube cross-section, >= 3

## See also:
- [[path_to_tube]] (tube geometry of one path)
- [[colormap]] (the colors)
- [[qrt_file_read]] (ray-traced channels with interaction points)
MD!*/

template <typename dtype>
void quadriga_lib::export_channel_obj(const std::string &fn, const channel<dtype> &chan,
                                      arma::uword max_paths,
                                      double gain_max_dB, double gain_min_dB,
                                      const std::string &colormap,
                                      const uint_list &i_snap_arg,
                                      double radius_max, double radius_min,
                                      arma::uword n_edges)
{
    const arma::uvec &i_snap_sel = i_snap_arg.vec();

    std::string error_message = chan.is_valid();
    if (error_message.length() != 0)
        throw std::invalid_argument("Input 'chan' is not valid: " + error_message);

    if (chan.empty())
        throw std::invalid_argument("Input 'chan' cannot be empty.");

    if (chan.center_freq.empty())
        throw std::invalid_argument("Input 'chan' must contain 'center_freq'.");

    if (chan.n_interact.empty() || chan.interact_coord.empty())
        throw std::invalid_argument("Input 'chan' must contain 'n_interact' and 'interact_coord'.");

    if (chan.polmat.empty() && chan.coeff.empty())
        throw std::invalid_argument("Input 'chan' must contain 'coeff' or 'polmat'.");

    if (n_edges < 3)
        throw std::invalid_argument("Input 'n_edges' must be at least 3.");

    if (!std::isfinite(gain_max_dB) || !std::isfinite(gain_min_dB) || !(gain_max_dB > gain_min_dB))
        throw std::invalid_argument("Inputs 'gain_max_dB' and 'gain_min_dB' must be finite, with 'gain_max_dB' larger than 'gain_min_dB'.");

    std::string fn_suffix = ".obj";
    std::string fn_mtl;

    if (fn.size() >= fn_suffix.size() &&
        fn.compare(fn.size() - fn_suffix.size(), fn_suffix.size(), fn_suffix) == 0)
    {
        fn_mtl = fn.substr(0, fn.size() - fn_suffix.size()) + ".mtl";
    }
    else
        throw std::invalid_argument("Input 'fn' must end with '.obj'.");

    // Extract the file name from the path
    std::string fn_mtl_base;
    arma::uword pos = fn_mtl.find_last_of("/");
    if (pos != std::string::npos)
        fn_mtl_base = fn_mtl.substr(pos + 1ULL);
    else
        fn_mtl_base = fn_mtl;

    arma::uword n_snap_in = chan.n_snap();
    arma::uword n_rx = chan.n_rx();
    arma::uword n_tx = chan.n_tx();

    const arma::uvec i_snap = (i_snap_sel.n_elem == 0ULL) ? arma::regspace<arma::uvec>(0ULL, n_snap_in - 1ULL) : i_snap_sel;

    if (arma::any(i_snap >= n_snap_in))
        throw std::invalid_argument("Input 'i_snap' contains an index that is out of range.");

    arma::uword n_snap_out = i_snap.n_elem;

    // Polmat without path_gain: the free-space gain of the drawn path needs the frequency; path_gain is a linear power
    const bool use_path_gain = chan.coeff.empty() && !chan.path_gain.empty();
    const bool use_fspl = chan.coeff.empty() && chan.path_gain.empty();
    for (const arma::uword s : i_snap)
    {
        const double f = (double)chan.center_freq(chan.center_freq.n_elem > 1ULL ? s : 0ULL);
        if (use_fspl && (!(f > 0.0) || !std::isfinite(f)))
            throw std::invalid_argument("Input 'chan': 'center_freq' must be positive and finite for the free-space gain of 'polmat' without 'path_gain'.");
        if (use_path_gain)
            qd_check_finite_nonneg(chan.path_gain[s].memptr(), chan.path_gain[s].n_elem, "chan.path_gain");
    }

    if (!std::isfinite(radius_min) || !std::isfinite(radius_max))
        throw std::invalid_argument("Inputs 'radius_max' and 'radius_min' must be finite.");
    if (radius_min < 0.0 || radius_max < 0.0)
        throw std::invalid_argument("Inputs 'radius_max' and 'radius_min' cannot be negative.");

    // Make sure that the minimum radius is smaller than the maximum
    radius_min = (radius_min < radius_max) ? radius_min : radius_max;

    // Colormap
    arma::uchar_mat cmap = quadriga_lib::colormap(colormap);
    arma::uword n_cmap = (arma::uword)cmap.n_rows;

    // The file holds single precision: a position beyond the range of a float is an error before a file is opened
    qd_num::check_range(chan.tx_pos.memptr(), chan.tx_pos.n_elem, "chan");
    qd_num::check_range(chan.rx_pos.memptr(), chan.rx_pos.n_elem, "chan");
    for (const auto &c : chan.interact_coord)
        qd_num::check_range(c.memptr(), c.n_elem, "chan");

    // Export colormap to material file
    std::ofstream outFile(fn_mtl);
    std::string line; // numbers go to the files as text of qd_num, independent of the locale
    if (outFile.is_open())
    {
        outFile << "# QuaDRiGa " << "path data colormap\n\n";
        for (arma::uword i = 0ULL; i < n_cmap; ++i)
        {
            double R = (double)cmap(i, 0ULL) / 255.0;
            double G = (double)cmap(i, 1ULL) / 255.0;
            double B = (double)cmap(i, 2ULL) / 255.0;
            line = "newmtl QuaDRiGa_PATH_" + colormap + "_";
            qd_num::append_int(line, i, 2);
            line += "\nKd ";
            qd_num::append_fixed(line, R, 6, false), line += ' ', qd_num::append_fixed(line, G, 6, false), line += ' ';
            qd_num::append_fixed(line, B, 6, false), line += "\n\n";
            outFile << line;
        }
        outFile.close();
    }
    else
        throw std::runtime_error("Cannot write file '" + fn_mtl + "'.");

    // Export paths to OBJ file
    outFile = std::ofstream(fn);
    if (outFile.is_open())
    {
        outFile << "# QuaDRiGa Path OBJ File\n";
        outFile << "mtllib " << fn_mtl_base << "\n";
    }
    else
        throw std::runtime_error("Cannot write file '" + fn + "'.");

    bool moving_tx = chan.tx_pos.n_cols != 1ULL;
    bool moving_rx = chan.rx_pos.n_cols != 1ULL;

    arma::uword vert_counter = 0ULL;
    for (arma::uword i_snap_out = 0ULL; i_snap_out < n_snap_out; ++i_snap_out)
    {
        arma::uword i_snap_in = i_snap(i_snap_out);

        // Extract path coordinates
        dtype tx = moving_tx ? chan.tx_pos(0ULL, i_snap_in) : chan.tx_pos(0ULL, 0ULL);
        dtype ty = moving_tx ? chan.tx_pos(1ULL, i_snap_in) : chan.tx_pos(1ULL, 0ULL);
        dtype tz = moving_tx ? chan.tx_pos(2ULL, i_snap_in) : chan.tx_pos(2ULL, 0ULL);

        // Free-space gain in dB at 1 m (center_freq checked above)
        dtype gainF = (dtype)0.0;
        if (use_fspl)
            gainF = (dtype)-32.45 - (dtype)20.0 * std::log10(chan.center_freq(chan.center_freq.n_elem > 1ULL ? i_snap_in : 0ULL) * (dtype)1.0e-9);

        dtype rx = moving_rx ? chan.rx_pos(0ULL, i_snap_in) : chan.rx_pos(0ULL, 0ULL);
        dtype ry = moving_rx ? chan.rx_pos(1ULL, i_snap_in) : chan.rx_pos(1ULL, 0ULL);
        dtype rz = moving_rx ? chan.rx_pos(2ULL, i_snap_in) : chan.rx_pos(2ULL, 0ULL);

        // Calculate path coordinates
        arma::Col<dtype> path_length;
        std::vector<arma::Mat<dtype>> path_coord;
        quadriga_lib::coord2path<dtype>(arma::Col<dtype>{tx, ty, tz}, arma::Col<dtype>{rx, ry, rz}, chan.n_interact[i_snap_in], chan.interact_coord[i_snap_in],
                                        {}, &path_length, nullptr, nullptr, nullptr, &path_coord);

        // Calculate path power, color index and tube radius
        arma::uword n_path = path_coord.size();
        arma::Col<dtype> path_power_dB(n_path);
        arma::s32_vec color_index(n_path);
        arma::vec path_radius(n_path);
        const dtype *p_path_gain = use_path_gain ? chan.path_gain[i_snap_in].memptr() : nullptr;

        for (arma::uword i_path = 0ULL; i_path < n_path; ++i_path)
        {
            dtype p = (dtype)0.0;
            if (!chan.coeff.empty()) // Use MIMO coefficients
            {
                const std::complex<dtype> *C = chan.coeff[i_snap_in].slice_memptr(i_path);
                for (arma::uword i = 0ULL; i < n_rx * n_tx; ++i)
                    p += std::norm(C[i]);
                p = (dtype)10.0 * std::log10(p);
            }
            else // Use polmat with path_gain, else with the free-space gain of the drawn path length
            {
                const dtype *p_xpr = chan.polmat[i_snap_in].colptr(i_path);
                for (arma::uword m = 0ULL; m < 8ULL; ++m) // sum( polmat(:,n).^2 )
                    p += p_xpr[m] * p_xpr[m];
                p = (dtype)10.0 * std::log10(p);
                if (p_path_gain)
                    p += (dtype)10.0 * std::log10(p_path_gain[i_path]);
                else
                    p += gainF - (dtype)20.0 * std::log10(path_length(i_path));
            }
            path_power_dB(i_path) = std::isnan(p) ? -std::numeric_limits<dtype>::infinity() : p; // NaN: left out

            // Share of the gain range in double: the clamped power gives a color index in [0, 63] and the radius;
            // NaN gives 0 (and is left out below), the difference of the float limits may overflow
            double t = ((double)p - gain_min_dB) / (gain_max_dB - gain_min_dB);
            t = (t > 1.0) ? 1.0 : (t > 0.0 ? t : 0.0);
            color_index(i_path) = ((double)p >= gain_min_dB) ? (int)std::lround(63.0 * t) : -1; // NaN power is excluded
            double radius = radius_max * t;
            radius = (radius < radius_min) ? radius_min : radius;
            path_radius(i_path) = radius;

            // Paths with non-finite coordinates cannot be drawn
            const arma::Mat<dtype> &pc = path_coord[i_path];
            if (!pc.is_finite())
                color_index(i_path) = -1;

            // Nor paths whose points all lie within twice the radius of the start (path_to_tube merges them): a margin of
            // 1e-6 keeps the decision on the same side as in path_to_tube
            const double limit = 2.0 * (double)(dtype)radius * (1.0 + 1.0e-6);
            bool extends = false;
            for (arma::uword i = 1ULL; i < pc.n_cols && !extends; ++i)
            {
                double dx = (double)pc(0ULL, i) - (double)pc(0ULL, 0ULL);
                double dy = (double)pc(1ULL, i) - (double)pc(1ULL, 0ULL);
                double dz = (double)pc(2ULL, i) - (double)pc(2ULL, 0ULL);
                extends = std::sqrt(dx * dx + dy * dy + dz * dz) > limit;
            }
            if (!extends)
                color_index(i_path) = -1;
        }

        // Sort the path power in decreasing order and return the indices
        arma::uvec pow_indices = arma::sort_index(path_power_dB, "descend");
        arma::uword *i_pow_sorted = pow_indices.memptr();

        // Limit the number of paths that should be shown; only drawn paths count
        if (max_paths != 0ULL)
            for (arma::uword i = 0ULL, n_drawn = 0ULL; i < n_path; ++i)
                if (color_index(i_pow_sorted[i]) >= 0 && ++n_drawn > max_paths)
                    color_index(i_pow_sorted[i]) = -1;

        // Write some descriptive information
        line = "\n# Snapshot ";
        qd_num::append_int(line, i_snap_in), line += '\n';
        outFile << line;
        outFile << "#  No.   Length[m]     Gain[dB]   ID" << "\n";

        for (arma::uword i_path = 0ULL; i_path < n_path; ++i_path)
        {
            arma::uword i_path_sorted = i_pow_sorted[i_path];
            dtype l = path_length(i_path_sorted);
            dtype p = path_power_dB(i_path_sorted);

            if (p > (dtype)-200.0)
            {
                line = "# ";
                qd_num::append_int(line, i_path, 4);
                line += ' ';
                if (l < 1000.0f)
                    line += ' ';
                if (l < 100.0f)
                    line += ' ';
                if (l < 10.0f)
                    line += ' ';
                qd_num::append_fixed(line, (double)l, 6, false);
                line += "  ";
                if (p > -100.0f)
                    line += ' ';
                if (p > -10.0f)
                    line += ' ';
                if (p > 10.0f)
                    line += ' ';
                else if (p > 0.0f)
                    line += "  ";

                qd_num::append_fixed(line, (double)p, 6, false);

                if (color_index(i_path_sorted) >= 10)
                    line += "   ", qd_num::append_int(line, color_index(i_path_sorted));
                else if (color_index(i_path_sorted) >= 0)
                    line += "    ", qd_num::append_int(line, color_index(i_path_sorted));

                line += '\n';
                outFile << line;
            }
        }

        // Write OBJ elements; vertices as the shortest text that reads back as the same value
        auto vertex_line = [&line](dtype x, dtype y, dtype z) -> const std::string &
        {
            line = "v ";
            qd_num::append(line, x), line += ' ', qd_num::append(line, y), line += ' ', qd_num::append(line, z);
            line += '\n';
            return line;
        };
        auto usemtl_line = [&line, &colormap](int i_color) -> const std::string &
        {
            line = "usemtl QuaDRiGa_PATH_" + colormap + "_";
            qd_num::append_int(line, i_color, 2), line += '\n';
            return line;
        };
        for (arma::uword i_path = 0ULL; i_path < n_path; ++i_path)
        {
            arma::uword i_path_sorted = i_pow_sorted[i_path];
            if (color_index(i_path_sorted) >= 0)
            {
                const double radius = path_radius(i_path_sorted);

                // Write object name to OBJ file
                line = "\no QuaDRiGa_path_s";
                qd_num::append_int(line, i_snap_in, 4), line += "_p", qd_num::append_int(line, i_path, 4), line += '\n';
                outFile << line;

                ++vert_counter;
                if (radius > 1.0e-4)
                {
                    // Calculate vertices and faces
                    arma::Mat<dtype> vert;
                    arma::umat faces;
                    quadriga_lib::path_to_tube(path_coord[i_path_sorted], radius, (arma::uword)n_edges, &vert, &faces);

                    // Write vertices to file
                    arma::uword n_vert = vert.n_cols;
                    for (arma::uword iV = 0ULL; iV < n_vert; ++iV)
                        outFile << vertex_line(vert(0ULL, iV), vert(1ULL, iV), vert(2ULL, iV));

                    outFile << usemtl_line(color_index(i_path_sorted));

                    // Write faces to file
                    arma::uword n_faces = faces.n_cols;
                    for (arma::uword iF = 0ULL; iF < n_faces; ++iF)
                    {
                        line = "f ";
                        for (arma::uword k = 0ULL; k < 4ULL; ++k)
                            qd_num::append_int(line, faces(k, iF) + vert_counter), line += k == 3ULL ? '\n' : ' ';
                        outFile << line;
                    }

                    vert_counter += vert.n_cols - 1ULL;
                }
                else
                {
                    // Write vertices to file
                    const arma::Mat<dtype> &pc = path_coord[i_path_sorted];
                    arma::uword n_vert = pc.n_cols;
                    for (arma::uword iV = 0ULL; iV < n_vert; ++iV)
                        outFile << vertex_line(pc(0ULL, iV), pc(1ULL, iV), pc(2ULL, iV));

                    outFile << usemtl_line(color_index(i_path_sorted));

                    for (arma::uword iV = 0ULL; iV < n_vert - 1ULL; ++iV)
                    {
                        line = "l ";
                        qd_num::append_int(line, vert_counter), line += ' ', qd_num::append_int(line, vert_counter + 1ULL);
                        line += '\n';
                        outFile << line;
                        ++vert_counter;
                    }
                }
            }
        }
    }
    outFile.close();
}

template void quadriga_lib::export_channel_obj(const std::string &fn, const channel<float> &chan, arma::uword max_paths,
                                               double gain_max_dB, double gain_min_dB, const std::string &colormap,
                                               const uint_list &i_snap, double radius_max, double radius_min,
                                               arma::uword n_edges);
template void quadriga_lib::export_channel_obj(const std::string &fn, const channel<double> &chan, arma::uword max_paths,
                                               double gain_max_dB, double gain_min_dB, const std::string &colormap,
                                               const uint_list &i_snap, double radius_max, double radius_min,
                                               arma::uword n_edges);
