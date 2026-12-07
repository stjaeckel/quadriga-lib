// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Ray-tracing engine: calc_diffraction_gain (levels of detail, sub-meshes, all outputs, EM and scalar mode, thin
// layers, free-space loss and phase options) and ray_mesh_interact (all interaction types, beams, all outputs, compact
// mode) on small fuzzed meshes, material tables and rays; face indices from ray_triangle_intersect or fuzzed

#include "fuzz_target.hpp"
#include "../../catch2_tests/qd_test_flags.hpp"
#include <unordered_map>

void fuzz_seeds(const fz::seeds &) {}

// A coordinate: often a small integer (co-located points, edges and parallel faces), else a fuzzed value
template <typename T>
static T coord(fz::input &in)
{
    return in.ConsumeBool() ? T(in.ConsumeIntegralInRange<int>(-3, 3)) : in.value<T>();
}

template <typename T>
static arma::Mat<T> geo(fz::input &in, arma::uword n_rows, arma::uword n_cols)
{
    arma::Mat<T> x(n_rows, n_cols);
    for (auto &v : x)
        v = coord<T>(in);
    return x;
}

// A size that mostly matches n: n, sometimes 0, n - 1 or n + 1
static arma::uword near(fz::input &in, arma::uword n)
{
    switch (in.ConsumeIntegralInRange<int>(0, 9))
    {
    case 0:
        return 0;
    case 1:
        return n == 0 ? 0 : n - 1;
    case 2:
        return n + 1;
    default:
        return n;
    }
}

// Material table: n_mtl materials; columns of the ITU / acoustic table, some missing or of wrong length
template <typename T>
static std::unordered_map<std::string, std::vector<T>> materials(fz::input &in, arma::uword n_mtl)
{
    static const char *names[] = {"a", "b", "c", "d", "att", "attB", "alpha", "alphaB", "fRef", "thickness", "density", "speed"};
    std::unordered_map<std::string, std::vector<T>> m;
    for (const char *nm : names)
    {
        if (in.ConsumeIntegralInRange<int>(0, 7) == 0)
            continue;
        std::vector<T> col(near(in, n_mtl));
        for (auto &v : col)
            v = in.ConsumeBool() ? T(in.ConsumeIntegralInRange<int>(0, 20)) : in.value<T>();
        m[nm] = col;
    }
    return m;
}

template <typename T>
static void run(fz::input &in)
{
    const arma::uword n_mesh = in.size(8), n_mtl = in.size(3);
    arma::Mat<T> mesh = geo<T>(in, n_mesh, near(in, 9));
    arma::uvec mtl_ind(near(in, n_mesh));
    for (auto &v : mtl_ind)
        v = in.ConsumeIntegralInRange<arma::uword>(0, n_mtl + 1);
    auto mtl_prop = materials<T>(in, n_mtl);
    const bool scalar_mode = in.ConsumeBool();
    const double freq = in.ConsumeBool() ? (scalar_mode ? 1000.0 : 3.5e9) : (double)in.value<T>();

    // Diffraction gain
    {
        const arma::uword n_pos = in.size(6);
        arma::Mat<T> orig = geo<T>(in, n_pos, near(in, 3)), dest = geo<T>(in, near(in, n_pos), 3);
        const int lod = in.ConsumeIntegralInRange<int>(-1, 8);
        const double thin = in.ConsumeBool() ? 0.0 : (double)in.value<T>();
        const bool fspl = in.ConsumeBool(), phase = in.ConsumeBool();
        const int mask = in.ConsumeIntegralInRange<int>(0, 7);
        arma::Col<T> gain;
        arma::Mat<T> polmat;
        arma::Cube<T> crd;
        arma::u32_vec smi;
        if (in.ConsumeBool() && n_mesh > 0)
        {
            smi.set_size(in.size(3));
            for (auto &v : smi)
                v = (unsigned)in.index(n_mesh);
        }
        fz::clean([&] { quadriga_lib::calc_diffraction_gain<T>(orig, dest, mesh, mtl_ind, mtl_prop, freq, lod,
                                                                (mask & 1) ? &gain : nullptr, (mask & 2) ? &polmat : nullptr,
                                                                (mask & 4) ? &crd : nullptr, 0, smi, 1, 0,
                                                                qdt_flags({{"scalar", scalar_mode}, {"fspl", fspl}, {"phase", phase}}), thin); });
    }

    // Ray-mesh interaction
    {
        const int type = in.ConsumeIntegralInRange<int>(-1, 6);
        const arma::uword n_ray = in.size(6);
        arma::Mat<T> orig = geo<T>(in, n_ray, near(in, 3)), dest = geo<T>(in, near(in, n_ray), 3);
        arma::u32_vec fbs_ind(near(in, n_ray)), sbs_ind(near(in, n_ray));
        for (auto &v : fbs_ind)
            v = (unsigned)in.ConsumeIntegralInRange<arma::uword>(0, n_mesh + 1);
        for (auto &v : sbs_ind)
            v = (unsigned)in.ConsumeIntegralInRange<arma::uword>(0, n_mesh + 1);
        // Face indices of the real hits in some inputs
        if (in.ConsumeBool() && n_ray > 0 && n_mesh > 0 && mesh.n_cols == 9 && orig.n_cols == 3 && dest.n_rows == n_ray)
            fz::clean([&] { quadriga_lib::ray_triangle_intersect<T>(orig, dest, mesh, nullptr, nullptr, nullptr, &fbs_ind, &sbs_ind); });
        const bool use_beam = in.ConsumeBool();
        arma::Mat<T> trivec = geo<T>(in, near(in, n_ray), near(in, 9));
        arma::Mat<T> tridir = geo<T>(in, near(in, n_ray), in.ConsumeBool() ? 6 : near(in, 9));
        const int mask = in.ConsumeIntegralInRange<int>(0, (1 << 16) - 1);
        const bool compact = in.ConsumeBool();
        arma::Mat<T> origN, destN, fbsN, sbsN, polmatN, trivecN, tridirN, normalN, pathN;
        arma::Col<T> gainN, angleN, thickN, edgeN;
        std::vector<uint8_t> typeN;
        arma::u32_vec rayN;
        auto o = [&](int bit, auto *p) { return (mask & (1 << bit)) ? p : nullptr; };
        fz::clean([&] { quadriga_lib::ray_mesh_interact<T>(type, freq, &orig, &dest, &mesh, &mtl_ind, &mtl_prop, &fbs_ind, &sbs_ind,
                                                            use_beam ? &trivec : nullptr, use_beam ? &tridir : nullptr,
                                                            o(0, &origN), o(1, &destN), o(2, &fbsN), o(3, &sbsN), o(4, &gainN), o(5, &polmatN),
                                                            o(6, &trivecN), o(7, &tridirN), o(8, &angleN), o(9, &thickN), o(10, &edgeN),
                                                            o(11, &normalN), o(12, &typeN), o(13, &pathN), qdt_flags({{"compact", compact}}), o(14, &rayN)); });
    }
}

void fuzz_one(const uint8_t *data, size_t size)
{
    fz::input in(data, size);
    if (in.ConsumeBool())
        run<double>(in);
    else
        run<float>(in);
}
