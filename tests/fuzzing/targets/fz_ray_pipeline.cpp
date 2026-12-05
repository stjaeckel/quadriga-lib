// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Ray-tracing pipeline: ray_init (all outputs, sub-meshes, bounding boxes, receive points), then a few iterations of
// ray_triangle_intersect, ray_subdivide_flag, ray_commit and ray_progress on a small fuzzed mesh (triangles or boxes)
// and material table (EM or scalar), with fuzzed limits and options and mismatched sizes in some inputs; float only,
// as the API

#include "fuzz_target.hpp"
#include <unordered_map>

void fuzz_seeds(const fz::seeds &) {}

// A coordinate: often a small integer, else a value in [-10, 10] or a fuzzed value
static float coord(fz::input &in)
{
    switch (in.ConsumeIntegralInRange<int>(0, 5))
    {
    case 0:
        return in.value<float>();
    case 1:
    case 2:
        return float(in.ConsumeIntegralInRange<int>(-4, 4));
    default:
        return in.ConsumeFloatingPointInRange<float>(-10.0f, 10.0f);
    }
}

static arma::fmat geo(fz::input &in, arma::uword n_rows, arma::uword n_cols)
{
    arma::fmat x(n_rows, n_cols);
    for (auto &v : x)
        v = coord(in);
    return x;
}

// A size that mostly matches n: n, sometimes 0, n - 1 or n + 1
static arma::uword near(fz::input &in, arma::uword n)
{
    switch (in.ConsumeIntegralInRange<int>(0, 15))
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

// Axis-aligned box as 12 triangles
static arma::fmat box(float x0, float y0, float z0, float a)
{
    const float v[8][3] = {{x0, y0, z0}, {x0 + a, y0, z0}, {x0 + a, y0 + a, z0}, {x0, y0 + a, z0},
                           {x0, y0, z0 + a}, {x0 + a, y0, z0 + a}, {x0 + a, y0 + a, z0 + a}, {x0, y0 + a, z0 + a}};
    const int f[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                          {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    arma::fmat m(12, 9);
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                m(i, 3 * j + k) = v[f[i][j]][k];
    return m;
}

// Material table: n_mtl materials; columns of the EM and the acoustic table, some missing or of wrong length
static std::unordered_map<std::string, std::vector<float>> materials(fz::input &in, arma::uword n_mtl, bool scalar)
{
    static const char *names[] = {"a", "b", "c", "d", "att", "attB", "alpha", "alphaB", "fRef", "thickness", "density", "speed"};
    std::unordered_map<std::string, std::vector<float>> m;
    for (const char *nm : names)
    {
        const std::string s = nm;
        const bool em_col = s == "a" || s == "b" || s == "c" || s == "d";
        if (in.ConsumeIntegralInRange<int>(0, 7) == 0 || (scalar == em_col && in.ConsumeBool()))
            continue;
        std::vector<float> col(near(in, n_mtl));
        for (auto &v : col)
            v = in.ConsumeIntegralInRange<int>(0, 2) != 0 ? float(in.ConsumeIntegralInRange<int>(0, 20)) * 0.25f : in.value<float>();
        m[nm] = col;
    }
    return m;
}

void fuzz_one(const uint8_t *data, size_t size)
{
    fz::input in(data, size);
    const bool scalar = in.ConsumeIntegralInRange<int>(0, 3) == 0;

    // Mesh: fuzzed triangles or boxes with fuzzed vertex changes
    arma::fmat mesh;
    if (in.ConsumeBool())
        mesh = geo(in, in.size(8), near(in, 9));
    else
    {
        const arma::uword n_box = 1 + in.size(2);
        for (arma::uword b = 0; b < n_box; ++b)
            mesh = arma::join_cols(mesh, box(coord(in), coord(in), coord(in), in.ConsumeBool() ? 2.0f : coord(in)));
        for (int k = in.ConsumeIntegralInRange<int>(0, 3); k > 0; --k)
            mesh(in.ConsumeIntegralInRange<arma::uword>(0, mesh.n_elem - 1)) = coord(in);
    }
    const arma::uword n_mesh = mesh.n_rows, n_mtl = 1 + in.size(3);
    arma::uvec mtl_ind(near(in, n_mesh));
    for (auto &v : mtl_ind)
        v = in.ConsumeIntegralInRange<arma::uword>(in.ConsumeIntegralInRange<int>(0, 7) == 0 ? 0 : 1, n_mtl + (in.ConsumeIntegralInRange<int>(0, 7) == 0));
    auto mtl_prop = materials(in, n_mtl, scalar);

    arma::fvec fc(1 + in.size(3));
    for (auto &v : fc)
        v = in.ConsumeIntegralInRange<int>(0, 5) == 0 ? in.value<float>() : (scalar ? float(125 << in.ConsumeIntegralInRange<int>(0, 6)) : float(1e9 * (1 + in.ConsumeIntegralInRange<int>(0, 60))));
    if (in.ConsumeIntegralInRange<int>(0, 15) == 0)
        fc.reset();
    arma::fmat orig_pos = geo(in, 3, 1);
    if (in.ConsumeIntegralInRange<int>(0, 7) == 0)
        orig_pos = geo(in, in.size(3), in.size(3));
    const float max_len = in.ConsumeBool() ? 100.0f : in.value<float>();

    // Sub-meshes and receive points
    arma::u32_vec smi;
    arma::fmat aabb;
    if (in.ConsumeBool() && n_mesh > 0)
    {
        smi.set_size(1 + in.size(2));
        smi(0) = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? (unsigned)in.index(n_mesh) : 0;
        for (arma::uword i = 1; i < smi.n_elem; ++i)
            smi(i) = (unsigned)in.index(n_mesh);
        if (in.ConsumeIntegralInRange<int>(0, 3) != 0)
            fz::clean([&] { aabb = quadriga_lib::triangle_mesh_aabb<float>(mesh, smi); });
        else
            aabb = geo(in, near(in, smi.n_elem), near(in, 6));
    }
    const arma::uword n_pts = in.size(4);
    arma::fmat rx_points = geo(in, n_pts, near(in, 3));

    // Ray init
    const arma::uword n_target = in.ConsumeIntegralInRange<int>(0, 7) == 0 ? in.size(400) : in.size(40);
    // Frequency count: mostly that of the list, sometimes any count up to the path layout limit of 127. Counts above
    // 127 make ray_init end the process instead of throwing; libFuzzer learns any branch to them, and as each such
    // input ends its fuzzing job, the later calls were hardly reached. Allow up to 255 again once ray_init checks it.
    arma::uword n_freq = fc.n_elem;
    if (in.ConsumeIntegralInRange<int>(0, 7) == 0)
        n_freq = in.size(127);
    const int imask = in.ConsumeIntegralInRange<int>(0, 1023);
    const bool all_out = in.ConsumeIntegralInRange<int>(0, 3) != 0;
    auto o = [&](int bit, auto *p) { return (all_out || (imask & (1 << bit))) ? p : nullptr; };
    arma::fmat orig, dest, trivec, tridir, acc_dist;
    arma::Col<short> mprev, mcur, mbuf;
    arma::fcube pdir;
    std::vector<quadriga_lib::path> paths;
    arma::uword n_ray = 0;
    fz::clean([&] { n_ray = quadriga_lib::ray_init(n_target, n_freq, orig_pos, max_len, o(0, &orig), o(1, &dest), o(2, &trivec),
                                                   o(3, &tridir), o(4, &mprev), o(5, &mcur), o(6, &mbuf), o(7, &pdir), o(8, &acc_dist),
                                                   o(9, &paths), in.ConsumeBool() ? mesh : arma::fmat(), smi,
                                                   in.ConsumeBool() ? aabb : arma::fmat(), in.ConsumeBool() ? rx_points : arma::fmat(), scalar); });
    (void)n_ray;

    // Options
    const uint8_t max_int = in.ConsumeBool() ? 3 : in.ConsumeIntegral<uint8_t>();
    const uint8_t max_ref = in.ConsumeBool() ? 2 : in.ConsumeIntegral<uint8_t>();
    const uint8_t max_tra = in.ConsumeBool() ? 2 : in.ConsumeIntegral<uint8_t>();
    const uint8_t max_sub = in.ConsumeBool() ? 1 : in.ConsumeIntegralInRange<uint8_t>(0, 4);
    const float min_gain = in.ConsumeBool() ? -140.0f : in.value<float>();
    const float sub_tol = in.ConsumeBool() ? 3.0f : in.value<float>();
    const float thin = in.ConsumeBool() ? 0.15f : in.value<float>();
    const bool refr = in.ConsumeBool(), use_beam = in.ConsumeIntegralInRange<int>(0, 3) != 0;
    const uint8_t min_seg = in.ConsumeIntegralInRange<uint8_t>(0, 3);
    const bool ign_direct = in.ConsumeBool();
    const float max_len_c = in.ConsumeBool() ? max_len : in.value<float>();

    std::vector<quadriga_lib::path> commit;
    const int n_iter = in.ConsumeIntegralInRange<int>(1, 4);
    for (int it = 0; it < n_iter; ++it)
    {
        if (orig.n_rows == 0 || orig.n_rows > 4000)
            break;
        arma::u32_vec fbs, sbs, nint;
        if (mesh.n_cols == 9 && orig.n_cols == 3 && dest.n_rows == orig.n_rows && dest.n_cols == 3)
            fz::clean([&] { quadriga_lib::ray_triangle_intersect<float>(orig, dest, mesh, nullptr, nullptr, &nint, &fbs, &sbs, smi, aabb); });
        if (in.ConsumeIntegralInRange<int>(0, 7) == 0)
        {
            fbs.set_size(near(in, orig.n_rows));
            for (auto &v : fbs)
                v = (unsigned)in.ConsumeIntegralInRange<arma::uword>(0, n_mesh + 1);
        }

        std::vector<bool> flag;
        fz::clean([&] { quadriga_lib::ray_subdivide_flag(mesh, orig, dest, fbs, trivec, tridir, paths, mcur, flag, max_int, max_sub, sub_tol); });
        if (in.ConsumeIntegralInRange<int>(0, 15) == 0)
            flag.resize(near(in, flag.size()), true);

        arma::u32_vec point_ind, sub_cloud;
        fz::clean([&] { quadriga_lib::ray_commit(paths, commit, mesh, mtl_prop, fc, orig, fbs, trivec, tridir, mcur, rx_points,
                                                 sub_cloud, point_ind, flag, max_len_c, min_gain, min_seg, ign_direct); });

        const bool ext = in.ConsumeIntegralInRange<int>(0, 3) == 0;
        fz::clean([&] { quadriga_lib::ray_progress(mesh, mtl_ind, mtl_prop, fc, orig_pos, orig, dest, mprev, mcur, mbuf, pdir, acc_dist,
                                                   paths, use_beam ? &trivec : nullptr, use_beam ? &tridir : nullptr, smi,
                                                   in.ConsumeBool() ? aabb : arma::fmat(), max_int, max_ref, max_tra, max_sub,
                                                   min_gain, sub_tol, thin, refr, scalar,
                                                   ext ? nint : arma::u32_vec(), ext ? fbs : arma::u32_vec(),
                                                   ext ? sbs : arma::u32_vec(), ext ? flag : std::vector<bool>()); });
    }

    // Copy and move the committed paths
    for (size_t i = 0; i < commit.size() && i < 4; ++i)
        fz::clean([&] { quadriga_lib::path c = commit[i]; quadriga_lib::path d = std::move(c); (void)d; });
}
