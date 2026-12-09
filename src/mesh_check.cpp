// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <tuple>

// All geometry is computed in double precision, also for float meshes
namespace
{
    using vec3 = std::array<double, 3>;

    inline vec3 operator-(const vec3 &a, const vec3 &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
    inline double dot(const vec3 &a, const vec3 &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    inline double norm(const vec3 &a) { return std::sqrt(dot(a, a)); }
    inline vec3 cross(const vec3 &a, const vec3 &b)
    {
        return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    }
    inline vec3 add(const vec3 &a, double s, const vec3 &b) // a + s * b
    {
        return {a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]};
    }

    // Axis-aligned bounding box
    struct aabb
    {
        vec3 lo = {INFINITY, INFINITY, INFINITY}, hi = {-INFINITY, -INFINITY, -INFINITY};

        void extend(const aabb &b)
        {
            for (int k = 0; k < 3; ++k)
                lo[k] = std::min(lo[k], b.lo[k]), hi[k] = std::max(hi[k], b.hi[k]);
        }
        bool overlaps(const aabb &b, double margin) const
        {
            for (int k = 0; k < 3; ++k)
                if (lo[k] > b.hi[k] + margin || b.lo[k] > hi[k] + margin)
                    return false;
            return true;
        }
        double dist2(const vec3 &p) const // Squared distance of p from the box
        {
            double d2 = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                const double d = std::max({lo[k] - p[k], p[k] - hi[k], 0.0});
                d2 += d * d;
            }
            return d2;
        }
    };

    struct face
    {
        vec3 v[3], c, n; // Vertices, centroid, unit normal
        double area, width; // width = 2 * area / perimeter
        aabb box;
        bool sheet; // thk > 0
    };

    // Node of the bounding-volume tree over the faces of one object. For a distant point, the faces of a node act on the
    // winding number like one dipole: their summed area vector at their area-weighted centroid.
    struct node
    {
        aabb box;
        vec3 c = {}, s = {};       // Area-weighted centroid, sum of the area vectors
        double radius = 0.0;       // Largest distance of the box corners from c
        size_t first = 0, end = 0; // Range of faces
        size_t right = 0;          // Right child; the left child is the next node; 0 for a leaf
    };

    struct body
    {
        std::vector<face> faces; // Without zero-area faces
        std::vector<node> nodes; // Empty without faces
        bool sheet = true;       // All faces have thk > 0
        bool any_sheet = false;  // Some faces have thk > 0
        aabb box;                // Box of all faces
        vec3 ref = {};           // First vertex, reference point of the moments
        vec3 sum = {};           // Sum of the area vectors dA of all faces
        std::array<vec3, 3> mom = {}; // Sum of dA[k] * (x - ref) of all faces

        size_t build(size_t first, size_t end) // Add the node of a face range and its children
        {
            const size_t i_node = nodes.size();
            nodes.emplace_back();
            node N;
            N.first = first, N.end = end;
            double area = 0.0;
            aabb centers;
            for (size_t i = first; i < end; ++i)
            {
                const face &F = faces[i];
                N.box.extend(F.box);
                centers.extend({F.c, F.c});
                N.c = add(N.c, F.area, F.c), N.s = add(N.s, F.area, F.n), area += F.area;
            }
            N.c = {N.c[0] / area, N.c[1] / area, N.c[2] / area};
            vec3 far;
            for (int k = 0; k < 3; ++k)
                far[k] = std::max(N.c[k] - N.box.lo[k], N.box.hi[k] - N.c[k]);
            N.radius = norm(far);

            if (end - first > 4) // Split at the median along the longest axis
            {
                const vec3 d = centers.hi - centers.lo;
                const int ax = (d[0] >= d[1] && d[0] >= d[2]) ? 0 : (d[1] >= d[2] ? 1 : 2);
                const size_t mid = (first + end) / 2;
                std::nth_element(faces.begin() + first, faces.begin() + mid, faces.begin() + end,
                                 [ax](const face &a, const face &b) { return a.c[ax] < b.c[ax]; });
                build(first, mid);
                N.right = build(mid, end);
            }
            nodes[i_node] = N;
            return i_node;
        }

        // Winding number: 0 outside a closed surface, +1 or -1 inside, depending on the direction of the normals
        double winding(const vec3 &p, size_t i_node = 0) const
        {
            const node &N = nodes[i_node];
            const vec3 r = N.c - p;
            const double d = norm(r);
            if (d > 2.0 * N.radius) // Error below 0.02 in tests; it adds up if an object contains many copies of its surface
                return dot(N.s, r) / (4.0 * arma::datum::pi * d * d * d);
            if (N.right != 0)
                return winding(p, i_node + 1) + winding(p, N.right);

            double w = 0.0; // Solid angles of the faces (van Oosterom and Strackee, 1983)
            for (size_t i = N.first; i < N.end; ++i)
            {
                const vec3 a = faces[i].v[0] - p, b = faces[i].v[1] - p, c = faces[i].v[2] - p;
                const double la = norm(a), lb = norm(b), lc = norm(c);
                w += std::atan2(dot(a, cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb);
            }
            return w / (2.0 * arma::datum::pi);
        }

        bool inside(const vec3 &p) const { return nodes[0].box.dist2(p) == 0.0 && std::abs(winding(p)) > 0.5; }

        // Update the squared distance d2 and the point q if a point of this surface is closer to p
        void closest(const vec3 &p, double &d2, vec3 &q, size_t i_node = 0) const;

        // Call f(face) for all faces whose boxes are within margin of the box b
        template <typename F>
        void query(const aabb &b, double margin, F &&f, size_t i_node = 0) const
        {
            const node &N = nodes[i_node];
            if (!N.box.overlaps(b, margin))
                return;
            if (N.right != 0)
            {
                query(b, margin, f, i_node + 1);
                query(b, margin, f, N.right);
                return;
            }
            for (size_t i = N.first; i < N.end; ++i)
                if (faces[i].box.overlaps(b, margin))
                    f(faces[i]);
        }
    };

    // Point of a face closest to p (Ericson, Real-Time Collision Detection, 5.1.5)
    inline vec3 closest_point(const vec3 &p, const face &F)
    {
        const vec3 &a = F.v[0], &b = F.v[1], &c = F.v[2];
        const vec3 ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
        const double d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d1 <= 0.0 && d2 <= 0.0)
            return a;
        if (d3 >= 0.0 && d4 <= d3)
            return b;
        if (d6 >= 0.0 && d5 <= d6)
            return c;
        if (d1 * d4 - d3 * d2 <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
            return add(a, d1 / (d1 - d3), ab);
        if (d5 * d2 - d1 * d6 <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
            return add(a, d2 / (d2 - d6), ac);
        if (d3 * d6 - d5 * d4 <= 0.0 && d4 >= d3 && d5 >= d6)
            return add(b, (d4 - d3) / ((d4 - d3) + (d5 - d6)), c - b);
        return add(p, -dot(F.n, ap), F.n);
    }

    void body::closest(const vec3 &p, double &d2, vec3 &q, size_t i_node) const
    {
        const node &N = nodes[i_node];
        if (N.right != 0)
        {
            size_t i = i_node + 1, j = N.right;
            double di = nodes[i].box.dist2(p), dj = nodes[j].box.dist2(p);
            if (dj < di) // Closer child first
                std::swap(i, j), std::swap(di, dj);
            if (di < d2)
                closest(p, d2, q, i);
            if (dj < d2)
                closest(p, d2, q, j);
            return;
        }
        for (size_t i = N.first; i < N.end; ++i)
            if (faces[i].box.dist2(p) < d2)
            {
                const vec3 x = closest_point(p, faces[i]), r = p - x;
                const double t = dot(r, r);
                if (t < d2)
                    d2 = t, q = x;
            }
    }

    // Midpoint m of the segment in which two faces intersect or touch; false if there is none
    inline bool intersect(const face &A, const face &B, vec3 &m)
    {
        const vec3 D = cross(A.n, B.n); // Direction of the line shared by both planes
        const double l2 = dot(D, D);
        const auto interval = [&](const face &T, const face &P, double &t0, double &t1) // Part of the line in T
        {
            double d[3];
            for (int i = 0; i < 3; ++i)
                d[i] = dot(P.n, T.v[i] - P.v[0]), d[i] = std::abs(d[i]) < 1.0e-9 ? 0.0 : d[i];
            t0 = INFINITY, t1 = -INFINITY;
            const auto put = [&](const vec3 &x) { t0 = std::min(t0, dot(D, x)), t1 = std::max(t1, dot(D, x)); };
            for (int i = 0; i < 3; ++i)
            {
                const int j = (i + 1) % 3;
                if (d[i] == 0.0)
                    put(T.v[i]);
                else if (d[i] * d[j] < 0.0)
                    put(add(T.v[i], d[i] / (d[i] - d[j]), T.v[j] - T.v[i]));
            }
        };
        double a0, a1, b0, b1;
        interval(A, B, a0, a1);
        interval(B, A, b0, b1);
        const double t0 = std::max(a0, b0), t1 = std::min(a1, b1);
        if (!(t0 <= t1))
            return false;

        const vec3 x = cross(B.n, D), y = cross(D, A.n);
        const double pa = dot(A.n, A.v[0]), pb = dot(B.n, B.v[0]), t = 0.5 * (t0 + t1);
        for (int k = 0; k < 3; ++k)
            m[k] = (pa * x[k] + pb * y[k] + t * D[k]) / l2;
        return true;
    }

    // Keep the part of the polygon P in which the linear function f(x) is not negative; false if nothing is left.
    // Q is a buffer.
    template <typename F>
    inline bool cut(std::vector<vec3> &P, std::vector<vec3> &Q, F &&f)
    {
        Q.clear();
        for (size_t k = 0; k < P.size(); ++k)
        {
            const vec3 &p = P[k], &q = P[(k + 1) % P.size()];
            const double fp = f(p), fq = f(q);
            if (fp >= 0.0)
                Q.push_back(p);
            if (fp * fq < 0.0)
                Q.push_back(add(p, fp / (fp - fq), q - p));
        }
        P.swap(Q);
        return P.size() >= 3;
    }

    // Cut the polygon P at the edges of face A, along the normal of A; false if nothing is left
    inline bool clip(std::vector<vec3> &P, std::vector<vec3> &Q, const face &A)
    {
        for (int i = 0; i < 3; ++i)
        {
            const vec3 e = cross(A.n, A.v[(i + 1) % 3] - A.v[i]);
            if (!cut(P, Q, [&](const vec3 &x) { return dot(e, x - A.v[i]); }))
                return false;
        }
        return true;
    }

    // 2 * area / perimeter of a planar polygon, for a long strip its width
    inline double width(const std::vector<vec3> &P)
    {
        vec3 s = {};
        double length = 0.0;
        for (size_t k = 0; k < P.size(); ++k)
        {
            const vec3 &p = P[k], &q = P[(k + 1) % P.size()];
            s = add(s, 1.0, cross(p - P[0], q - P[0]));
            length += norm(q - p);
        }
        return length > 0.0 ? norm(s) / length : 0.0;
    }

    inline vec3 mean(const std::vector<vec3> &P)
    {
        vec3 m = {};
        for (const vec3 &p : P)
            m = add(m, 1.0 / double(P.size()), p);
        return m;
    }

    // Three objects with co-located sheets and a point in the area that they share
    struct sheet_triple
    {
        size_t i, j, k;
        vec3 pos;
    };

    // Find triples i < j < k of objects whose sheets share an area in which all three are less than qd_colocation_dist
    // apart. Triples that connect no further object to object i are left out.
    std::vector<sheet_triple> colocated_sheets(const std::vector<body> &bodies, size_t i)
    {
        const double dist = (1.0 - 1.0e-6) * qd_colocation_dist; // A distance of 1 mm is too large, also after rounding
        std::vector<size_t> near; // Objects j > i with sheets close to object i
        for (size_t j = i + 1; j < bodies.size(); ++j)
            if (bodies[j].any_sheet && !bodies[j].nodes.empty() && bodies[j].nodes[0].box.overlaps(bodies[i].nodes[0].box, dist))
                near.push_back(j);

        std::vector<sheet_triple> out;
        std::vector<char> linked(near.size(), 0); // Already in a triple
        std::vector<size_t> close;                // Indices in near of the objects close to face A
        std::vector<vec3> P, P3, Q;
        for (const face &A : bodies[i].faces)
        {
            // Reduce the polygon X on face A to the part where face G lies on it, less than dist away from A and the face
            // B (if there is one); false if this is nothing or, with B, only a narrow strip. The faces must be parallel
            // within 0.8 degrees. Strips where sheets overlap by less than about 1 mm at their edges are ignored, but not
            // the faces of finely divided sheets, which can be narrower than that. Below 0.1 mm, strips are always
            // ignored: rounding and very narrow faces at a seam of two sheets would make a stack with a third one. The
            // limit needs all three faces: if it was applied to two of them, the result would depend on the order of
            // the objects.
            const auto reduce = [&](std::vector<vec3> &X, const face &G, const face *B)
            {
                const auto offset = [&](const face &F, const vec3 &x) // Distance from x to the plane of F, along A.n
                { return dot(F.n, F.v[0] - x) / dot(F.n, A.n); };
                if (!G.sheet || std::abs(dot(A.n, G.n)) < 1.0 - 1.0e-4 || !clip(X, Q, G))
                    return false;
                double w = std::min(A.width, G.width);
                for (const face *F : {&A, B})
                {
                    if (F == nullptr)
                        continue;
                    if (std::abs(dot(F->n, G.n)) < 1.0 - 1.0e-4 ||
                        !cut(X, Q, [&](const vec3 &x) { return dist - offset(G, x) + offset(*F, x); }) ||
                        !cut(X, Q, [&](const vec3 &x) { return dist + offset(G, x) - offset(*F, x); }))
                        return false;
                    w = std::min(w, F->width);
                }
                return B == nullptr || width(X) >= std::max(1.0e-4, std::min(dist, 0.1 * w));
            };

            close.clear();
            for (size_t a = 0; a < near.size(); ++a)
                if (A.sheet && bodies[near[a]].nodes[0].box.overlaps(A.box, dist))
                    close.push_back(a);

            for (size_t ia = 0; ia + 1 < close.size(); ++ia)
            {
                const size_t a = close[ia];
                bodies[near[a]].query(A.box, dist, [&](const face &G)
                                      {
                    P.assign(A.v, A.v + 3);
                    if (!reduce(P, G, nullptr))
                        return;
                    aabb box;
                    for (const vec3 &p : P)
                        box.extend({p, p});
                    for (size_t ib = ia + 1; ib < close.size(); ++ib)
                    {
                        const size_t b = close[ib];
                        if (linked[a] && linked[b])
                            continue;
                        bodies[near[b]].query(box, dist, [&](const face &H)
                                              {
                            if (linked[a] && linked[b])
                                return;
                            P3 = P;
                            if (!reduce(P3, H, &G))
                                return;
                            linked[a] = linked[b] = 1;
                            out.push_back({i, near[a], near[b], mean(P3)}); });
                    } });
            }
        }
        return out;
    }

    // Diameter of the largest ball found inside both objects, 0 if smaller than tol; pos is its center
    // - Places to look at: beside the face centroids, where faces of the two objects cross, and for each face of A, where
    //   parallel faces of B lie on it.
    //   They are only starting points; a ball counts if its center is inside both objects by the winding number, so
    //   touching and degenerate faces do not cause a finding.
    // - A starting point moves away from the closest surface. No step is longer than the distance to that surface, so
    //   the point cannot leave the shared volume.
    double shared_ball(const body &A, const body &B, double tol, vec3 &pos)
    {
        aabb common; // Box of the shared volume; a ball cannot fit if one side is too short
        for (int k = 0; k < 3; ++k)
        {
            common.lo[k] = std::max(A.nodes[0].box.lo[k], B.nodes[0].box.lo[k]);
            common.hi[k] = std::min(A.nodes[0].box.hi[k], B.nodes[0].box.hi[k]);
            if (common.hi[k] - common.lo[k] < tol)
                return 0.0;
        }

        std::vector<vec3> P, Q; // Buffers
        double best = 0.0;
        size_t n_after = 0; // Searches after the first finding, which only improve the size
        const size_t n_after_max = 100;
        const auto start = [&](vec3 p)
        {
            if (common.dist2(p) != 0.0 || n_after >= n_after_max)
                return;
            if (const vec3 r = p - pos; best >= tol && 4.0 * dot(r, r) < best * best) // In the largest ball so far
                return;
            if (!A.inside(p) || !B.inside(p))
                return;
            if (best >= tol)
                ++n_after;

            const auto radius = [&](const vec3 &x, vec3 &q)
            {
                double d2 = INFINITY;
                A.closest(x, d2, q);
                B.closest(x, d2, q);
                return std::sqrt(d2);
            };
            vec3 q, p_best = p;
            double r = radius(p, q), r_best = r, step = 0.9;
            if (r < 1.0e-4 * tol) // On the surface
                return;
            while (step > 1.0e-3)
            {
                p = add(p, step, p - q); // |p - q| = r
                r = radius(p, q);
                if (r > r_best)
                    r_best = r, p_best = p;
                else
                    step *= 0.95;
                if (r < 1.0e-9 * tol)
                    break;
            }
            if (2.0 * r_best > best)
                best = 2.0 * r_best, pos = p_best;
        };

        for (double s : {0.5 * tol * (1.0 + 1.0e-6), 0.15 * tol}) // Distance of the starting points from the faces
        {
            for (const body *X : {&A, &B})
                X->query(common, 0.0, [&](const face &F)
                         { start(add(F.c, -s, F.n)), start(add(F.c, s, F.n)); });

            A.query(common, 0.0, [&](const face &F)
                    {
                // Of the parallel faces, only the widest common area per direction of the normal is used: touching
                // fans have about n^2 of them
                struct
                {
                    double width = 0.0, d = 0.0;
                    vec3 m = {};
                } contact[2];

                B.query(F.box, tol, [&](const face &G)
                        {
                if (!G.box.overlaps(common, 0.0))
                    return;
                const double nn = dot(F.n, G.n);
                vec3 m;
                if (std::abs(nn) > 1.0 - 1.0e-6) // Parallel
                {
                    const double d = dot(F.n, G.v[0] - F.v[0]);
                    if (P.assign(G.v, G.v + 3); std::abs(d) < tol && clip(P, Q, F))
                        if (const double w = width(P); w > contact[nn > 0.0].width)
                            contact[nn > 0.0] = {w, d, mean(P)};
                }
                else if (intersect(F, G, m))
                    for (double a : {-1.0, 1.0})
                        for (double b : {-1.0, 1.0}) // Distance s from both planes
                        {
                            const double t = s / (1.0 + a * b * nn);
                            start(add(add(m, a * t, F.n), b * t, G.n));
                        } });

                for (const auto &c : contact)
                    if (c.width > 0.0)
                        start(add(c.m, -s - std::max(c.d, 0.0), F.n)), start(add(c.m, s - std::min(c.d, 0.0), F.n)); });
            if (best >= tol)
                return best;
        }
        return 0.0;
    }
}

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# mesh_check
Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh

- Overlap: a ball of diameter `tolerance` fits into the volume shared by two solids. This includes duplicates and
  objects inside others. Contacts and glued faces are allowed, and the direction of the normals does not matter.
- Open: the surface of a solid is not closed. Inside out: the normals of a closed solid point inwards (negative volume).
- Sheets: sheet faces (`thk > 0`) of three objects share an area in which they are less than 1 mm apart. This is
  the distance below which the ray tracer takes two faces as one event; it can ignore a third sheet or count it as
  another event. Up to two sheets are allowed. Material and normals do not matter; exact copies also count.
- Objects whose faces all have `thk > 0` are not checked for the other problems. Without `mtl_ind` and `mtl_prop`, or
  without a `thk` column, all objects are solids, and open sheets are reported as open.
- An empty result means that no problem was found. It does not prove that the mesh is correct (see Notes).

## Declaration:
```
std::vector<mesh_finding> quadriga_lib::mesh_check(
    const arma::Mat<dtype> &mesh,
    const arma::uvec &obj_ind,
    const arma::uvec &mtl_ind = arma::uvec(),
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop = {},
    double tolerance = 0.0005);
```

## Inputs:
- **`mesh`** — Triangular mesh; each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; finite values up to 1e12 m; `[n_mesh, 9]`
- **`obj_ind`** — Object ID of each triangle; any values, e.g. the `obj_ind` output of [[obj_file_read]]; `[n_mesh]`
- **`mtl_ind`** *(optional)* — 1-based material index of each triangle, 0 = no material, e.g. `csv_ind` of
  [[obj_file_read]]; given together with `mtl_prop`; `[n_mesh]`
- **`mtl_prop`** *(optional)* — Material properties, e.g. `csv_prop` of [[obj_file_read]]; only `thk` is used, which
  must be finite and not negative
- **`tolerance`** *(optional)* — Diameter of the smallest shared ball that counts as an overlap; > 0; in [m]

## Returns:
- One `mesh_finding` per problem; first open, then inside-out objects, overlaps from large to small, and sheets;
  otherwise in the order of the object IDs

  | Member | Content |
  |--------|---------|
  | `.type` | `"open"`, `"inside_out"`, `"overlap"` or `"sheets"` |
  | `.obj` | IDs of all objects involved, ascending |
  | `.pos` | Overlap: center of the ball; open: center of the object's bounding box, not the hole; inside out: center of one of its faces; sheets: a point in the shared area; in [m]; `[3]` |
  | `.size` | Overlap: diameter of the largest shared ball found, a lower bound for the largest one that fits; otherwise 0; in [m] |

## Notes:
- Only solids are tested for overlaps: a sheet that crosses a solid, or two crossing sheets, is not reported. An object
  with sheet and other faces is a solid, so a loose sheet in it makes it open. The default material table of
  [[obj_file_read]] has no `thk` column; sheets need a material file with thicknesses.
- Each pair of objects gives at most one overlap, also when it overlaps in several places. `size` can be much too small,
  so the order of the overlaps is only a rough guide. It is not the distance by which an object must be moved. Fix the
  problems and run the check again.
- Overlaps just above `tolerance` can be missed. Overlaps of open objects are less reliable. Rounded coordinates far
  from the origin can make touching solids overlap, e.g. `float` data at 1000 km.
- Co-located sheets: three objects share an area in which their sheets are less than 1 mm apart. The faces must be
  parallel within about 0.8°. Strips narrower than about 1 mm are ignored; between narrow faces, the limit is lower, but
  at least 0.1 mm. The distance is measured perpendicular to the sheets; the ray tracer measures it along the ray.
- Groups of three that have an object in common are one finding. Its objects are connected, but need not all be at one
  place; `pos` is in one of the shared areas. Several layers in one object count once.
- Not found: small holes, holes that cancel each other, and parts of an object that are inside out while its total
  volume is positive. The limit for the open area is 1e-5 m² + 4 · eps · (largest coordinate) · (longest side of the
  object's bounding box), with the machine epsilon of `dtype`; for `float` and a 10 m object at 100 m, this is 4.9 cm².
- T-junctions are not holes. If the coordinates were rounded before, e.g. `float` data converted to `double` or few
  digits in a file, large objects with T-junctions can still be reported as open. Coordinates near the origin help.

## See also:
- [[obj_file_read]] (reads the mesh, the object IDs and the materials from a file)
- [[point_inside_mesh]] (tests whether points are inside an object)
MD!*/

template <typename dtype>
std::vector<quadriga_lib::mesh_finding> quadriga_lib::mesh_check(const arma::Mat<dtype> &mesh, const arma::uvec &obj_ind, const arma::uvec &mtl_ind,
                                                                 const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop, double tolerance)
{
    const arma::uword n_mesh = mesh.n_rows;
    if (mesh.n_cols != 9 && n_mesh != 0)
        throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");
    if (obj_ind.n_elem != n_mesh)
        throw std::invalid_argument("Number of elements in 'obj_ind' must match number of rows in 'mesh'.");
    for (dtype x : mesh) // Larger values cannot be resolved to the tolerance, not even in double precision
        if (!(std::abs(double(x)) <= 1.0e12))
            throw std::invalid_argument("Input 'mesh' must not contain NaN, Inf or coordinates above 1e12 m.");
    if (!std::isfinite(tolerance) || tolerance <= 0.0)
        throw std::invalid_argument("Input 'tolerance' must be positive and finite.");
    if (mtl_ind.is_empty() != mtl_prop.empty() && n_mesh != 0)
        throw std::invalid_argument("Inputs 'mtl_ind' and 'mtl_prop' must be given together.");
    if (!mtl_ind.is_empty() && mtl_ind.n_elem != n_mesh)
        throw std::invalid_argument("Number of elements in 'mtl_ind' must match number of rows in 'mesh'.");
    const auto it_thk = mtl_prop.find("thk");
    const std::vector<dtype> *thk = (it_thk == mtl_prop.end()) ? nullptr : &it_thk->second;
    for (const auto &column : mtl_prop)
        if (!mtl_ind.is_empty() && mtl_ind.max() > column.second.size())
            throw std::invalid_argument("Values in 'mtl_ind' must not exceed the number of materials in 'mtl_prop'.");
    if (thk != nullptr)
        for (dtype x : *thk)
            if (!std::isfinite(x) || x < dtype(0))
                throw std::invalid_argument("Values of 'thk' in 'mtl_prop' must be finite and not negative.");
    if (n_mesh == 0)
        return {};

    const arma::uvec ids = arma::unique(obj_ind);
    const size_t n_obj = ids.n_elem;
    std::vector<body> bodies(n_obj);
    for (arma::uword i = 0; i < n_mesh; ++i)
    {
        body &B = bodies[std::lower_bound(ids.begin(), ids.end(), obj_ind[i]) - ids.begin()];

        face F;
        F.sheet = thk != nullptr && mtl_ind[i] != 0 && (*thk)[mtl_ind[i] - 1] > dtype(0);
        B.sheet = B.sheet && F.sheet, B.any_sheet = B.any_sheet || F.sheet;
        for (arma::uword k = 0; k < 9; ++k)
            F.v[k / 3][k % 3] = double(mesh(i, k));
        for (const vec3 &v : F.v)
            F.box.extend({v, v});
        for (int k = 0; k < 3; ++k)
            F.c[k] = (F.v[0][k] + F.v[1][k] + F.v[2][k]) / 3.0;
        const vec3 e0 = F.v[1] - F.v[0], e1 = F.v[2] - F.v[0], e2 = F.v[2] - F.v[1];
        F.n = cross(e0, e1);
        const double l = norm(F.n);
        F.area = 0.5 * l;
        F.width = l / std::max(norm(e0) + norm(e1) + norm(e2), std::numeric_limits<double>::min());

        if (B.box.lo[0] > B.box.hi[0]) // First face
            B.ref = F.v[0];
        B.box.extend(F.box);
        B.sum = add(B.sum, 0.5, F.n);
        for (int k = 0; k < 3; ++k)
            B.mom[k] = add(B.mom[k], 0.5 * F.n[k], F.c - B.ref);

        if (l > 1.0e-9 * std::max({dot(e0, e0), dot(e1, e1), dot(e2, e2)})) // Not a zero-area face
        {
            F.n = {F.n[0] / l, F.n[1] / l, F.n[2] / l};
            B.faces.push_back(F);
        }
    }

    // Findings of object i alone and of its pairs (i, j > i)
    std::vector<std::vector<mesh_finding>> found(n_obj);
    std::vector<std::vector<sheet_triple>> triples(n_obj);
    const bool parallel = n_obj >= 8;
    qd_batch_loop(n_obj, parallel, nullptr, [&](size_t i)
                  {
        body &B = bodies[i];
        if (B.faces.empty())
            return;
        B.build(0, B.faces.size());
        if (B.sheet)
            return;

        // A closed surface has the area integrals sum(dA) = 0 and sum(x * dA') = V * I, however its faces are split
        const vec3 size = B.box.hi - B.box.lo, center = add(B.box.lo, 0.5, size);
        const auto &M = B.mom;
        const double side = std::max({size[0], size[1], size[2]});
        double coord = 0.0; // Largest coordinate
        for (int k = 0; k < 3; ++k)
            coord = std::max({coord, std::abs(B.box.lo[k]), std::abs(B.box.hi[k])});

        // Limit in m^2: a hole of about 3 x 3 mm, plus the gaps that rounding to dtype opens at T-junctions (up to
        // 1.84 * eps * coord * side for float cubes, plates and beams with T-junctions on all faces)
        const double max_open_area = 1.0e-5 + 4.0 * double(std::numeric_limits<dtype>::epsilon()) * coord * side;
        const double volume = (M[0][0] + M[1][1] + M[2][2]) / 3.0;
        double err2 = 0.0;
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j)
                err2 += std::pow(M[k][j] - (k == j ? volume : 0.0), 2);
        const double open_area = std::max(norm(B.sum), std::sqrt(err2) / side);

        if (open_area > max_open_area)
            found[i].push_back({"open", {ids[i]}, {center[0], center[1], center[2]}, 0.0});
        else if (volume < -open_area * side) // Not for flat bodies, where only rounding makes the volume negative
            found[i].push_back({"inside_out", {ids[i]}, {B.faces[0].c[0], B.faces[0].c[1], B.faces[0].c[2]}, 0.0}); });

    qd_batch_loop(n_obj, parallel, nullptr, [&](size_t i)
                  {
        for (size_t j = i + 1; j < n_obj; ++j)
        {
            const body &A = bodies[i], &B = bodies[j];
            if (A.sheet || B.sheet || A.nodes.empty() || B.nodes.empty())
                continue;
            vec3 pos = {};
            const double size = shared_ball(A, B, tolerance, pos);
            if (size > 0.0)
                found[i].push_back({"overlap", {ids[i], ids[j]}, {pos[0], pos[1], pos[2]}, size});
        }
        if (bodies[i].any_sheet && !bodies[i].nodes.empty())
            triples[i] = colocated_sheets(bodies, i); });

    std::vector<mesh_finding> out;
    for (const auto &f : found)
        out.insert(out.end(), f.begin(), f.end());
    const auto rank = [](const mesh_finding &f) { return f.type == "open" ? 0 : (f.type == "inside_out" ? 1 : 2); };
    std::stable_sort(out.begin(), out.end(), [&](const mesh_finding &a, const mesh_finding &b) // Ties stay in ID order
                     { return std::make_tuple(rank(a), -a.size) < std::make_tuple(rank(b), -b.size); });

    // Triples of co-located sheets with a common object are one finding. The smallest object index stands for its group.
    std::vector<size_t> parent(n_obj);
    for (size_t i = 0; i < n_obj; ++i)
        parent[i] = i;
    const auto group = [&](size_t i)
    {
        while (parent[i] != i)
            i = parent[i] = parent[parent[i]];
        return i;
    };
    std::vector<vec3> pos(n_obj); // For the first object of each group, a point of one of its triples
    for (size_t i = 0; i < n_obj; ++i)
        for (const sheet_triple &t : triples[i])
            for (size_t j : {t.j, t.k})
            {
                const size_t a = group(t.i), b = group(j);
                parent[std::max(a, b)] = std::min(a, b);
                pos[std::min(a, b)] = t.pos;
            }
    std::vector<std::vector<arma::uword>> members(n_obj);
    for (size_t i = 0; i < n_obj; ++i)
        members[group(i)].push_back(ids[i]);
    for (size_t i = 0; i < n_obj; ++i)
        if (members[i].size() > 1)
            out.push_back({"sheets", arma::uvec(members[i]), {pos[i][0], pos[i][1], pos[i][2]}, 0.0});
    return out;
}

template std::vector<quadriga_lib::mesh_finding> quadriga_lib::mesh_check(const arma::Mat<float> &mesh, const arma::uvec &obj_ind, const arma::uvec &mtl_ind,
                                                                          const std::unordered_map<std::string, std::vector<float>> &mtl_prop, double tolerance);
template std::vector<quadriga_lib::mesh_finding> quadriga_lib::mesh_check(const arma::Mat<double> &mesh, const arma::uvec &obj_ind, const arma::uvec &mtl_ind,
                                                                          const std::unordered_map<std::string, std::vector<double>> &mtl_prop, double tolerance);
