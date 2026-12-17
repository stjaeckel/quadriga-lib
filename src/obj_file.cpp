// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_csv.hpp"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <filesystem>
#include <cstdio>
#include <climits>
#include <set>
#include <map>
#include <limits>
#include <cstdlib>
#include <type_traits>

// Built-in EM/acoustic material table (Rec. ITU-R P.2040-3; irr_glass: 3GPP TR 38.901 V17.0.0, Table 7.4.3-1).
// Stored as a CSV literal so it is parsed through the exact same path as a user-supplied CSV file.
// Faces referencing a material not present here (without the flag "strictmtl") are assigned index 0 (no material).
// Only columns carrying non-default data are listed; consumers supply their own defaults for absent columns.
static const char *DEFAULT_MATERIAL_CSV =
    "name,a,b,c,d,att\n"
    "vacuum,1.0,0.0,0.0,0.0,0.0\n"
    "air,1.0,0.0,0.0,0.0,0.0\n"
    "textiles,1.5,0.0,5e-5,0.62,0.0\n"
    "plastic,2.44,0.0,2.33e-5,1.0,0.0\n"
    "ceramic,6.5,0.0,0.0023,1.32,0.0\n"
    "sea_water,80.0,-0.25,4.0,0.58,0.0\n"
    "sea_ice,3.2,-0.022,1.1,1.5,0.0\n"
    "water,80.0,-0.18,0.6,1.52,0.0\n"
    "water_ice,3.17,-0.005,5.6e-5,1.7,0.0\n"
    "itu_concrete,5.24,0.0,0.0462,0.7822,0.0\n"
    "itu_brick,3.91,0.0,0.0238,0.16,0.0\n"
    "itu_plasterboard,2.73,0.0,0.0085,0.9395,0.0\n"
    "itu_wood,1.99,0.0,0.0047,1.0718,0.0\n"
    "itu_glass,6.31,0.0,0.0036,1.3394,0.0\n"
    "itu_ceiling_board,1.48,0.0,0.0011,1.075,0.0\n"
    "itu_chipboard,2.58,0.0,0.0217,0.78,0.0\n"
    "itu_plywood,2.71,0.0,0.33,0.0,0.0\n"
    "itu_marble,7.074,0.0,0.0055,0.9262,0.0\n"
    "itu_floorboard,3.66,0.0,0.0044,1.3515,0.0\n"
    "itu_metal,1.0,0.0,1.0e7,0.0,0.0\n"
    "itu_very_dry_ground,3.0,0.0,0.00015,2.52,0.0\n"
    "itu_medium_dry_ground,15.0,-0.1,0.035,1.63,0.0\n"
    "itu_wet_ground,30.0,-0.4,0.15,1.3,0.0\n"
    "itu_vegetation,1.0,0.0,1.0e-4,1.1,0.0\n"
    "irr_glass,6.27,0.0,0.0043,1.1925,23.0\n";

// Parsed material table. Numeric columns are kept in CSV order; values[col][row] are stored as double
// and cast to dtype on output. The name->row map drives material lookup from the .obj file.
struct MtlTable
{
    std::vector<std::string> names;                     // row -> material name; length n_csv
    std::vector<std::string> columns;                   // numeric column names (excludes "name"), CSV order
    std::vector<std::vector<double>> values;            // values[col][row]
    std::unordered_map<std::string, arma::uword> index; // name -> row
};

// Trim leading/trailing whitespace (incl. CR/LF/tab)
static inline std::string qd_trim_ws(const std::string &s)
{
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos)
        return std::string();
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// Remove a trailing '\r' (files with Windows line endings read on Linux / macOS)
static inline void qd_strip_cr(std::string &line)
{
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
}

// Remove leading spaces and tabs (indented statements)
static inline void qd_strip_leading_ws(std::string &line)
{
    size_t b = line.find_first_not_of(" \t");
    line.erase(0, b == std::string::npos ? line.size() : b);
}

// A statement line of the .obj file: the keyword character followed by a blank or a tab ("v 1 2 3", "f\t1 2 3")
static inline bool qd_obj_statement(const std::string &line, char keyword)
{
    return line.length() >= 2 && line[0] == keyword && (line[1] == ' ' || line[1] == '\t');
}

// Read numbers separated by blanks or tabs from 'line' after 'pos' into 'values' (qd_csv::parse_number, independent of
// the C locale; a float directly, not through a double), until the first token that is not a number or the end of the
// line; returns how many were read. 'range' (if given) is set when the reading stopped at a number beyond the range of T
template <typename T>
static inline size_t qd_obj_numbers(const std::string &line, size_t pos, std::initializer_list<T *> values, bool allow_nan,
                                    bool *range = nullptr)
{
    size_t n = 0;
    for (T *v : values)
    {
        pos = line.find_first_not_of(" \t", pos);
        if (pos == std::string::npos)
            break;
        const size_t end = std::min(line.find_first_of(" \t", pos), line.size());
        const auto st = qd_csv::parse_number(std::string_view(line).substr(pos, end - pos), *v, allow_nan);
        if (st != qd_csv::number_status::ok)
        {
            if (range != nullptr)
                *range = st == qd_csv::number_status::range;
            break;
        }
        ++n, pos = end;
    }
    return n;
}

// Parse the vertex references of a face line "f r1 r2 r3 ...". A reference is "v", "v/vt", "v//vn" or "v/vt/vn";
// v is a 1-based index, negative values count back from the last vertex defined before the line (OBJ relative
// indices); the texture / normal parts are skipped. Reads at most 4 references and stops at the first token that
// does not start with an integer. A reference is stored as magnitude (saturated, so any overlong value stays out of
// range) and sign. Returns the number of references read.
static inline int qd_parse_face_refs(const char *s, unsigned long long *mag, bool *neg)
{
    int n = 0;
    ++s; // 'f'
    while (n < 4)
    {
        while (*s == ' ' || *s == '\t')
            ++s;
        neg[n] = (*s == '-');
        if (*s == '-' || *s == '+')
            ++s;
        if (*s < '0' || *s > '9')
            break;
        unsigned long long v = 0;
        for (; *s >= '0' && *s <= '9'; ++s)
            v = (v < 100000000000000000ULL) ? 10ULL * v + (unsigned long long)(*s - '0') : ULLONG_MAX;
        mag[n++] = v;
        if (*s == '/') // texture / normal references
            while (*s == '/' || *s == '-' || *s == '+' || (*s >= '0' && *s <= '9'))
                ++s;
        if (*s != ' ' && *s != '\t')
            break; // end of line or a trailing token that is not a reference
    }
    return n;
}

// Return the base material name: everything before the first '.' is the CSV lookup key.
// "itu_concrete.001" -> "itu_concrete"; "concrete.gray.001" -> "concrete".
// Names without a dot are returned unchanged. This lets one CSV material back many
// Blender sub-materials (concrete.gray, concrete.white, ... and their .001 duplicates).
static inline std::string qd_base_material_name(const std::string &s)
{
    size_t dot = s.find('.');
    return (dot == std::string::npos) ? s : s.substr(0, dot);
}

// Build the material table from a parsed CSV table. The reader is schema-blind: it requires only a "name" column (the
// join key for .obj materials); every other column is treated as numeric. Empty numeric cells parse as 0.0. A non-empty
// cell must be one finite number in full ("1.5x", "nan" and "inf" are errors).
static MtlTable qd_mtl_table_from_csv(const qd_csv::table &C)
{
    MtlTable T;
    const std::string &src = C.source;
    const std::vector<std::string> &header = C.header;

    // Locate the mandatory "name" column
    const size_t name_col = C.find("name");
    if (name_col == qd_csv::table::npos)
        throw std::runtime_error("Material file '" + src + "' is missing required column 'name'.");

    // Empty names at the end of the header (a trailing comma) are no columns
    size_t n_header = header.size();
    while (n_header > 0 && header[n_header - 1].empty())
        --n_header;

    // Collect numeric columns, preserving CSV order
    std::vector<size_t> num_pos;
    for (size_t k = 0; k < n_header; ++k)
        if (k != name_col)
        {
            if (header[k].empty())
                throw std::runtime_error("Material file '" + src + "' has an empty column name in the header.");
            T.columns.push_back(header[k]);
            num_pos.push_back(k);
        }
    T.values.resize(T.columns.size());
    for (auto &col : T.values)
        col.reserve(C.n_rows());

    std::unordered_set<std::string> seen;
    for (size_t r = 0; r < C.n_rows(); ++r)
    {
        const std::string nm(C.cell(r, name_col));
        if (nm.empty())
            throw std::runtime_error("Material file '" + src + "' line " + std::to_string(C.line(r)) +
                                     " has an empty material name.");
        if (!seen.insert(nm).second)
            throw std::runtime_error("Duplicate material name '" + nm + "' in '" + src + "'.");

        T.index[nm] = (arma::uword)T.names.size();
        T.names.push_back(nm);

        for (size_t c = 0; c < T.columns.size(); ++c)
            T.values[c].push_back(C.get_double(r, num_pos[c], 0.0, false, false)); // empty cell -> 0.0
    }

    if (T.names.empty())
        throw std::runtime_error("Material file '" + src + "' contains no material rows.");

    return T;
}

// Load the material table: built-in default if fn_csv is empty, otherwise from the CSV file.
// Long rows are ignored (extra cells dropped) and equal column names are tolerated.
static MtlTable qd_load_mtl_table(const std::string &fn_csv)
{
    qd_csv::options opt;
    opt.allow_long_rows = true;
    opt.allow_duplicate_header = true;
    if (fn_csv.empty())
        return qd_mtl_table_from_csv(qd_csv::parse(DEFAULT_MATERIAL_CSV, "<default materials>", opt));
    if (!std::filesystem::exists(fn_csv))
        throw std::runtime_error("CSV file '" + fn_csv + "' does not exist.");
    return qd_mtl_table_from_csv(qd_csv::read(fn_csv, opt));
}

// Read Principled BSDF (visual) properties from the companion .mtl file, one row per name in 'names'
// (matched against "newmtl" by raw name). Columns: R,G,B,alpha,roughness,metallic,ior,specular,
// Re,Ge,Be,sheen,clearcoat,clearcoat_roughness,anisotropic,anisotropic_rotation,transmission.
// If the .mtl is absent or no name matches, bsdf is returned empty ([0,17]).
template <typename dtype>
static void qd_read_mtl_bsdf(const std::filesystem::path &obj_file, const std::string &mtllib_fn,
                          const std::vector<std::string> &names, arma::Mat<dtype> *bsdf)
{
    std::filesystem::path mtl_file = obj_file;
    if (mtllib_fn.empty())
        mtl_file.replace_extension(".mtl");
    else
        mtl_file.replace_filename(mtllib_fn);

    if (names.empty() || !std::filesystem::exists(mtl_file))
    {
        bsdf->set_size(0, 17);
        return;
    }

    std::ifstream fileR{mtl_file, std::ios::in};
    if (!fileR.is_open())
        throw std::runtime_error("Cannot open file '" + mtl_file.filename().string() + "'.");

    const size_t n_mtl = names.size();
    bsdf->set_size(n_mtl, 17);

    bool any_found = false;
    for (size_t i_mtl = 0; i_mtl < n_mtl; ++i_mtl)
    {
        fileR.clear();
        fileR.seekg(0, std::ios::beg);

        // Defaults
        double R = 0.8, G = 0.8, B = 0.8;    // Base color
        double Re = 0.0, Ge = 0.0, Be = 0.0; // Emission color
        double alpha = 1.0;                  // Opacity, 1 = opaque
        double ior = 1.45;                   // Index of refraction
        double roughness = 0.5;
        double metallic = 0.0;
        double specular = 0.5;
        double sheen = 0.0;
        double clearcoat = 0.0;
        double clearcoat_roughness = 0.0;
        double anisotropic = 0.0;
        double anisotropic_rotation = 0.0;
        double transmission = 0.0;

        std::string line;

        // Find "newmtl <name>" (the name compared without surrounding whitespace, like the "usemtl" names)
        while (std::getline(fileR, line))
        {
            qd_strip_leading_ws(line);
            if (line.rfind("newmtl ", 0) == 0 && qd_trim_ws(line.substr(7)) == names[i_mtl])
            {
                any_found = true;
                break;
            }
        }

        // Scan until the next "newmtl " or EOF (statements may be indented)
        while (std::getline(fileR, line))
        {
            qd_strip_cr(line);
            qd_strip_leading_ws(line);
            if (line.rfind("newmtl ", 0) == 0)
                break;

            // Values that are missing or not numeric keep the default; a color with one value is gray (g = b = r)
            if (line.rfind("Kd ", 0) == 0)
            {
                if (qd_obj_numbers(line, 3, {&R, &G, &B}, false) == 1)
                    G = B = R;
            }
            else if (line.rfind("Ke ", 0) == 0)
            {
                if (qd_obj_numbers(line, 3, {&Re, &Ge, &Be}, false) == 1)
                    Ge = Be = Re;
            }
            else if (line.rfind("Ka ", 0) == 0 || line.rfind("Pm ", 0) == 0)
                qd_obj_numbers(line, 3, {&metallic}, false);
            else if (line.rfind("Ks ", 0) == 0)
                qd_obj_numbers(line, 3, {&specular}, false);
            else if (line.rfind("d ", 0) == 0)
                qd_obj_numbers(line, 2, {&alpha}, false);
            else if (line.rfind("Ni ", 0) == 0)
                qd_obj_numbers(line, 3, {&ior}, false);
            else if (line.rfind("Ns ", 0) == 0)
            {
                double tmp = 0.0;
                qd_obj_numbers(line, 3, {&tmp}, false);
                roughness = 1.0 - std::sqrt(tmp * 0.001);
            }
            else if (line.rfind("Pr ", 0) == 0)
                qd_obj_numbers(line, 3, {&roughness}, false);
            else if (line.rfind("Ps ", 0) == 0)
                qd_obj_numbers(line, 3, {&sheen}, false);
            else if (line.rfind("Pcr ", 0) == 0) // check before "Pc " (prefix overlap)
                qd_obj_numbers(line, 4, {&clearcoat_roughness}, false);
            else if (line.rfind("Pc ", 0) == 0)
                qd_obj_numbers(line, 3, {&clearcoat}, false);
            else if (line.rfind("anisor ", 0) == 0) // check before "aniso " (prefix overlap)
                qd_obj_numbers(line, 7, {&anisotropic_rotation}, false);
            else if (line.rfind("aniso ", 0) == 0)
                qd_obj_numbers(line, 6, {&anisotropic}, false);
            else if (line.rfind("Tf ", 0) == 0)
                qd_obj_numbers(line, 3, {&transmission}, false);
        }

        // Clamp to [0,1] (ior left unconstrained)
        auto clamp01 = [](double x)
        { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); };
        R = clamp01(R);
        G = clamp01(G);
        B = clamp01(B);
        alpha = clamp01(alpha);
        specular = clamp01(specular);
        roughness = clamp01(roughness);
        metallic = clamp01(metallic);
        Re = clamp01(Re);
        Ge = clamp01(Ge);
        Be = clamp01(Be);
        sheen = clamp01(sheen);
        clearcoat = clamp01(clearcoat);
        clearcoat_roughness = clamp01(clearcoat_roughness);
        anisotropic = clamp01(anisotropic);
        anisotropic_rotation = clamp01(anisotropic_rotation);
        transmission = clamp01(transmission);

        bsdf->at(i_mtl, 0) = (dtype)R;
        bsdf->at(i_mtl, 1) = (dtype)G;
        bsdf->at(i_mtl, 2) = (dtype)B;
        bsdf->at(i_mtl, 3) = (dtype)alpha;
        bsdf->at(i_mtl, 4) = (dtype)roughness;
        bsdf->at(i_mtl, 5) = (dtype)metallic;
        bsdf->at(i_mtl, 6) = (dtype)ior;
        bsdf->at(i_mtl, 7) = (dtype)specular;
        bsdf->at(i_mtl, 8) = (dtype)Re;
        bsdf->at(i_mtl, 9) = (dtype)Ge;
        bsdf->at(i_mtl, 10) = (dtype)Be;
        bsdf->at(i_mtl, 11) = (dtype)sheen;
        bsdf->at(i_mtl, 12) = (dtype)clearcoat;
        bsdf->at(i_mtl, 13) = (dtype)clearcoat_roughness;
        bsdf->at(i_mtl, 14) = (dtype)anisotropic;
        bsdf->at(i_mtl, 15) = (dtype)anisotropic_rotation;
        bsdf->at(i_mtl, 16) = (dtype)transmission;
    }

    if (!any_found)
        bsdf->set_size(0, 17);
}

// Convert mesh to vert_list + face_ind (Blender-style, per-object self-contained)
// - Co-located vertices within "threshold" belonging to the SAME object are merged into one.
// - Identical coordinates in DIFFERENT objects are kept separate (duplicated); no cross-object
//  referencing, each object is self-contained.
// - Vertices are emitted object-by-object (in block order), so "vert_list" is grouped by object.
//  "face_ind" holds 0-based GLOBAL indices into "vert_list".
// - Requires the faces of each object to form a single contiguous block in "obj_ind"
//  (e.g. {1,1,2,2} is valid; {1,1,2,2,1} throws).
// - Weld uses a spatial hash grid with cell size "threshold" (27-cell neighborhood search);
//  lowest vertex index wins, which reproduces the insertion order of a greedy linear scan.
// - Objects are welded independently and in parallel (OpenMP); output ordering is unaffected.
template <typename dtype>
static void qd_mesh2vert_list(const arma::Mat<dtype> &mesh, // mesh, Size: [ n_mesh, 9 ]
                           const arma::uvec &obj_ind,    // Object index, 0-based, Size: [ n_mesh ]
                           arma::Mat<dtype> &vert_list,  // Out: List of vertices, Size: [ n_vert_out, 3 ]
                           arma::umat &face_ind,         // Out: face indices, 0-based, Size: [ n_mesh, 3 ]
                           dtype threshold)              // Co-location threshold for vertices, Default: 1 mm
{
    const arma::uword n_mesh = mesh.n_rows;

    if (mesh.n_cols != 9)
        throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");

    if (obj_ind.n_elem != n_mesh)
        throw std::invalid_argument("Input 'obj_ind' must have one element per mesh face.");

    if (n_mesh == 0)
    {
        vert_list.reset();
        face_ind.reset();
        return;
    }

    // Guard: faces of each object must form a single contiguous block
    {
        std::unordered_set<arma::uword> seen;
        arma::uword prev = obj_ind.at(0);
        seen.insert(prev);
        for (arma::uword n = 1; n < n_mesh; ++n)
        {
            const arma::uword cur = obj_ind.at(n);
            if (cur != prev)
            {
                if (!seen.insert(cur).second) // object re-appears after a different one
                    throw std::invalid_argument("Faces of each object must form a contiguous block in 'obj_ind'.");
                prev = cur;
            }
        }
    }

    const dtype threshold_sq = threshold * threshold;
    const dtype cell = (threshold > (dtype)0) ? threshold : (dtype)1e-6;
    const double inv_cell = 1.0 / (double)cell;

    // Object block boundaries (contiguity already verified above)
    std::vector<arma::uword> blk_start, blk_end;
    {
        arma::uword s = 0;
        for (arma::uword n = 1; n < n_mesh; ++n)
            if (obj_ind.at(n) != obj_ind.at(n - 1))
            {
                blk_start.push_back(s);
                blk_end.push_back(n);
                s = n;
            }
        blk_start.push_back(s);
        blk_end.push_back(n_mesh);
    }
    const size_t n_blk = blk_start.size();

    // Spatial hash grid key: integer cell coordinates of size "threshold"
    struct CellKey
    {
        long long x, y, z;
        bool operator==(const CellKey &o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash
    {
        size_t operator()(const CellKey &k) const
        {
            return (size_t)((unsigned long long)k.x * 73856093ULL) ^ (size_t)((unsigned long long)k.y * 19349663ULL) ^
                   (size_t)((unsigned long long)k.z * 83492791ULL);
        }
    };

    face_ind.set_size(n_mesh, 3);

    // Per-object vertex coordinates, concatenated later
    std::vector<std::vector<dtype>> bvx(n_blk), bvy(n_blk), bvz(n_blk);
    std::vector<char> non_finite(n_blk, 0); // Per object, set when a coordinate is NaN or infinite

    // Weld each object independently; objects never share vertices
#pragma omp parallel for schedule(dynamic) if (n_blk > 1 && n_mesh >= 64) num_threads(qd_omp_threads())
    for (long long b = 0; b < (long long)n_blk; ++b)
    {
        const size_t bb = (size_t)b;
        const arma::uword s = blk_start[bb], e = blk_end[bb];

        std::vector<dtype> &vx = bvx[bb], &vy = bvy[bb], &vz = bvz[bb];
        vx.reserve(3 * (e - s));
        vy.reserve(3 * (e - s));
        vz.reserve(3 * (e - s));

        std::unordered_map<CellKey, std::vector<arma::uword>, CellHash> grid;
        grid.reserve(3 * (e - s));

        const arma::uword NONE = std::numeric_limits<arma::uword>::max();

        for (arma::uword n = s; n < e; ++n)
            for (arma::uword k = 0; k < 3; ++k) // three triangle corners
            {
                const dtype x = mesh.at(n, 3 * k);
                const dtype y = mesh.at(n, 3 * k + 1);
                const dtype z = mesh.at(n, 3 * k + 2);

                // Cell indices; far-away cells are clamped to +/- 2^62 (the distance test still decides), which keeps
                // the casts and the neighbor indices below in range; the same comparison catches NaN and Inf
                constexpr double cell_max = 4611686018427387904.0; // 2^62
                double fx = std::floor((double)x * inv_cell), fy = std::floor((double)y * inv_cell), fz = std::floor((double)z * inv_cell);
                if (!(std::abs(fx) < cell_max && std::abs(fy) < cell_max && std::abs(fz) < cell_max))
                {
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    {
                        non_finite[bb] = 1;
                        face_ind.at(n, k) = 0;
                        continue;
                    }
                    fx = std::max(-cell_max, std::min(cell_max, fx));
                    fy = std::max(-cell_max, std::min(cell_max, fy));
                    fz = std::max(-cell_max, std::min(cell_max, fz));
                }
                const long long cx = (long long)fx, cy = (long long)fy, cz = (long long)fz;

                // Search the 27 neighboring cells; lowest index wins (= greedy scan order)
                arma::uword idx = NONE;
                for (long long ix = cx - 1; ix <= cx + 1; ++ix)
                    for (long long iy = cy - 1; iy <= cy + 1; ++iy)
                        for (long long iz = cz - 1; iz <= cz + 1; ++iz)
                        {
                            auto it = grid.find(CellKey{ix, iy, iz});
                            if (it == grid.end())
                                continue;

                            for (const arma::uword g : it->second) // bucket is sorted by insertion
                            {
                                if (g >= idx)
                                    break;
                                const dtype dx = vx[g] - x, dy = vy[g] - y, dz = vz[g] - z;
                                if (dx * dx + dy * dy + dz * dz <= threshold_sq)
                                {
                                    idx = g;
                                    break;
                                }
                            }
                        }

                if (idx == NONE) // add new vertex
                {
                    idx = (arma::uword)vx.size();
                    vx.push_back(x);
                    vy.push_back(y);
                    vz.push_back(z);
                    grid[CellKey{cx, cy, cz}].push_back(idx);
                }

                face_ind.at(n, k) = idx; // object-local index, shifted to global below
            }
    }

    for (size_t b = 0; b < n_blk; ++b)
        if (non_finite[b])
            throw std::invalid_argument("Input 'mesh' must contain finite coordinates only.");

    // Prefix offsets over the per-object vertex lists
    std::vector<arma::uword> offs(n_blk + 1, 0);
    for (size_t b = 0; b < n_blk; ++b)
        offs[b + 1] = offs[b] + (arma::uword)bvx[b].size();

    // Assemble output vertex list, Size: [ n_vert, 3 ]
    const arma::uword n_vert = offs[n_blk];
    vert_list.set_size(n_vert, 3);

#pragma omp parallel for schedule(dynamic) if (n_blk > 1 && n_vert >= 8192) num_threads(qd_omp_threads())
    for (long long b = 0; b < (long long)n_blk; ++b)
    {
        const size_t bb = (size_t)b;
        const arma::uword o = offs[bb];

        for (arma::uword n = blk_start[bb]; n < blk_end[bb]; ++n)
            for (arma::uword k = 0; k < 3; ++k)
                face_ind.at(n, k) += o; // 0-based global index

        for (size_t i = 0; i < bvx[bb].size(); ++i)
        {
            vert_list.at(o + i, 0) = bvx[bb][i];
            vert_list.at(o + i, 1) = bvy[bb][i];
            vert_list.at(o + i, 2) = bvz[bb][i];
        }
    }
}

// Split objects into connected components ("separate by loose parts")
// - Two faces belong to the same part if they share at least one vertex index; connectivity is
//  therefore defined by the welded vertex list, not by coordinates.
// - Parts never span objects, even if objects happen to share vertex indices.
// - Union-find over vertex indices, O(n_mesh * inverse-Ackermann); parts are numbered in order of
//  their first face, so the output order follows the input face order.
// - Parts are disjoint by construction, so splitting never duplicates vertices.
static void qd_separate_loose_parts(const arma::umat &face_ind, // Face indices, Size: [ n_mesh, 3 ]
                                 const arma::uvec &obj_ind,  // Object index or empty, Size: [ n_mesh ]
                                 arma::uword n_vert,         // Number of vertices in the vertex list
                                 std::vector<arma::uword> &face_order, // Out: face indices grouped by part
                                 std::vector<arma::uword> &part_bnd,   // Out: part boundaries in "face_order", Size: [ n_part+1 ]
                                 std::vector<arma::uword> &part_obj)   // Out: parent object of each part, Size: [ n_part ]
{
    const arma::uword n_mesh = face_ind.n_rows;

    std::vector<arma::uword> parent(n_vert);
    std::vector<unsigned char> rank(n_vert, 0);
    for (arma::uword i = 0; i < n_vert; ++i)
        parent[i] = i;

    auto find = [&parent](arma::uword x) -> arma::uword
    {
        while (parent[x] != x) // path halving
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    auto unite = [&](arma::uword a, arma::uword b)
    {
        a = find(a), b = find(b);
        if (a == b)
            return;
        if (rank[a] < rank[b])
            std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b])
            ++rank[a];
    };

    for (arma::uword i = 0; i < n_mesh; ++i)
    {
        unite(face_ind.at(i, 0), face_ind.at(i, 1));
        unite(face_ind.at(i, 1), face_ind.at(i, 2));
    }

    // Assign a part to each face; key on (root, object) so parts cannot span objects
    struct PartKey
    {
        arma::uword root, obj;
        bool operator==(const PartKey &o) const { return root == o.root && obj == o.obj; }
    };
    struct PartHash
    {
        size_t operator()(const PartKey &k) const
        {
            return (size_t)(k.root * 1000003ULL) ^ (size_t)(k.obj * 2654435761ULL);
        }
    };

    std::unordered_map<PartKey, arma::uword, PartHash> key2part;
    key2part.reserve(1024);

    std::vector<arma::uword> part_of_face(n_mesh), count;
    part_obj.clear();

    for (arma::uword i = 0; i < n_mesh; ++i)
    {
        const PartKey key{find(face_ind.at(i, 0)), !obj_ind.empty() ? obj_ind.at(i) : (arma::uword)0};

        arma::uword p;
        if (auto it = key2part.find(key); it != key2part.end())
            p = it->second;
        else // new part, numbered in order of first appearance
        {
            p = (arma::uword)count.size();
            key2part.emplace(key, p);
            count.push_back(0);
            part_obj.push_back(key.obj);
        }

        part_of_face[i] = p;
        ++count[p];
    }

    // Counting sort of the faces by part (stable: face order within a part is preserved)
    const arma::uword n_part = (arma::uword)count.size();
    part_bnd.assign(n_part + 1, 0);
    for (arma::uword p = 0; p < n_part; ++p)
        part_bnd[p + 1] = part_bnd[p] + count[p];

    std::vector<arma::uword> cursor(part_bnd.begin(), part_bnd.end() - 1);
    face_order.resize(n_mesh);
    for (arma::uword i = 0; i < n_mesh; ++i)
        face_order[cursor[part_of_face[i]]++] = i;
}

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!SECTION_DESC
These functions handle the geometry of a site and the propagation effects that depend on it. They read and write 3D
models with their materials, build and check triangle meshes, sort meshes and point clouds for fast spatial searches,
intersect rays with meshes and points, and compute the reflection and transmission at surfaces and the diffraction gain
of a link. They are the building blocks of site-specific simulations, such as ray tracing in a city model or a room.

**Functions by task**:

- **Files**: [[obj_read]] reads a Wavefront OBJ model with its materials, [[obj_write]] writes one,
  [[mitsuba_xml_write]] exports a scene for Mitsuba 3 and Sionna RT, [[write_png]] saves a map of values as an
  image with the colors of [[colormap]].
- **Meshes**: [[cube]], [[plane]] and [[icosphere]] build simple bodies, [[subdivide_triangles]] refines a mesh,
  [[path_to_tube]] turns a path into a tube for display, [[mesh_check]] finds modeling errors, and [[point_inside_mesh]]
  tests whether points lie inside objects.
- **Spatial index**: [[triangle_mesh_segmentation]] and [[point_cloud_segmentation]] sort a mesh or a point cloud into
  spatial clusters, and [[triangle_mesh_aabb]] and [[point_cloud_aabb]] give their bounding boxes. The intersection
  functions use both to skip distant geometry.
- **Rays**: [[ray_triangle_intersect]] finds where rays hit a mesh, [[ray_point_intersect]] finds the points inside ray
  tubes, and [[subdivide_rays]] splits ray tubes into four.
- **Propagation**: [[calc_diffraction_gain]] gives the diffraction gain of links in a mesh. [[ray_mesh_interact]] gives
  the reflection and transmission at the faces that rays hit, and [[ray_state_update]] corrects them for the medium a
  ray travels in.
- **Path data**: [[path]] holds one traced path; [[coord2path]] and [[combine_irs_coord]] turn interaction coordinates
  into path geometry.

**Terms**:

| Term | Meaning |
| --- | --- |
| Mesh | A surface made of triangles (faces), one row per face with the corners {x1, y1, z1, x2, y2, z2, x3, y3, z3} in [m]. The corners run counterclockwise when seen from the front side. |
| Object | A group of faces that forms one body, such as a wall or a building (`obj_ind`). |
| Material table | The properties of each material, one entry per property name (`mtl_prop`, the `csv_prop` output of [[obj_read]]). The [material model](http://quadriga-lib.org/quadriga_lib_material_model.md) defines the properties and formulas, the [materials format](formats.html#materials) the CSV file. |
| Sheet | A face of a material with a thickness `thk` > 0. It stands for a thin layer, such as a window pane, that is not modeled as a body. |
| Sub-mesh, sub-cloud | A spatial cluster of faces or points after segmentation; `sub_mesh_ind` and `sub_cloud_ind` hold the first row of each. |
| AABB | Axis-aligned bounding box, one row {x_min, x_max, y_min, y_max, z_min, z_max} per sub-mesh or sub-cloud. |
| Ray | A straight segment from an origin `orig` to a destination `dest`. |
| Ray tube | A ray with a triangular cross-section that widens with distance: `trivec` holds the corners of the wavefront relative to the origin, `tridir` the directions of the three corner rays. |
| FBS, SBS | The first and second point where a ray hits the mesh. |
| EM mode, scalar mode | EM mode follows polarized waves with a 2×2 Jones matrix per path. Scalar mode (flag `"scalar"`) follows one complex coefficient, such as the sound pressure in acoustics. |

**Conventions**:

- Positions, points, faces and rays: one row per item, in [m] in the global Cartesian coordinate system. Path data
  (`interact_coord`, `path_coord`) has one column per point, as in the [[channel]] class.
- Link ends are `tx_pos` and `rx_pos`, ray segments `orig` and `dest`. For the reverse link, swap `tx_pos` and
  `rx_pos`.
- Indices: faces, vertices, objects, sub-meshes and sub-clouds are 0-based. Material indices are 1-based, with 0 for
  no material (air). The hit indices `fbs_ind` and `sbs_ind` are 1-based, with 0 for no hit, and so are the row maps
  `forward_ind` and `mesh_ind` of the segmentation functions, with 0 for padding.
- Polarization transfer matrix `polmat`: in EM mode 8 rows per path, interleaved complex and column-major,
  `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]`. The first letter is the receive polarization, the second the transmit
  polarization, as in the `polmat` of [[get_channels_spherical]]. In scalar mode 2 rows `[Re Im]`.
- Kernels: `use_kernel` 0 selects one automatically, 1 the generic C++ code, 2 AVX2 and 3 CUDA; a kernel that is not
  available throws.
SECTION_DESC!*/

/*!MD
# obj_read
Read a Wavefront OBJ file with its geometry and materials

- The file holds triangles only, as Blender exports them with "Triangulated Mesh". The function returns the faces as
  a mesh and as a vertex list with indices, the object of each face, and two kinds of materials:
  - visual materials from the MTL file next to the OBJ file (`mtl_ind`, `mtl_names`, `bsdf`), used for display;
  - propagation materials from a material table (`csv_ind`, `csv_names`, `csv_prop`), read from a CSV file or taken
    from the built-in table of ITU-R P.2040 materials.
- A face gets the table entry whose name equals its `usemtl` name, or the part of that name before the first dot, so
  that Blender copies such as `concrete.001` map to `concrete`. Several visual materials can share one table entry.
- With an empty `fn`, only the material table is read, e.g. to inspect a CSV file or the built-in table.

## Declaration:
```
arma::uword quadriga_lib::obj_read(
    const std::string &fn,
    const std::string &fn_csv = "",
    const flag_list &flags = {},
    arma::Mat<dtype> *mesh = nullptr,
    arma::Mat<dtype> *vert_list = nullptr,
    arma::umat *face_ind = nullptr,
    arma::uvec *obj_ind = nullptr,
    std::vector<std::string> *obj_names = nullptr,
    arma::uvec *mtl_ind = nullptr,
    std::vector<std::string> *mtl_names = nullptr,
    arma::Mat<dtype> *bsdf = nullptr,
    arma::uvec *csv_ind = nullptr,
    std::vector<std::string> *csv_names = nullptr,
    std::unordered_map<std::string, std::vector<dtype>> *csv_prop = nullptr);
```

## Inputs:
- **`fn`** — Path of the OBJ file; empty: only the material table is read
- **`fn_csv`** *(optional)* — Path of the material table (format: [materials](formats.html#materials)); empty: the
  built-in table
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"strictmtl"`: a `usemtl` name without table entry throws; without it, the face gets material 0

## Outputs:
- **`mesh`** *(optional)* — Triangle mesh; `[n_mesh, 9]`
- **`vert_list`** *(optional)* — All vertices of the file in [m]; `[n_vert, 3]`
- **`face_ind`** *(optional)* — Corners of each face as 0-based rows of `vert_list`; `[n_mesh, 3]`
- **`obj_ind`** *(optional)* — Object of each face, 0-based; `[n_mesh]`
- **`obj_names`** *(optional)* — Names of the objects (`o` lines) in file order, also of objects without faces;
  `object` for faces before the first `o` line
- **`mtl_ind`** *(optional)* — Visual material of each face, 1-based, 0 = none; `[n_mesh]`
- **`mtl_names`** *(optional)* — Names of the visual materials; `[n_mtl]`
- **`bsdf`** *(optional)* — Principled BSDF values of the visual materials from the MTL file, columns
  {R, G, B, alpha, roughness, metallic, ior, specular, emission R, G, B, sheen, clearcoat, clearcoat roughness,
  anisotropic, anisotropic rotation, transmission}; empty without an MTL file; `[n_mtl, 17]`
- **`csv_ind`** *(optional)* — Table material of each face, 1-based, 0 = none (used as `mtl_ind` by the propagation
  functions); `[n_mesh]`
- **`csv_names`** *(optional)* — Names of all materials of the table; `[n_csv]`
- **`csv_prop`** *(optional)* — The material table: one vector of `n_csv` values per column name (used as `mtl_prop`
  by the propagation functions)

## Returns:
- Number of faces `n_mesh`

## Notes:
- **OBJ syntax**: faces may be written as `v`, `v/vt`, `v//vn` or `v/vt/vn`; a negative index counts back from the
  last vertex before the face line. Polygons with more than three corners, index 0, indices beyond the vertices
  defined so far and vertex lines with fewer than three numbers throw `std::runtime_error` with the line number. Lines
  may end in LF or CRLF.
- **No material**: `usemtl (null)`, as [[obj_write]] writes it, gives material 0 in `mtl_ind` and `csv_ind`,
  also with `"strictmtl"`.

## See also:
- [[obj_write]], [[mitsuba_xml_write]] (write the model)
- [[mesh_check]] (finds modeling errors)
MD!*/

template <typename dtype>
arma::uword quadriga_lib::obj_read(const std::string &fn, const std::string &fn_csv, const flag_list &flags, arma::Mat<dtype> *mesh,
                                   arma::Mat<dtype> *vert_list, arma::umat *face_ind, arma::uvec *obj_ind,
                                   std::vector<std::string> *obj_names, arma::uvec *mtl_ind, std::vector<std::string> *mtl_names,
                                   arma::Mat<dtype> *bsdf, arma::uvec *csv_ind, std::vector<std::string> *csv_names,
                                   std::unordered_map<std::string, std::vector<dtype>> *csv_prop)
{
    flags.check({"strictmtl"});
    const bool csv_strict = flags.has("strictmtl");
    qd_check_alias_outputs(mesh, "mesh", vert_list, "vert_list");
    qd_check_alias_outputs(mesh, "mesh", bsdf, "bsdf");
    qd_check_alias_outputs(vert_list, "vert_list", bsdf, "bsdf");
    qd_check_alias_outputs(face_ind, "face_ind", obj_ind, "obj_ind");
    qd_check_alias_outputs(face_ind, "face_ind", mtl_ind, "mtl_ind");
    qd_check_alias_outputs(face_ind, "face_ind", csv_ind, "csv_ind");
    qd_check_alias_outputs(obj_ind, "obj_ind", mtl_ind, "mtl_ind");
    qd_check_alias_outputs(obj_ind, "obj_ind", csv_ind, "csv_ind");
    qd_check_alias_outputs(mtl_ind, "mtl_ind", csv_ind, "csv_ind");
    qd_check_alias_outputs(obj_names, "obj_names", mtl_names, "mtl_names");
    qd_check_alias_outputs(obj_names, "obj_names", csv_names, "csv_names");
    qd_check_alias_outputs(mtl_names, "mtl_names", csv_names, "csv_names");

    const bool want_csv_table = (csv_ind != nullptr || csv_names != nullptr || csv_prop != nullptr);

    // Material table (loaded on demand). Lives across the whole function for the lambdas below.
    MtlTable table;

    // Copy the table's column outputs to csv_names / csv_prop
    auto fill_csv_table_out = [&](const MtlTable &T)
    {
        if (csv_names != nullptr)
            *csv_names = T.names;
        if (csv_prop != nullptr)
        {
            csv_prop->clear();
            for (size_t c = 0; c < T.columns.size(); ++c)
            {
                std::vector<dtype> col(T.values[c].size());
                for (size_t r = 0; r < T.values[c].size(); ++r)
                    col[r] = (dtype)T.values[c][r];
                (*csv_prop)[T.columns[c]] = std::move(col);
            }
        }
    };

    // Reset all geometry / .mtl outputs to empty (shaped 0-row where applicable)
    auto empty_geometry_outputs = [&]()
    {
        if (mesh != nullptr)
            mesh->set_size(0, 9);
        if (vert_list != nullptr)
            vert_list->set_size(0, 3);
        if (face_ind != nullptr)
            face_ind->set_size(0, 3);
        if (obj_ind != nullptr)
            obj_ind->set_size(0);
        if (obj_names != nullptr)
            obj_names->clear();
        if (mtl_ind != nullptr)
            mtl_ind->set_size(0);
        if (mtl_names != nullptr)
            mtl_names->clear();
        if (bsdf != nullptr)
            bsdf->set_size(0, 17);
        if (csv_ind != nullptr)
            csv_ind->set_size(0);
    };

    // Table-only mode: no geometry, just populate the requested material-table outputs
    if (fn.empty())
    {
        empty_geometry_outputs();
        if (want_csv_table)
        {
            table = qd_load_mtl_table(fn_csv);
            fill_csv_table_out(table);
        }
        return 0;
    }

    // Open the .obj file
    std::filesystem::path obj_file{fn};
    if (!std::filesystem::exists(obj_file))
        throw std::runtime_error("File '" + fn + "' does not exist.");
    if (!std::filesystem::is_regular_file(obj_file))
        throw std::runtime_error("File '" + fn + "' is not a regular file.");

    std::ifstream fileR{obj_file, std::ios::in};
    if (!fileR.is_open())
        throw std::runtime_error("Cannot open file '" + fn + "'.");

    // Pass 1: count vertices and faces
    arma::uword n_vert = 0, n_faces = 0;
    {
        std::string line;
        while (std::getline(fileR, line))
        {
            qd_strip_cr(line);
            qd_strip_leading_ws(line); // indented statements
            if (qd_obj_statement(line, 'v'))
                ++n_vert;
            else if (qd_obj_statement(line, 'f'))
                ++n_faces;
        }
    }

    // Without outputs the parse below still runs: it validates the faces (index range, triangles)

    // Load the material table now if any csv output is requested (needed for csv_ind resolution)
    if (want_csv_table)
        table = qd_load_mtl_table(fn_csv);

    // What needs to be materialized during the parse
    const bool need_vert = (mesh != nullptr || vert_list != nullptr);
    const bool need_face = (mesh != nullptr || face_ind != nullptr);
    const bool collect_mtl = (mtl_ind != nullptr || mtl_names != nullptr || bsdf != nullptr);

    // Vertex buffer (output or scratch)
    std::vector<dtype> vert_scratch;
    dtype *p_vert = nullptr;
    if (need_vert)
    {
        if (vert_list != nullptr)
        {
            vert_list->set_size(n_vert, 3);
            p_vert = vert_list->memptr();
        }
        else
        {
            vert_scratch.resize((size_t)n_vert * 3);
            p_vert = vert_scratch.data();
        }
    }

    // Face-index buffer (output or scratch)
    std::vector<arma::uword> face_scratch;
    arma::uword *p_face = nullptr;
    if (need_face)
    {
        if (face_ind != nullptr)
        {
            face_ind->set_size(n_faces, 3);
            p_face = face_ind->memptr();
        }
        else
        {
            face_scratch.resize((size_t)n_faces * 3);
            p_face = face_scratch.data();
        }
    }

    // Per-face index outputs
    arma::uword *p_obj = nullptr;
    if (obj_ind != nullptr)
    {
        obj_ind->set_size(n_faces);
        p_obj = obj_ind->memptr();
    }
    arma::uword *p_mtl = nullptr;
    if (mtl_ind != nullptr)
    {
        mtl_ind->set_size(n_faces);
        p_mtl = mtl_ind->memptr();
    }
    arma::uword *p_csv = nullptr;
    if (csv_ind != nullptr)
    {
        csv_ind->set_size(n_faces);
        p_csv = csv_ind->memptr();
    }

    // Material / object interning helpers
    std::vector<std::string> local_mtl_names;
    std::unordered_map<std::string, arma::uword> mtl_lookup;
    std::vector<std::string> local_obj_names;

    auto intern_mtl = [&](const std::string &nm) -> arma::uword
    {
        auto it = mtl_lookup.find(nm);
        if (it != mtl_lookup.end())
            return it->second;
        arma::uword idx = (arma::uword)local_mtl_names.size();
        local_mtl_names.push_back(nm);
        mtl_lookup[nm] = idx;
        return idx;
    };

    auto resolve_csv = [&](const std::string &raw) -> arma::uword
    {
        auto it = table.index.find(raw);
        if (it != table.index.end())
            return it->second + 1;
        std::string stripped = qd_base_material_name(raw);
        if (stripped != raw)
        {
            auto it2 = table.index.find(stripped);
            if (it2 != table.index.end())
                return it2->second + 1;
        }
        if (csv_strict)
            throw std::runtime_error("Material '" + raw + "' referenced in '" + fn + "' is not present in the material table.");
        return 0; // 0 = no material (outside)
    };

    // Pass 2: parse geometry, objects and materials
    fileR.clear();
    fileR.seekg(0, std::ios::beg);

    arma::uword i_vert = 0, i_face = 0;
    arma::uword cur_obj = 0;
    bool have_obj = false;
    arma::uword cur_mtl = 0;
    arma::uword cur_csv = 0;
    std::string mtllib_fn;
    std::string line;
    size_t line_no = 0;

    while (std::getline(fileR, line))
    {
        ++line_no;
        qd_strip_cr(line);
        qd_strip_leading_ws(line);

        // mtllib reference (used later to locate the .mtl file)
        if (line.rfind("mtllib ", 0) == 0)
        {
            mtllib_fn = qd_trim_ws(line.substr(7));
            continue;
        }

        // Vertex "v x y z"; values after z (w, colors) are ignored
        if (qd_obj_statement(line, 'v'))
        {
            if (i_vert >= n_vert)
                throw std::runtime_error("Malformed vertex data in '" + fn + "'.");
            dtype x = dtype(0), y = dtype(0), z = dtype(0);
            bool range = false;
            if (qd_obj_numbers(line, 1, {&x, &y, &z}, true, &range) != 3)
                throw std::runtime_error("Malformed vertex data in '" + fn + "', line " + std::to_string(line_no) +
                                         (range ? ": a coordinate is beyond the range of single precision."
                                                : ": a vertex needs three numbers."));
            if (need_vert)
            {
                p_vert[i_vert] = x;
                p_vert[i_vert + n_vert] = y;
                p_vert[i_vert + 2 * n_vert] = z;
            }
            ++i_vert;
            continue;
        }

        // Face "f " (1-based or negative relative indices in the file)
        if (qd_obj_statement(line, 'f'))
        {
            if (i_face >= n_faces)
                throw std::runtime_error("Malformed face data in '" + fn + "'.");

            unsigned long long mag[4];
            bool neg[4];
            const int n_ref = qd_parse_face_refs(line.c_str(), mag, neg);
            if (n_ref < 3)
                throw std::runtime_error("Malformed face data in '" + fn + "', line " + std::to_string(line_no) +
                                         ": a face needs three vertex references.");
            if (n_ref > 3)
                throw std::runtime_error("Mesh in '" + fn + "' is not triangulated (quads/n-gons unsupported).");

            // 0-based vertex index; index 0 and indices beyond the vertices defined so far are invalid
            arma::uword abc[3];
            for (int k = 0; k < 3; ++k)
            {
                if (mag[k] == 0 || mag[k] > (unsigned long long)i_vert)
                    throw std::runtime_error("Malformed face data in '" + fn + "': face " + std::to_string(i_face + 1) +
                                             " references a vertex that is 0 or beyond the " + std::to_string(i_vert) +
                                             " vertices defined before it.");
                abc[k] = neg[k] ? i_vert - (arma::uword)mag[k] : (arma::uword)mag[k] - 1;
            }

            // Assign material (0 for faces before any usemtl)
            if (p_mtl != nullptr)
                p_mtl[i_face] = cur_mtl;
            if (p_csv != nullptr)
                p_csv[i_face] = cur_csv;

            // Assign object (synthetic single object for files without an "o" line)
            if (!have_obj)
            {
                local_obj_names.push_back("object");
                cur_obj = 0;
                have_obj = true;
            }
            if (p_obj != nullptr)
                p_obj[i_face] = cur_obj;

            if (need_face)
            {
                p_face[i_face] = abc[0];
                p_face[i_face + n_faces] = abc[1];
                p_face[i_face + 2 * n_faces] = abc[2];
            }
            ++i_face;
            continue;
        }

        // Object "o " (precedes the object's vertices, materials and faces)
        if (line.length() > 2 && line[0] == 'o' && line[1] == ' ')
        {
            local_obj_names.push_back(qd_trim_ws(line.substr(2)));
            cur_obj = (arma::uword)local_obj_names.size() - 1;
            have_obj = true;
            // A new object resets the active material
            cur_mtl = 0;
            cur_csv = 0;
            continue;
        }

        // Material "usemtl " (defines the material for the following faces)
        // "usemtl (null)" (written by obj_write) marks the following faces as having no material
        if (line.rfind("usemtl ", 0) == 0)
        {
            std::string raw = qd_trim_ws(line.substr(7));
            if (raw == "(null)")
            {
                cur_mtl = 0;
                cur_csv = 0;
                continue;
            }
            if (collect_mtl)
                cur_mtl = intern_mtl(raw) + 1; // 1-based; 0 = no material
            if (csv_ind != nullptr)
                cur_csv = resolve_csv(raw); // stripped name -> EM/acoustic table
            continue;
        }
    }

    // Names outputs
    if (obj_names != nullptr)
        *obj_names = local_obj_names;
    if (mtl_names != nullptr)
        *mtl_names = local_mtl_names;

    // Assemble the triangle mesh from vertices and face indices
    if (mesh != nullptr)
    {
        mesh->set_size(n_faces, 9);
        dtype *p_mesh = mesh->memptr();
        for (arma::uword n = 0; n < n_faces; ++n)
        {
            arma::uword a = p_face[n], b = p_face[n + n_faces], c = p_face[n + 2 * n_faces]; // checked in the parse
            p_mesh[n] = p_vert[a];
            p_mesh[n + n_faces] = p_vert[a + n_vert];
            p_mesh[n + 2 * n_faces] = p_vert[a + 2 * n_vert];
            p_mesh[n + 3 * n_faces] = p_vert[b];
            p_mesh[n + 4 * n_faces] = p_vert[b + n_vert];
            p_mesh[n + 5 * n_faces] = p_vert[b + 2 * n_vert];
            p_mesh[n + 6 * n_faces] = p_vert[c];
            p_mesh[n + 7 * n_faces] = p_vert[c + n_vert];
            p_mesh[n + 8 * n_faces] = p_vert[c + 2 * n_vert];
        }
    }

    fileR.close();

    // EM/acoustic table outputs (csv_ind was filled during the parse)
    if (want_csv_table)
        fill_csv_table_out(table);

    // Visual BSDF from the companion .mtl file
    if (bsdf != nullptr)
        qd_read_mtl_bsdf<dtype>(obj_file, mtllib_fn, local_mtl_names, bsdf);

    return n_faces;
}

template arma::uword quadriga_lib::obj_read(const std::string &fn, const std::string &fn_csv, const flag_list &flags,
                                            arma::Mat<float> *mesh, arma::Mat<float> *vert_list, arma::umat *face_ind,
                                            arma::uvec *obj_ind, std::vector<std::string> *obj_names, arma::uvec *mtl_ind,
                                            std::vector<std::string> *mtl_names, arma::Mat<float> *bsdf, arma::uvec *csv_ind,
                                            std::vector<std::string> *csv_names,
                                            std::unordered_map<std::string, std::vector<float>> *csv_prop);

template arma::uword quadriga_lib::obj_read(const std::string &fn, const std::string &fn_csv, const flag_list &flags,
                                            arma::Mat<double> *mesh, arma::Mat<double> *vert_list, arma::umat *face_ind,
                                            arma::uvec *obj_ind, std::vector<std::string> *obj_names, arma::uvec *mtl_ind,
                                            std::vector<std::string> *mtl_names, arma::Mat<double> *bsdf, arma::uvec *csv_ind,
                                            std::vector<std::string> *csv_names,
                                            std::unordered_map<std::string, std::vector<double>> *csv_prop);

/*!MD
# obj_write
Write a triangle mesh with its objects and materials as a Wavefront OBJ file

- The geometry is given either as a mesh or as a vertex list with face indices. The faces are written grouped by
  object. With materials, the function also writes the MTL file for display and, with `csv_names`, the material table
  as a CSV file; both are named after the OBJ file.
- With `mesh`, the corners of one object that are closer than `threshold` become one vertex; objects do not share
  vertices. With `vert_list` and `face_ind`, each object gets its own copy of the vertices it uses, so
  [[obj_read]] returns the same faces with other vertex numbers.

## Declaration:
```
void quadriga_lib::obj_write(
    const std::string &fn,
    const flag_list &flags = {},
    const arma::Mat<dtype> &mesh = {},
    const arma::uvec &obj_ind = {},
    const arma::uvec &mtl_ind = {},
    const std::vector<std::string> &obj_names = {},
    const std::vector<std::string> &mtl_names = {},
    const arma::Mat<dtype> &vert_list = {},
    const arma::umat &face_ind = {},
    const arma::Mat<dtype> &bsdf = {},
    double threshold = 0.001,
    const arma::uvec &csv_ind = {},
    const std::vector<std::string> &csv_names = {},
    const std::unordered_map<std::string, std::vector<dtype>> &csv_prop = {},
    arma::Mat<dtype> *vert_list_out = nullptr,
    arma::umat *face_ind_out = nullptr);
```

## Inputs:
- **`fn`** — Path of the OBJ file, ending in `.obj`; empty: no file is written, only the outputs
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"split"`: splits each object into its connected parts (faces that share a vertex), named `name.001`, `name.002`,
    ...
  - `"defaults"`: the CSV file also gets the columns of the material model that `csv_prop` lacks, with their defaults
- **`mesh`** *(optional)* — Triangle mesh; not together with `vert_list`; `[n_mesh, 9]`
- **`obj_ind`** *(optional)* — Object of each face, 0-based; the faces of one object must follow each other; empty: one
  object named `object`; `[n_mesh]`
- **`mtl_ind`** *(optional)* — Visual material of each face, 1-based, 0 = none; `[n_mesh]`
- **`obj_names`** *(optional)* — Object names, at least `max(obj_ind) + 1`; needed with `obj_ind`; not blank, no line
  break
- **`mtl_names`** *(optional)* — Names of the visual materials, at least `max(mtl_ind)`; no line break
- **`vert_list`** *(optional)* — Vertices in [m]; together with `face_ind`; `[n_vert, 3]`
- **`face_ind`** *(optional)* — Corners of each face as 0-based rows of `vert_list`; `[n_mesh, 3]`
- **`bsdf`** *(optional)* — Principled BSDF values of the visual materials, columns as the `bsdf` output of
  [[obj_read]]; empty: gray; `[n_mtl, 17]`
- **`threshold`** *(optional)* — Distance in [m] below which the corners of one object become one vertex
- **`csv_ind`** *(optional)* — Table material of each face, 1-based, 0 = none (see Notes); `[n_mesh]`
- **`csv_names`** *(optional)* — Names of all materials of the table; unique, not empty, without comma, line break or
  leading `#` or `"`; needed for the CSV file
- **`csv_prop`** *(optional)* — Material table, one vector per column name with one value per `csv_names` entry

## Outputs:
- **`vert_list_out`** *(optional)* — With `mesh`: the merged vertices as written in [m]; with `vert_list`: a copy of
  `vert_list`; `[n_vert, 3]`
- **`face_ind_out`** *(optional)* — Corners of each face as 0-based rows of `vert_list_out`; with `vert_list`: a copy
  of `face_ind`; `[n_mesh, 3]`

## Notes:
- **Material names in the file**: each face gets a `usemtl` name, from which [[obj_read]] finds the table entry
  again. Without `mtl_ind` it is the `csv_names` entry of the face. With `mtl_ind` it is the `mtl_names` entry, and
  that name, or its part before the first dot, must equal the `csv_names` entry of the face (`csv_ind` 0: no entry
  may match). Without `mtl_ind` and `csv_ind`, the file has no materials and no MTL file is written.
- **Faces without material** that follow faces with one in the same object get `usemtl (null)`, which
  [[obj_read]] reads as 0; a used material named `(null)` is therefore rejected.
- **MTL entries**: equal names with equal `bsdf` rows become one entry; equal names with different rows are renamed
  `name.001`, `name.002`, ...
- **`"split"`** follows the merged vertices, so a mesh whose corners were not merged gives one part per face.
- **CSV columns**: the columns of the material model come first, in a fixed order, then the other columns of
  `csv_prop` in alphabetical order. `"defaults"` fills `a`, `e` and `fRef` with 1, `side` with 3.29 and the others
  with 0.

## See also:
- [[obj_read]] (reads the file)
MD!*/

template <typename dtype>
void quadriga_lib::obj_write(const std::string &fn,
                             const flag_list &flags,
                             const arma::Mat<dtype> &mesh,
                             const arma::uvec &obj_ind,
                             const arma::uvec &mtl_ind,
                             const std::vector<std::string> &obj_names,
                             const std::vector<std::string> &mtl_names,
                             const arma::Mat<dtype> &vert_list,
                             const arma::umat &face_ind,
                             const arma::Mat<dtype> &bsdf,
                             double threshold_in,
                             const arma::uvec &csv_ind,
                             const std::vector<std::string> &csv_names,
                             const std::unordered_map<std::string, std::vector<dtype>> &csv_prop,
                             arma::Mat<dtype> *vert_list_out,
                             arma::umat *face_ind_out)
{
    flags.check({"defaults", "split"});
    const bool csv_write_defaults = flags.has("defaults"), split_loose_parts = flags.has("split");
    const dtype threshold = dtype(threshold_in);
    // Mode selection: mesh XOR (vert_list + face_ind)
    const bool has_mesh = !mesh.empty();
    const bool has_vl = !vert_list.empty();
    const bool has_fi = !face_ind.empty();

    if (has_mesh && (has_vl || has_fi))
        throw std::invalid_argument("Provide either 'mesh' or 'vert_list'+'face_ind', not both.");
    if (!has_mesh && !has_vl && !has_fi)
        throw std::invalid_argument("Either 'mesh' or 'vert_list'+'face_ind' must be given.");
    if (!has_mesh && (!has_vl || !has_fi))
        throw std::invalid_argument("'vert_list' and 'face_ind' must be given together.");
    qd_check_alias(vert_list_out, "vert_list_out", &mesh, &vert_list, &bsdf);
    qd_check_alias(face_ind_out, "face_ind_out", &obj_ind, &mtl_ind, &face_ind, &csv_ind);

    if (fn.empty() && vert_list_out == nullptr && face_ind_out == nullptr)
        return;

    // Number of faces + basic shape checks
    arma::uword n_mesh = 0;
    if (has_mesh)
    {
        if (mesh.n_cols != 9)
            throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");
        n_mesh = mesh.n_rows;
    }
    else
    {
        if (vert_list.n_cols != 3)
            throw std::invalid_argument("Input 'vert_list' must have 3 columns.");
        if (face_ind.n_cols != 3)
            throw std::invalid_argument("Input 'face_ind' must have 3 columns.");
        n_mesh = face_ind.n_rows;
    }

    if (n_mesh == 0)
        throw std::invalid_argument("No faces to write (empty geometry).");

    // Validate obj_ind: 0-based, each object a contiguous block
    if (!obj_ind.empty())
    {
        if (obj_ind.n_elem != n_mesh)
            throw std::invalid_argument("Input 'obj_ind' must have one element per face.");

        std::unordered_set<arma::uword> seen;
        arma::uword prev = obj_ind.at(0);
        seen.insert(prev);
        for (arma::uword n = 1; n < n_mesh; ++n)
        {
            const arma::uword cur = obj_ind.at(n);
            if (cur != prev)
            {
                if (!seen.insert(cur).second)
                    throw std::invalid_argument("Faces of each object must form a contiguous block in 'obj_ind'.");
                prev = cur;
            }
        }

        if (obj_names.size() <= obj_ind.max())
            throw std::invalid_argument("'obj_names' is missing or too short for the given 'obj_ind'.");
    }

    // An empty name gives an "o" line that obj_read ignores, which merges the object with the one before; a line
    // break would split the "o" line
    for (size_t i = 0; i < obj_names.size(); ++i)
        if (qd_trim_ws(obj_names[i]).empty() || obj_names[i].find_first_of("\r\n") != std::string::npos)
            throw std::invalid_argument("Entry " + std::to_string(i) +
                                        ": Names in 'obj_names' must not be empty or white space only and have no line break.");

    // Validate mtl_ind
    if (!mtl_ind.empty())
    {
        if (mtl_ind.n_elem != n_mesh)
            throw std::invalid_argument("Input 'mtl_ind' must have one element per face.");

        const arma::uword n_mtl = mtl_ind.max(); // mtl_ind is 1-based; 0 = no material
        if (mtl_names.size() < n_mtl)
            throw std::invalid_argument("'mtl_names' is missing or too short for the given 'mtl_ind'.");
        if (!bsdf.empty() && (bsdf.n_cols != 17 || bsdf.n_rows < n_mtl))
            throw std::invalid_argument("Input 'bsdf' must have 17 columns and one row per material.");

        // "(null)" marks faces without material in the written file (see below); a used material cannot carry it, also
        // not with blanks around it, which obj_read does not read
        for (arma::uword i = 0; i < n_mtl; ++i)
            if (qd_trim_ws(mtl_names[i]) == "(null)" && arma::any(mtl_ind == i + 1))
                throw std::invalid_argument("Material name '(null)' is reserved for faces without material; rename it.");

        // A line break would split the "usemtl" line
        for (size_t i = 0; i < mtl_names.size(); ++i)
            if (mtl_names[i].find_first_of("\r\n") != std::string::npos)
                throw std::invalid_argument("Entry " + std::to_string(i) + ": Names in 'mtl_names' must have no line break.");
    }
    else if (!bsdf.empty())
        throw std::invalid_argument("'bsdf' requires 'mtl_ind' and 'mtl_names'.");

    // Validate CSV material-table inputs (EM/acoustic side)
    const bool want_csv = (!csv_ind.empty() || !csv_names.empty() || !csv_prop.empty());
    if (want_csv)
    {
        if (csv_names.empty())
            throw std::invalid_argument("Writing the material CSV requires a non-empty 'csv_names'.");

        const arma::uword n_csv = (arma::uword)csv_names.size();

        if (!csv_prop.empty())
            for (const auto &kv : csv_prop)
                if ((arma::uword)kv.second.size() != n_csv)
                    throw std::invalid_argument("Column '" + kv.first + "' in 'csv_prop' must have one value per entry in 'csv_names'.");

        if (!csv_ind.empty())
        {
            if (csv_ind.n_elem != n_mesh)
                throw std::invalid_argument("Input 'csv_ind' must have one element per face.");
            if (csv_ind.max() > n_csv) // csv_ind is 1-based; 0 = no material
                throw std::invalid_argument("Input 'csv_ind' references a material outside 'csv_names'.");
        }

        // The names must read back from the .csv, which is written unquoted: obj_read drops the blanks around a
        // name, splits cells at commas and lines at line breaks, and takes a leading '#' as a comment, a '"' as a quote
        std::unordered_set<std::string> seen;
        for (size_t i = 0; i < csv_names.size(); ++i)
        {
            const std::string name = qd_trim_ws(csv_names[i]);
            if (name.empty() || name[0] == '#' || name[0] == '"' || name.find_first_of(",\r\n") != std::string::npos ||
                !seen.insert(name).second)
                throw std::invalid_argument("Entry " + std::to_string(i) + ": Names in 'csv_names' must be unique, not empty and "
                                            "without comma, line break or leading '#' or '\"'.");
        }
    }

    // The file stores csv_ind as the material names of the faces, which obj_read looks up in the .csv: without
    // mtl_ind, the faces get the csv_names as material names; with both, each face's name must read back as its csv_ind
    // (checked below, once the written names are known)
    const bool csv_as_mtl = mtl_ind.empty() && !csv_ind.empty();
    const arma::uvec &mtl_ind_w = csv_as_mtl ? csv_ind : mtl_ind;
    const std::vector<std::string> &mtl_names_w = csv_as_mtl ? csv_names : mtl_names;
    if (csv_as_mtl)
    {
        for (const arma::uword c : csv_ind)
            if (c != 0 && qd_trim_ws(csv_names[c - 1]) == "(null)")
                throw std::invalid_argument("Material name '(null)' is reserved for faces without material; rename it.");
    }

    // Build / reference the indexed geometry
    arma::Mat<dtype> VL_local;
    arma::umat FI_local;
    const arma::Mat<dtype> *pVL = nullptr;
    const arma::umat *pFI = nullptr;

    if (has_mesh)
    {
        qd_mesh2vert_list(mesh, obj_ind.empty() ? arma::uvec(n_mesh, arma::fill::zeros) : obj_ind, VL_local, FI_local, threshold);
        pVL = &VL_local;
        pFI = &FI_local;
    }
    else
    {
        if (face_ind.max() >= vert_list.n_rows)
            throw std::invalid_argument("Input 'face_ind' references a vertex outside 'vert_list'.");
        pVL = &vert_list;
        pFI = &face_ind;
    }

    // Fill optional outputs
    if (vert_list_out != nullptr)
        *vert_list_out = *pVL;
    if (face_ind_out != nullptr)
        *face_ind_out = *pFI;

    // Empty filename: outputs only, write nothing
    if (fn.empty())
        return;

    // File name / paths
    auto ends_with = [](const std::string &s, const std::string &suf)
    { return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0; };

    if (!ends_with(fn, ".obj"))
        throw std::invalid_argument("Input 'fn' must end with '.obj'.");

    std::filesystem::path obj_path(fn);
    std::filesystem::path mtl_path = obj_path;
    mtl_path.replace_extension(".mtl");
    const std::string mtllib_name = mtl_path.filename().string();

    // Per-face accessors
    constexpr arma::uword NO_MTL = std::numeric_limits<arma::uword>::max();

    auto objid = [&](arma::uword f) -> arma::uword
    { return !obj_ind.empty() ? obj_ind.at(f) : (arma::uword)0; };

    auto mtlid = [&](arma::uword f) -> arma::uword
    {
        if (mtl_ind_w.empty())
            return NO_MTL;
        const arma::uword v = mtl_ind_w.at(f);
        return (v == 0) ? NO_MTL : v - 1; // 1-based -> 0-based; 0 = no material
    };

    // Materials actually used (nonzero, sorted, unique)
    std::set<arma::uword> used_mtl;
    if (!mtl_ind_w.empty())
        for (arma::uword f = 0; f < n_mesh; ++f)
            if (const arma::uword m = mtlid(f); m != NO_MTL)
                used_mtl.insert(m); // 0-based material row (no-material faces skipped)
    const bool write_materials = !used_mtl.empty();

    // Resolve the material names written to the .obj / .mtl.
    // 'mtl_names' may contain duplicates: entries sharing a name are merged into a single .mtl entry
    // when their BSDF rows are identical (or when no BSDF is given). Entries sharing a name but
    // carrying different BSDF data are disambiguated with ".001", ".002", ... suffixes.
    std::unordered_map<arma::uword, std::string> mtl_out_name; // used material row -> written name
    std::vector<arma::uword> mtl_write_order;                  // representative rows, ascending

    if (write_materials)
    {
        auto same_bsdf = [&](arma::uword p, arma::uword q) -> bool
        {
            if (bsdf.empty())
                return true; // no BSDF data -> all same-named entries collapse into one
            for (arma::uword c = 0; c < 17; ++c)
                if (bsdf.at(p, c) != bsdf.at(q, c))
                    return false;
            return true;
        };

        // Group the used material rows by name (used_mtl is sorted, so rows stay ascending)
        std::map<std::string, std::vector<arma::uword>> by_name;
        for (const arma::uword id : used_mtl)
            by_name[mtl_names_w[id]].push_back(id);

        // Reserve every base name so generated suffixes cannot collide with an existing name
        std::unordered_set<std::string> taken;
        for (const auto &kv : by_name)
            taken.insert(kv.first);
        for (const auto &name : csv_names) // A suffixed name must not be the name of another row of the .csv
            taken.insert(qd_trim_ws(name));

        for (const auto &kv : by_name)
        {
            const std::string &base = kv.first;

            // Split the group into distinct BSDF variants, in order of first appearance
            std::vector<std::vector<arma::uword>> variants;
            for (const arma::uword id : kv.second)
            {
                bool placed = false;
                for (auto &v : variants)
                    if (same_bsdf(v.front(), id))
                    {
                        v.push_back(id);
                        placed = true;
                        break;
                    }
                if (!placed)
                    variants.push_back(std::vector<arma::uword>{id});
            }

            const bool need_suffix = (variants.size() > 1);
            int ctr = 0;
            for (const auto &v : variants)
            {
                std::string name = base;
                if (need_suffix)
                    do
                    {
                        char buf[16];
                        std::snprintf(buf, sizeof(buf), ".%03d", ++ctr);
                        name = base + buf;
                    } while (taken.find(name) != taken.end());
                taken.insert(name);

                for (const arma::uword id : v)
                    mtl_out_name[id] = name;
                mtl_write_order.push_back(v.front());
            }
        }

        std::sort(mtl_write_order.begin(), mtl_write_order.end()); // keep .mtl in material-row order
    }

    // With mtl_ind and csv_ind, each face's written material name must give its csv_ind when obj_read looks it up
    // in the .csv: the name, else its part before the first dot, else 0 (no material)
    if (!mtl_ind.empty() && !csv_ind.empty())
    {
        std::unordered_map<std::string, arma::uword> csv_row; // trimmed name -> 1-based row
        for (size_t i = 0; i < csv_names.size(); ++i)
            csv_row.emplace(qd_trim_ws(csv_names[i]), (arma::uword)i + 1);
        std::unordered_map<arma::uword, arma::uword> read_back; // used material row -> csv_ind read from its name
        for (const auto &kv : mtl_out_name)
        {
            const std::string name = qd_trim_ws(kv.second);
            auto it = csv_row.find(name);
            if (it == csv_row.end())
                it = csv_row.find(qd_base_material_name(name));
            read_back[kv.first] = it == csv_row.end() ? 0 : it->second;
        }
        for (arma::uword f = 0; f < n_mesh; ++f)
        {
            const arma::uword m = mtlid(f), c = m == NO_MTL ? 0 : read_back.at(m);
            if (c != csv_ind.at(f))
                throw std::invalid_argument("Entry " + std::to_string(f) + ": The material name '" +
                                            (m == NO_MTL ? std::string("(null)") : mtl_out_name.at(m)) +
                                            "' reads back as 'csv_ind' " + std::to_string(c) + " instead of " +
                                            std::to_string(csv_ind.at(f)) + ".");
        }
    }

    // The files hold single precision: a value beyond the range of a float is an error before a file is opened
    qd_num::check_range(pVL->memptr(), pVL->n_elem, has_mesh ? "mesh" : "vert_list");
    qd_num::check_range(bsdf.memptr(), bsdf.n_elem, "bsdf");
    for (const auto &kv : csv_prop)
        qd_num::check_range(kv.second.data(), kv.second.size(), "csv_prop");

    // Numbers as the shortest text that reads back as the same float, independent of the locale; the streams get
    // only strings
    auto fmt = [](dtype v) { return qd_num::format(v); };
    std::string line;

    // Write .obj (per-object self-contained vertex blocks)
    std::ofstream obj(obj_path, std::ios::out | std::ios::trunc);
    if (!obj.is_open())
        throw std::runtime_error("Cannot create file '" + fn + "'.");

    obj << "# Wavefront OBJ file written by quadriga-lib\n";
    if (write_materials)
        obj << "mtllib " << mtllib_name << "\n";

    const arma::Mat<dtype> &VL = *pVL;
    const arma::umat &FI = *pFI;

    // Blocks to write: "blk_bnd" delimits them in "face_order", "blk_obj" names their parent object.
    // Without splitting this is just the object blocks in input order (face_order = identity).
    std::vector<arma::uword> face_order, blk_bnd, blk_obj;

    if (split_loose_parts)
        qd_separate_loose_parts(FI, obj_ind, VL.n_rows, face_order, blk_bnd, blk_obj);
    else
    {
        face_order.resize(n_mesh);
        for (arma::uword i = 0; i < n_mesh; ++i)
            face_order[i] = i;

        blk_bnd.push_back(0);
        for (arma::uword i = 1; i < n_mesh; ++i)
            if (objid(i) != objid(i - 1))
            {
                blk_obj.push_back(objid(i - 1));
                blk_bnd.push_back(i);
            }
        blk_obj.push_back(objid(n_mesh - 1));
        blk_bnd.push_back(n_mesh);
    }
    const size_t n_blk = blk_obj.size();

    // Parts per parent object; only objects that actually split get suffixed names
    std::unordered_map<arma::uword, arma::uword> n_parts, part_ctr;
    if (split_loose_parts)
        for (const arma::uword o : blk_obj)
            ++n_parts[o];

    auto base_name = [&](arma::uword o) -> std::string
    {
        if (!obj_ind.empty())
            return (obj_names)[o];
        if (!obj_names.empty())
            return (obj_names)[0];
        return std::string("object");
    };

    // Reserve every base name so generated suffixes cannot collide with an existing object name
    std::unordered_set<std::string> obj_taken;
    if (split_loose_parts)
        for (const arma::uword o : blk_obj)
            obj_taken.insert(base_name(o));

    arma::uword offset = 0; // cumulative vertices already written (global 1-based base)
    for (size_t blk = 0; blk < n_blk; ++blk)
    {
        const arma::uword bf = blk_bnd[blk], bg = blk_bnd[blk + 1];
        const arma::uword cur_obj = blk_obj[blk];

        // Object header; parts of a split object are suffixed ".001", ".002", ...
        std::string oname = base_name(cur_obj);
        if (split_loose_parts && n_parts[cur_obj] > 1)
        {
            const std::string base = oname;
            arma::uword &ctr = part_ctr[cur_obj];
            do
            {
                char buf[16];
                std::snprintf(buf, sizeof(buf), ".%03d", (int)++ctr);
                oname = base + buf;
            } while (obj_taken.find(oname) != obj_taken.end());
            obj_taken.insert(oname);
        }
        obj << "o " << oname << "\n";

        // Collect this block's vertices in first-use order
        std::unordered_map<arma::uword, arma::uword> remap;
        std::vector<arma::uword> order;
        order.reserve((bg - bf) * 3);
        for (arma::uword ii = bf; ii < bg; ++ii)
            for (arma::uword k = 0; k < 3; ++k)
            {
                const arma::uword gv = FI.at(face_order[ii], k);
                if (remap.find(gv) == remap.end())
                {
                    remap.emplace(gv, (arma::uword)order.size());
                    order.push_back(gv);
                }
            }

        // Vertices
        for (const arma::uword gv : order)
        {
            line = "v ";
            qd_num::append(line, VL.at(gv, 0)), line += ' ', qd_num::append(line, VL.at(gv, 1)), line += ' ';
            qd_num::append(line, VL.at(gv, 2)), line += '\n';
            obj << line;
        }

        // Faces; emit usemtl on material change (reset per object, like the reader)
        // Compared by written name, so merged duplicates do not emit a redundant tag
        // A face without material after one with material gets "usemtl (null)", which the reader maps back to 0
        std::string last_mtl_name;
        bool have_last_mtl = false;
        for (arma::uword ii = bf; ii < bg; ++ii)
        {
            const arma::uword i = face_order[ii];

            if (write_materials)
            {
                if (const arma::uword m = mtlid(i); m != NO_MTL)
                {
                    const std::string &mname = mtl_out_name.at(m);
                    if (!have_last_mtl || mname != last_mtl_name)
                    {
                        obj << "usemtl " << mname << "\n";
                        last_mtl_name = mname;
                        have_last_mtl = true;
                    }
                }
                else if (have_last_mtl)
                {
                    obj << "usemtl (null)\n";
                    have_last_mtl = false;
                }
            }

            const arma::uword a = offset + remap[FI.at(i, 0)] + 1;
            const arma::uword b = offset + remap[FI.at(i, 1)] + 1;
            const arma::uword c = offset + remap[FI.at(i, 2)] + 1;
            line = "f ";
            qd_num::append_int(line, a), line += ' ', qd_num::append_int(line, b), line += ' ', qd_num::append_int(line, c);
            line += '\n';
            obj << line;
        }

        offset += (arma::uword)order.size();
    }
    obj.close();

    // Write .mtl (one newmtl per used material; defaults omitted)
    if (write_materials)
    {
        std::ofstream mtl(mtl_path, std::ios::out | std::ios::trunc);
        if (!mtl.is_open())
            throw std::runtime_error("Cannot create file '" + mtl_path.string() + "'.");

        mtl << "# Wavefront MTL file written by quadriga-lib\n";

        for (const arma::uword id : mtl_write_order)
        {
            mtl << "\nnewmtl " << mtl_out_name.at(id) << "\n";

            if (!bsdf.empty())
            {
                const arma::uword r = id; // id is already the 0-based material row
                const dtype R = bsdf.at(r, 0), G = bsdf.at(r, 1), B = bsdf.at(r, 2);
                const dtype d = bsdf.at(r, 3), Pr = bsdf.at(r, 4), Pm = bsdf.at(r, 5);
                const dtype Ni = bsdf.at(r, 6), Ks = bsdf.at(r, 7);
                const dtype Re = bsdf.at(r, 8), Ge = bsdf.at(r, 9), Be = bsdf.at(r, 10);
                const dtype Ps = bsdf.at(r, 11), Pc = bsdf.at(r, 12), Pcr = bsdf.at(r, 13);
                const dtype an = bsdf.at(r, 14), anr = bsdf.at(r, 15), Tf = bsdf.at(r, 16);

                if (R != (dtype)0.8 || G != (dtype)0.8 || B != (dtype)0.8) // base color
                    mtl << "Kd " << fmt(R) << " " << fmt(G) << " " << fmt(B) << "\n";
                if (d != (dtype)1.0) // dissolve (opacity)
                    mtl << "d " << fmt(d) << "\n";
                if (Pr != (dtype)0.5) // roughness (Pr, never Ns)
                    mtl << "Pr " << fmt(Pr) << "\n";
                if (Pm != (dtype)0.0) // metallic (Pm, never Ka)
                    mtl << "Pm " << fmt(Pm) << "\n";
                if (Ni != (dtype)1.45) // index of refraction
                    mtl << "Ni " << fmt(Ni) << "\n";
                if (Ks != (dtype)0.5) // specular (3 comps for Blender; reader reads first)
                    mtl << "Ks " << fmt(Ks) << " " << fmt(Ks) << " " << fmt(Ks) << "\n";
                if (Re != (dtype)0.0 || Ge != (dtype)0.0 || Be != (dtype)0.0) // emission
                    mtl << "Ke " << fmt(Re) << " " << fmt(Ge) << " " << fmt(Be) << "\n";
                if (Ps != (dtype)0.0)
                    mtl << "Ps " << fmt(Ps) << "\n";
                if (Pc != (dtype)0.0)
                    mtl << "Pc " << fmt(Pc) << "\n";
                if (Pcr != (dtype)0.0)
                    mtl << "Pcr " << fmt(Pcr) << "\n";
                if (an != (dtype)0.0)
                    mtl << "aniso " << fmt(an) << "\n";
                if (anr != (dtype)0.0)
                    mtl << "anisor " << fmt(anr) << "\n";
                if (Tf != (dtype)0.0) // transmission (3 comps; reader reads first)
                    mtl << "Tf " << fmt(Tf) << " " << fmt(Tf) << " " << fmt(Tf) << "\n";
            }
            // No bsdf -> all properties default (reader fills gray 0.8 etc.)
        }
        mtl.close();
    }

    // Write the EM/acoustic material table to a companion .csv
    if (want_csv)
    {
        static const std::vector<std::string> kOrder = {
            "a", "b", "c", "d", "e", "f", "g", "h", "thk",
            "att", "attB", "alpha", "alphaB", "fRef", "m",
            "resF", "resQ", "resS", "coiF", "coiQ", "tf", "tfB", "tfP", "tfF", "tfQ", "side"};

        auto default_for = [](const std::string &col) -> dtype
        {
            if (col == "a" || col == "e" || col == "fRef")
                return (dtype)1.0;
            if (col == "side") // the panel size a mass-law material takes where the column is absent
                return (dtype)3.29;
            return (dtype)0.0;
        };

        const arma::uword n_csv = (arma::uword)csv_names.size();

        // Output columns: canonical order first (present, or all if csv_write_defaults), then extra csv_prop columns
        std::vector<std::string> columns;
        std::unordered_set<std::string> emitted;
        for (const std::string &col : kOrder)
        {
            const bool present = (!csv_prop.empty() && csv_prop.count(col) != 0);
            if (present || csv_write_defaults)
            {
                columns.push_back(col);
                emitted.insert(col);
            }
        }
        if (!csv_prop.empty())
        {
            std::set<std::string> extra; // sorted -> deterministic
            for (const auto &kv : csv_prop)
                if (emitted.find(kv.first) == emitted.end())
                    extra.insert(kv.first);
            for (const std::string &col : extra)
                columns.push_back(col);
        }

        std::filesystem::path csv_path = obj_path;
        csv_path.replace_extension(".csv");

        std::ofstream csv(csv_path, std::ios::out | std::ios::trunc);
        if (!csv.is_open())
            throw std::runtime_error("Cannot create file '" + csv_path.string() + "'.");

        csv << "name";
        for (const std::string &col : columns)
            csv << "," << col;
        csv << "\n";

        for (arma::uword r = 0; r < n_csv; ++r)
        {
            csv << (csv_names)[r];
            for (const std::string &col : columns)
            {
                dtype val = default_for(col);
                if (!csv_prop.empty())
                    if (auto it = csv_prop.find(col); it != csv_prop.end())
                        val = it->second[r];
                csv << "," << fmt(val);
            }
            csv << "\n";
        }
        csv.close();
    }
}

template void quadriga_lib::obj_write(const std::string &fn,
                                      const flag_list &flags,
                                      const arma::Mat<float> &mesh,
                                      const arma::uvec &obj_ind,
                                      const arma::uvec &mtl_ind,
                                      const std::vector<std::string> &obj_names,
                                      const std::vector<std::string> &mtl_names,
                                      const arma::Mat<float> &vert_list,
                                      const arma::umat &face_ind,
                                      const arma::Mat<float> &bsdf,
                                      double threshold,
                                      const arma::uvec &csv_ind,
                                      const std::vector<std::string> &csv_names,
                                      const std::unordered_map<std::string, std::vector<float>> &csv_prop,
                                      arma::Mat<float> *vert_list_out,
                                      arma::umat *face_ind_out);

template void quadriga_lib::obj_write(const std::string &fn,
                                      const flag_list &flags,
                                      const arma::Mat<double> &mesh,
                                      const arma::uvec &obj_ind,
                                      const arma::uvec &mtl_ind,
                                      const std::vector<std::string> &obj_names,
                                      const std::vector<std::string> &mtl_names,
                                      const arma::Mat<double> &vert_list,
                                      const arma::umat &face_ind,
                                      const arma::Mat<double> &bsdf,
                                      double threshold,
                                      const arma::uvec &csv_ind,
                                      const std::vector<std::string> &csv_names,
                                      const std::unordered_map<std::string, std::vector<double>> &csv_prop,
                                      arma::Mat<double> *vert_list_out,
                                      arma::umat *face_ind_out);
