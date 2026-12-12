// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_layout.hpp"
#include "qd_helpers_channel.hpp"
#include "qd_helpers_gbsm.hpp"
#include "qd_helpers_layout.hpp"
#include "qd_helpers_shared.hpp"
#include "quadriga_sos.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# layout_links
State of the propagation links of one realization of a layout

- Written by [[init_link_states]], read by the later stages; one entry per propagation link (one site, one terminal, one
  segment)
- Holds the discrete state of the links (LOS and indoor state, scenario, seeds), from which the later stages regenerate
  the large-scale parameters, phases and rays; not stored in the CSV files

## Attributes:<br>
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `arma::u32_vec i_tx`, `i_rx`, `i_segment` | `[n_link]` | Site, terminal and segment of each link, 0-based |
| `arma::u32_vec image` | `[n_link]` | Wrap image of the site, the nearest image of the lattice: 0 = the real site, 1-6 and the rings as in [[init_link_states]] |
| `arma::u32_vec i_conf` | `[n_link]` | Index into `conf_names`, 0-based, from the `scenario` value, LOS and indoor state |
| `std::vector<std::string> conf_names` | `[n_conf]` | Resolved conf names |
| `arma::u32_vec los` | `[n_link]` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `arma::s32_vec indoor` | `[n_link]` | Indoor state at the start of the segment, as in [[layout_nodes]] |
| `arma::u32_vec floor_id` | `[n_link]` | Floor - 1 of the Rx node (0 = ground floor and outdoors), as `floor_id` of [[gbsm_draw]], of the drawn state |
| `arma::vec d2d_in` | `[n_link]` | Indoor 2D distance in [m] of the drawn state |
| `arma::mat o2i_rnd` | `[n_terminal, 4]` | Random inputs of [[o2i_loss]] |
| `arma::u32_vec o2i_model` | `[n_terminal]` | Building O2I model, 0-based index into the list of the family; for every terminal of a family with O2I, also outdoors |
| `arma::s64_vec gbsm_seed` | `[n_link]` | Seed of the random phases; equal for one site, image and conf |
| `arma::sword seed` | scalar | Master seed, the base of the random values of all stages; -1 = not set |
| `std::string method`, `sos_preset` | | Method and sum-of-sinusoids (SOS) preset as used; an empty `method` means not filled |
| `double anchor_freq` | scalar | Anchor frequency of the multi-frequency model in [Hz], default 2e9 |
| `bool polvar` | scalar | Polarization power variability, default false |
| `bool sns` | scalar | Visibility regions at the Tx arrays (TR 38.901 clause 7.6.14.1.3), flag `"sns"` of [[init_link_states]], default false |
| `bool nearfield` | scalar | Curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13), flag `"nearfield"` of [[init_link_states]], default false |
| `double bandwidth` | scalar | Bandwidth in [Hz] for the rays per cluster of the `_LB` methods, default 0 (only the array size counts) |
| `arma::uword n_ray_max` | scalar | Upper limit of the rays per cluster of the `_LB` methods, default 100 |
| `arma::vec blockage` | `[8]` or empty | Blockers of blockage model A, input `blockage` of [[init_link_states]] (NaN = family value); empty = none |
| `bool selfblock` | scalar | Self-blocking region of each terminal, flag `"selfblock"` of [[init_link_states]], default false |
| `std::vector<std::string> conf_files` | `[n_conf]` | Resolved paths of the conf files; empty = not resolved |
| `unsigned long long layout_hash` | scalar | Hash of the layout members that determine the links (see Notes) |

## Member functions:<br>
| Function | Description |
| -------- | ----------- |
| `.n_link()` | Number of links |
| `.empty()` | `true` if there are no links |
| `.reset()` | Empties all members and restores the defaults |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message; checks the sizes, the indices into `conf_names` and the ranges |

## Notes:
- **Layout hash**: covers the positions, names, sectors, frequencies, site seeds, `scenario` values, the O2I columns,
  clutter, scenario overrides, wrap vectors and whether a site moves. The later stages throw when it no longer matches
  the layout; `layout.links.reset()` discards the links. Orientations, antennas and `pairing` may change without new
  links
- **Forced states**: editing `los` or `indoor` before [[generate_rays]] forces that state; the conf and its seed follow
  from it. `floor_id` and `d2d_in` stay those of the drawn state; the later stages derive the values of the forced state
  from `indoor`
- **Restoring**: the links hold the master seed they were drawn with, so a copy of `layout.links` can be restored after
  another realization

## See also:
- [[layout]] (holds the links as `links`)
- [[init_link_states]] (draws the links)
- [[o2i_loss]] (uses `o2i_rnd`)
MD!*/

arma::uword quadriga_lib::layout_links::n_link() const { return i_tx.n_elem; }

bool quadriga_lib::layout_links::empty() const { return i_tx.n_elem == 0; }

void quadriga_lib::layout_links::reset() { *this = layout_links(); }

std::string quadriga_lib::layout_links::is_valid() const
{
    const arma::uword n = i_tx.n_elem;
    if (i_rx.n_elem != n || i_segment.n_elem != n || image.n_elem != n || i_conf.n_elem != n || los.n_elem != n ||
        indoor.n_elem != n || floor_id.n_elem != n || d2d_in.n_elem != n || gbsm_seed.n_elem != n)
        return "The members 'i_tx', 'i_rx', 'i_segment', 'image', 'i_conf', 'los', 'indoor', 'floor_id', 'd2d_in' and 'gbsm_seed' must have one entry per link.";
    for (arma::uword i = 0; i < n; ++i)
    {
        if (i_conf[i] >= conf_names.size())
            return "Member 'i_conf' has an index outside 'conf_names'.";
        if (los[i] > 1)
            return "Member 'los' must be 0 or 1.";
        if (indoor[i] < -1 || indoor[i] > 3)
            return "Member 'indoor' must be -1, 0, 1, 2 or 3.";
        if (std::isinf(d2d_in[i]) || d2d_in[i] < 0.0)
            return "Member 'd2d_in' must be NaN or >= 0.";
    }
    if (!conf_files.empty() && conf_files.size() != conf_names.size())
        return "Member 'conf_files' must be empty or have one entry per conf name.";
    if ((!o2i_rnd.is_empty() && o2i_rnd.n_cols != 4) || o2i_rnd.n_rows != o2i_model.n_elem)
        return "Member 'o2i_rnd' must have 4 columns and one row per entry of 'o2i_model'.";
    if (seed < -1)
        return "Member 'seed' must be >= -1.";
    if (!(anchor_freq > 0.0) || !std::isfinite(anchor_freq))
        return "Member 'anchor_freq' must be positive and finite.";
    if (!(bandwidth >= 0.0) || !std::isfinite(bandwidth))
        return "Member 'bandwidth' must be finite and >= 0.";
    if (n_ray_max < 1 || n_ray_max > 1000)
        return "Member 'n_ray_max' must be from 1 to 1000.";
    if (!blockage.is_empty() && blockage.n_elem != 8)
        return "Member 'blockage' must be empty or have 8 entries.";
    if (const std::string msg = qd_layout::blockage_check(blockage); !msg.empty())
        return "Member 'blockage': " + msg + ".";
    return "";
}

// ---- Pipeline helpers of stage 1 and of stages 2 and 3 ----

// A scenario family of the table in qd_helpers_layout.hpp
using qd_family = qd_layout::family;

static const std::string qd_v19 = "3GPP_38.901_v19_"; // Prefix of the shipped TR 38.901 conf files

// The sites of the Tx side and the terminals of the Rx side: index of each node, the nodes of each
struct qd_sides
{
    std::vector<size_t> site_of_tx, term_of_rx;
    size_t n_site = 0, n_term = 0;
    std::vector<std::vector<arma::uword>> site_nodes, term_nodes;
};

// The sites and terminals of a layout
static qd_sides qd_make_sides(const quadriga_lib::layout &L)
{
    qd_sides S;
    S.site_of_tx = qd_layout::site_of_node(L.tx, &S.n_site);
    S.term_of_rx = qd_layout::site_of_node(L.rx, &S.n_term);
    S.site_nodes.resize(S.n_site), S.term_nodes.resize(S.n_term);
    for (size_t i = 0; i < S.site_of_tx.size(); ++i)
        S.site_nodes[S.site_of_tx[i]].push_back((arma::uword)i);
    for (size_t i = 0; i < S.term_of_rx.size(); ++i)
        S.term_nodes[S.term_of_rx[i]].push_back((arma::uword)i);
    return S;
}

// Rx rows at which the segments of terminal t start (indices into the rows of the Rx side): the first row and each row
// whose scenario or indoor state differs from the row before it, on the first node of the terminal
static std::vector<arma::uword> qd_segment_starts(const quadriga_lib::layout &L, const qd_sides &S, size_t t)
{
    const arma::uword i = S.term_nodes[t][0], r0 = L.rx.offset[i], n = L.rx.n_row(i);
    std::vector<arma::uword> v = {r0};
    for (arma::uword r = r0 + 1; r < r0 + n; ++r)
        if ((!L.rx.scenario.empty() && L.rx.scenario[r] != L.rx.scenario[r - 1]) || (!L.rx.indoor.is_empty() && L.rx.indoor[r] != L.rx.indoor[r - 1]))
            v.push_back(r);
    return v;
}

// Moving site: more than one row or a speed (dual mobility of the GBSM functions); all nodes of a site have equal motion
static bool qd_site_moves(const quadriga_lib::layout_nodes &N, arma::uword i_node)
{
    const arma::uword first = N.offset[i_node], n = N.n_row(i_node);
    if (n > 1)
        return true;
    return !N.speed.is_empty() && N.speed[first] != 0.0;
}

// Time of row r of node i as sample_track gives it: its 'time', else the arc length over the speed from the first row
// (a point drop: 0); false for a track with neither
static bool qd_row_time(const quadriga_lib::layout_nodes &N, arma::uword i, arma::uword r, double &t)
{
    const arma::uword first = N.offset[i], n = N.n_row(i);
    if (!N.time.is_empty() && !std::isnan(N.time[first]))
        return t = N.time[r], true;
    bool timed = n == 1;
    for (arma::uword k = first; k < first + n && !N.speed.is_empty(); ++k)
        timed = timed || N.speed[k] != 0.0;
    t = 0.0;
    for (arma::uword k = first; k < r; ++k)
    {
        const double len = arma::norm(N.pos.col(k + 1) - N.pos.col(k)), v = N.speed.is_empty() ? 0.0 : N.speed[k];
        t += (len > 0.0 && v > 0.0) ? len / v : 0.0;
    }
    return timed;
}

// Times of all rows of node i in one pass, as qd_row_time gives them; all 0 for a track with neither 'time' nor 'speed'
static arma::vec qd_row_times(const quadriga_lib::layout_nodes &N, arma::uword i)
{
    const arma::uword first = N.offset[i], n = N.n_row(i);
    arma::vec t(n, arma::fill::zeros);
    double t0 = 0.0;
    if (!qd_row_time(N, i, first, t0)) // untimed
        return t;
    if (!N.time.is_empty() && !std::isnan(N.time[first]))
        return arma::vec(N.time.subvec(first, first + n - 1));
    for (arma::uword k = 1; k < n; ++k)
    {
        const double len = arma::norm(N.pos.col(first + k) - N.pos.col(first + k - 1)), v = N.speed.is_empty() ? 0.0 : N.speed[first + k - 1];
        t[k] = t[k - 1] + ((len > 0.0 && v > 0.0) ? len / v : 0.0);
    }
    return t;
}

// Position of Tx node i_tx paired with Rx row r of node i_rx (the start of a segment), without the wrap image: a static
// node its row; a moving one sampled at the time of the row if both nodes have times, else (the pairing of snapshots
// without times) the Tx row with the index of r in its node, the last one for a shorter Tx track; [3]
static arma::vec qd_tx_at(const quadriga_lib::layout &L, arma::uword i_tx, arma::uword i_rx, arma::uword r)
{
    const arma::uword ft = L.tx.offset[i_tx], nt = L.tx.n_row(i_tx);
    if (!qd_site_moves(L.tx, i_tx))
        return L.tx.pos.col(ft);
    double t = 0.0, t_tx = 0.0;
    if (qd_row_time(L.rx, i_rx, r, t) && qd_row_time(L.tx, i_tx, ft, t_tx))
    {
        arma::mat p, o;
        quadriga_lib::sample_track(L.tx, i_tx, arma::vec{t}, p, o);
        return p.col(0);
    }
    return L.tx.pos.col(ft + std::min(r - L.rx.offset[i_rx], nt - 1));
}

// A scenario name resolved: a family (states drawn), a conf of the family table (states fixed), or a user conf
struct qd_scen
{
    const qd_family *fam = nullptr; // Family; nullptr for a user conf
    std::string name;               // The name in the layout
    int los = -1, building = -1;    // Fixed by an exact name, -1 = drawn
    std::string exact() const       // The conf of an exact name
    {
        if (los < 0)
            return "";
        return building ? (los ? fam->los_o2i_conf : fam->nlos_o2i_conf) : (los ? fam->los_conf : fam->nlos_conf);
    }
    bool has_o2i() const { return fam != nullptr && fam->d2d_in_max > 0.0; }
};

// A family, or a conf name of the family table (with or without the prefix of the shipped files), else a user conf. A
// conf that several families list (InH_LOS, InF_LOS) belongs to 'prefer' if that lists it, else to the first
static qd_scen qd_resolve(const std::string &name, const qd_family *prefer)
{
    qd_scen s;
    s.name = name;
    if ((s.fam = qd_layout::find_family(name)) != nullptr)
        return s;
    const std::string n = name.compare(0, qd_v19.size(), qd_v19) == 0 ? name.substr(qd_v19.size()) : name;
    auto lists = [&](const qd_family &f)
    {
        const std::string *c[4] = {&f.los_conf, &f.nlos_conf, &f.los_o2i_conf, &f.nlos_o2i_conf};
        for (int k = 0; k < 4; ++k)
            if (!c[k]->empty() && *c[k] == n)
            {
                s.fam = &f, s.los = (k % 2 == 0) ? 1 : 0, s.building = k / 2;
                return true;
            }
        return false;
    };
    if (prefer != nullptr && lists(*prefer))
        return s;
    for (const qd_family &f : qd_layout::families())
        if (lists(f))
            return s;
    s.fam = nullptr;
    return s;
}

// The conf of a link: a user conf, the conf of an exact name, or from the family with the LOS and indoor state
static std::string qd_conf_of(const qd_scen &s, unsigned los, int indoor)
{
    if (s.fam == nullptr)
        return s.name;
    if (s.los >= 0)
        return s.exact();
    const bool building = (indoor == 1 || indoor == 3) && s.has_o2i();
    return building ? (los ? s.fam->los_o2i_conf : s.fam->nlos_o2i_conf) : (los ? s.fam->los_conf : s.fam->nlos_conf);
}

// The resolved scenario of the link of site s and terminal t at the Rx row r_seg: the value of the terminal, else that
// of the site ("" = none); an exact name prefers the family of the site's scenario. Cached by name and family
struct qd_scenarios
{
    std::map<std::pair<std::string, const qd_family *>, qd_scen> cache;
    const qd_scen &get(const std::string &name, const qd_family *prefer)
    {
        auto it = cache.find({name, prefer});
        if (it == cache.end())
            it = cache.emplace(std::make_pair(name, prefer), qd_resolve(name, prefer)).first;
        return it->second;
    }
    const qd_scen &of(const quadriga_lib::layout &L, const qd_sides &S, size_t s, arma::uword r_seg, bool *from_rx = nullptr)
    {
        static const std::string none;
        const std::string &tx = L.tx.scenario.empty() ? none : L.tx.scenario[L.tx.offset[S.site_nodes[s][0]]];
        const std::string &rx = L.rx.scenario.empty() ? none : L.rx.scenario[r_seg];
        if (from_rx != nullptr)
            *from_rx = !rx.empty();
        const qd_family *site_family = tx.empty() ? nullptr : get(tx, nullptr).fam;
        return get(rx.empty() ? tx : rx, site_family);
    }
};

// The base seed of the streams of a site: its seed, else the master seed
static arma::sword qd_site_base(const quadriga_lib::layout_nodes &tx, arma::uword i_node, arma::sword master)
{
    return (!tx.seed.is_empty() && tx.seed[i_node] != -1) ? (arma::sword)tx.seed[i_node] : master;
}

// The O2I family of each terminal: the family of the first of its links (in site order) whose scenario is a family
// with O2I; nullptr = none. All links of a terminal share its O2I state (TR 38.901 clause 7.6.3.3)
static std::vector<const qd_family *> qd_term_families(const std::vector<qd_scen> &scen, const arma::u32_vec &i_rx, size_t n_term)
{
    std::vector<const qd_family *> F(n_term, nullptr);
    for (arma::uword l = 0; l < i_rx.n_elem; ++l)
        if (F[i_rx[l]] == nullptr && scen[l].has_o2i())
            F[i_rx[l]] = scen[l].fam;
    return F;
}

// The family of each terminal for blockage model A: that of its first link (in site order); nullptr = a user conf.
// All sites share the blockers of a terminal (TR 38.901 Table 7.6.3.4-1), so one family gives their values
static std::vector<const qd_family *> qd_blk_families(const std::vector<qd_scen> &scen, const arma::u32_vec &i_rx, size_t n_term)
{
    std::vector<const qd_family *> F(n_term, nullptr);
    std::vector<char> set(n_term, 0);
    for (arma::uword l = 0; l < i_rx.n_elem; ++l)
        if (!set[i_rx[l]])
            F[i_rx[l]] = scen[l].fam, set[i_rx[l]] = 1;
    return F;
}

// Maximum indoor distance of a building state of a family (SMa: residential 3, commercial 1)
static double qd_d2d_in_max(const qd_family &f, int indoor) { return indoor == 1 ? f.d2d_in_max_commercial : f.d2d_in_max; }

// Floor of a building UT at Rx row r: the floor column, else from the height (0 above floor 1000)
static int qd_floor(const quadriga_lib::layout_nodes &rx, arma::uword r)
{
    const int fl = rx.floor.is_empty() ? -1 : rx.floor[r];
    return fl >= 1 ? fl : qd_layout::floor_from_z(rx.pos(2, r));
}

// Floor index and indoor 2D distance of a link in the indoor state 'io' of a terminal of family f (nullptr = no O2I):
// building UTs on their floor at the distance of the columns c1, c2 of the O2I inputs, as o2i_loss gives it; others on
// floor 0 at 0 m. Used for the drawn states in stage 1 and for edited states in stages 2 and 3; 'term' names the terminal
static void qd_o2i_geometry(const qd_family *f, int io, double c1, double c2, int floor, arma::u32 &floor_id, double &d2d_in, const std::string &term)
{
    const bool building = f != nullptr && (io == 1 || io == 3);
    if (building && floor < 1)
        throw std::invalid_argument("Terminal '" + term + "': in a building, its height gives a floor above 1000; set its 'floor'.");
    floor_id = building ? (arma::u32)(floor - 1) : 0;
    d2d_in = building ? qd_layout::d2d_in_of(c1, c2, qd_d2d_in_max(*f, io)) : 0.0;
}

// Byte-wise 64-bit FNV-1a
struct qd_fnv
{
    unsigned long long h = 14695981039346656037ULL;
    void bytes(const void *p, size_t n)
    {
        const unsigned char *c = (const unsigned char *)p;
        for (size_t i = 0; i < n; ++i)
            h = (h ^ c[i]) * 1099511628211ULL;
    }
    void u64(unsigned long long v) { bytes(&v, sizeof(v)); }
    void dbl(double v)
    {
        if (v == 0.0)
            v = 0.0; // -0 and 0 are equal
        if (std::isnan(v))
            v = std::numeric_limits<double>::quiet_NaN();
        bytes(&v, sizeof(v));
    }
    void str(const std::string &s) { u64(s.size()), bytes(s.data(), s.size()); }
};

// Hash of the members of a layout that determine its links; empty optional members hash as their default values. The
// layout seed is not part of it: the links hold the master seed they were drawn with, so a stored copy of the links
// stays usable after another realization
static unsigned long long qd_links_hash(const quadriga_lib::layout &L)
{
    qd_fnv H;
    H.u64(L.center_freq.n_elem);
    for (double f : L.center_freq)
        H.dbl(f);
    H.u64(L.wrap.n_elem ? L.wrap.n_rows : 0), H.u64(L.wrap.n_elem ? L.wrap.n_cols : 0); // An empty wrap of any shape is none
    for (double w : L.wrap)
        H.dbl(w);
    for (const quadriga_lib::layout_nodes *N : {&L.tx, &L.rx})
    {
        const arma::uword nn = N->n_node(), nr = N->pos.n_cols;
        H.u64(nn), H.u64(nr);
        for (arma::uword i = 0; i < nn; ++i)
        {
            H.str(N->name[i]), H.u64(N->sector[i]), H.u64(N->offset[i]);
            H.u64(N->seed.is_empty() ? (unsigned long long)-1 : (unsigned long long)N->seed[i]);
            for (arma::uword k = 0; k < 3; ++k)
                H.dbl(N->clutter.is_empty() ? arma::datum::nan : N->clutter(k, i));
            if (N == &L.tx)
                H.u64(qd_site_moves(*N, i) ? 1 : 0);
        }
        for (arma::uword r = 0; r < nr; ++r)
        {
            H.dbl(N->pos(0, r)), H.dbl(N->pos(1, r)), H.dbl(N->pos(2, r));
            H.str(N->scenario.empty() ? std::string() : N->scenario[r]);
            H.u64(N->indoor.is_empty() ? (unsigned long long)-1 : (unsigned long long)N->indoor[r]);
            H.u64(N->floor.is_empty() ? (unsigned long long)-1 : (unsigned long long)N->floor[r]);
            H.dbl(N->d2d_in.is_empty() ? arma::datum::nan : N->d2d_in[r]);
        }
        std::vector<std::string> keys;
        for (const auto &kv : N->scenpar_override)
            keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        for (const std::string &k : keys)
        {
            H.str(k);
            for (double v : N->scenpar_override.at(k))
                H.dbl(v);
        }
    }
    return H.h;
}

// Throws unless 'method' is one of the methods of the channel pipeline
static void qd_check_method(const std::string &method)
{
    qd_gbsm_method(method);
}

// ---- Stage 1: link states ----

namespace
{
    // Weights of the building models of a family, with the share of the low-loss model if given (families with "low"
    // and "high"; the others have one building model)
    arma::vec qd_o2i_weights(const qd_family &f, const arma::vec &o2i_low)
    {
        arma::vec w(f.o2i_weights);
        if (!o2i_low.is_empty() && f.o2i_models.size() == 2 && f.o2i_models[0] == "low" && f.o2i_models[1] == "high")
            w = {o2i_low[0], 1.0 - o2i_low[0]};
        return w;
    }
} // namespace

// The tuple 'anchor' of init_link_states, [anchor_freq, bandwidth, n_ray_max], NaN or missing = default
static void qd_anchor(const arma::vec &a, double &anchor_freq, double &bandwidth, arma::uword &n_ray_max)
{
    if (a.n_elem > 3)
        throw std::invalid_argument("Input 'anchor' must have at most 3 entries.");
    if (a.n_elem > 0 && !std::isnan(a[0]))
        anchor_freq = a[0];
    if (a.n_elem > 1 && !std::isnan(a[1]))
        bandwidth = a[1];
    if (a.n_elem > 2 && !std::isnan(a[2]))
    {
        if (!(a[2] >= 1.0 && a[2] <= 1000.0 && a[2] == std::floor(a[2])))
            throw std::invalid_argument("Input 'anchor': entry 'n_ray_max' must be an integer from 1 to 1000.");
        n_ray_max = (arma::uword)a[2];
    }
}

// Stage 1 into 'K' without changing the layout; get_channels_layout draws local links with it
static void qd_init_links(const quadriga_lib::layout &L, const std::string &method, const arma::vec &o2i_low, bool polvar, bool sns,
                          bool nearfield, double anchor_freq, double bandwidth, arma::uword n_ray_max, const arma::vec &blockage, bool blockers, bool selfblock,
                          const std::string &sos_preset, arma::sword seed, const std::vector<std::string> &config_dirs, quadriga_lib::layout_links &K)
{
    // Arguments
    qd_check_method(method);
    if (const std::string msg = qd_layout::blockage_check(blockage); !msg.empty())
        throw std::invalid_argument("Input 'blockage' " + (msg.compare(0, 4, "must") == 0 ? msg : "is not valid: " + msg) + ".");
    if (o2i_low.n_elem > 1 || (o2i_low.n_elem == 1 && !(o2i_low[0] >= 0.0 && o2i_low[0] <= 1.0)))
        throw std::invalid_argument("Input 'o2i_low' must be empty or one value in [0, 1].");
    if (polvar && method == "quadriga")
        throw std::invalid_argument("Flag 'polvar' applies to the TR methods only.");
    if (!(anchor_freq > 0.0) || !std::isfinite(anchor_freq))
        throw std::invalid_argument("Input 'anchor': entry 'anchor_freq' must be positive and finite.");
    if (!(bandwidth >= 0.0) || !std::isfinite(bandwidth))
        throw std::invalid_argument("Input 'anchor': entry 'bandwidth' must be finite and >= 0.");
    if (bandwidth > 0.0 && !qd_gbsm_method(method).lb)
        throw std::invalid_argument("Input 'anchor': entry 'bandwidth' applies to the methods '38.901_LB' and '38.901_MF_LB' only.");
    if (n_ray_max < 1 || n_ray_max > 1000)
        throw std::invalid_argument("Input 'anchor': entry 'n_ray_max' must be an integer from 1 to 1000.");
    if (n_ray_max != 100 && !qd_gbsm_method(method).lb)
        throw std::invalid_argument("Input 'anchor': entry 'n_ray_max' applies to the methods '38.901_LB' and '38.901_MF_LB' only.");
    const std::string preset = !sos_preset.empty() ? sos_preset : (method == "quadriga" ? "Comb256" : "Exp256");
    try
    {
        quadriga_lib::sos_preset<double>(preset);
    }
    catch (const std::exception &)
    {
        throw std::invalid_argument("Input 'sos_preset' is not a known preset ('" + preset + "').");
    }
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= -1.");

    // The layout; its old links are replaced, so their state does not matter
    std::string msg = L.is_valid();
    if (msg.compare(0, 7, "links: ") == 0)
    {
        quadriga_lib::layout C = L;
        C.links.reset();
        msg = C.is_valid();
    }
    if (!msg.empty())
        throw std::invalid_argument("Input 'layout' is not valid: " + msg);
    if (L.center_freq.is_empty())
        throw std::invalid_argument("Member 'center_freq' of 'layout' must not be empty; set the simulation frequencies.");

    // Master seed
    arma::sword master = seed != -1 ? seed : L.seed;
    if (master == -1)
    {
        std::random_device rd;
        master = (arma::sword)((((unsigned long long)rd() << 32) ^ (unsigned long long)rd()) & 0x7FFFFFFFFFFFFFFFULL);
    }

    const qd_sides S = qd_make_sides(L);

    // Segments of the tracks: a change of scenario or indoor state starts one
    std::vector<std::vector<arma::uword>> seg(S.n_term);
    for (size_t t = 0; t < S.n_term; ++t)
        seg[t] = qd_segment_starts(L, S, t);

    // Pairs farther apart than 1e-4 m at the first row, terminal-major, then site, then segment; the nearest wrap image
    // at the first row, kept for all segments; distances to the site at the time of each segment start
    std::vector<arma::uword> l_tx, l_rx, l_img, l_row, l_seg;
    std::vector<double> l_d2d;
    for (size_t t = 0; t < S.n_term; ++t)
        for (size_t s = 0; s < S.n_site; ++s)
        {
            arma::uword best = 0;
            std::array<double, 2> o = {0.0, 0.0};
            for (arma::uword k = 0; k < seg[t].size(); ++k)
            {
                const arma::uword rr = seg[t][k];
                const arma::vec p = qd_tx_at(L, S.site_nodes[s][0], S.term_nodes[t][0], rr); // a moving site at the time of the row
                const double dx = L.rx.pos(0, rr) - p[0], dy = L.rx.pos(1, rr) - p[1], dz = L.rx.pos(2, rr) - p[2];
                if (k == 0)
                    best = qd_wrap_nearest(L.wrap, dx, dy), o = qd_wrap_offset(L.wrap, best);
                const double d = std::hypot(dx - o[0], dy - o[1]);
                if (std::sqrt(d * d + dz * dz) <= 1.0e-4)
                {
                    if (k == 0)
                        break;
                    throw std::invalid_argument("Terminal '" + L.rx.name[S.term_nodes[t][0]] + "': a later segment starts at the position of site '" +
                                                L.tx.name[S.site_nodes[s][0]] + "'; a segment start needs a LOS path of non-zero length.");
                }
                l_tx.push_back(s), l_rx.push_back(t), l_img.push_back(best), l_d2d.push_back(d), l_row.push_back(rr), l_seg.push_back(k);
            }
        }
    const arma::uword n_link = (arma::uword)l_tx.size();

    // Scenarios of the links
    qd_scenarios SC;
    std::vector<qd_scen> scen(n_link);
    std::vector<char> scen_from_rx(n_link, 0);
    for (arma::uword l = 0; l < n_link; ++l)
    {
        bool from_rx = false;
        scen[l] = SC.of(L, S, l_tx[l], l_row[l], &from_rx);
        scen_from_rx[l] = from_rx;
        if (scen[l].name.empty())
            throw std::invalid_argument("No scenario for site '" + L.tx.name[S.site_nodes[l_tx[l]][0]] + "' and terminal '" +
                                        L.rx.name[S.term_nodes[l_rx[l]][0]] + "': set 'scenario' on the Tx or the Rx side.");
    }

    // Conf names: all confs of each family in use, user confs; resolved to files
    std::vector<std::string> conf_names;
    std::vector<char> is_user;
    auto add_conf = [&](const std::string &c, bool user)
    {
        if (!c.empty() && std::find(conf_names.begin(), conf_names.end(), c) == conf_names.end())
            conf_names.push_back(c), is_user.push_back(user);
    };
    for (const qd_scen &s : scen)
        if (s.fam == nullptr)
            add_conf(s.name, true);
        else
            for (const std::string *c : {&s.fam->los_conf, &s.fam->nlos_conf, &s.fam->los_o2i_conf, &s.fam->nlos_o2i_conf})
                add_conf(*c, false);

    // The lookup of conf_file_read (qd_conf_lookup)
    const std::string shipped_dir = qd_conf_shipped_dir();
    std::vector<std::string> conf_files(conf_names.size());
    for (size_t c = 0; c < conf_names.size(); ++c)
    {
        const std::string stem = is_user[c] ? conf_names[c] : qd_v19 + conf_names[c];
        conf_files[c] = qd_conf_lookup(conf_names[c], config_dirs, shipped_dir);
        if (conf_files[c].empty())
        {
            // A name of the layout that is no conf file: name the node it came from
            for (arma::uword l = 0; l < n_link; ++l)
                if (scen[l].fam == nullptr && scen[l].name == conf_names[c])
                {
                    const std::string who = scen_from_rx[l] ? "Terminal '" + L.rx.name[S.term_nodes[l_rx[l]][0]] + "'" : "Site '" + L.tx.name[S.site_nodes[l_tx[l]][0]] + "'";
                    throw std::invalid_argument(who + ": scenario '" + conf_names[c] +
                                                "' is neither a scenario family nor a conf file in 'config_dirs' or the shipped folder.");
                }
            throw std::runtime_error("The conf file '" + stem + ".conf' of the library is missing.");
        }
    }
    auto conf_index = [&](const std::string &c)
    { return (arma::uword)(std::find(conf_names.begin(), conf_names.end(), c) - conf_names.begin()); };

    // O2I state per terminal, from the fields of its O2I family at its first position. The O2I inputs, the model and the
    // floor are stored for every terminal of a family with O2I, whatever its state, so that an edited state finds them
    const std::vector<const qd_family *> term_fam = qd_term_families(scen, arma::conv_to<arma::u32_vec>::from(l_rx), S.n_term);
    const std::vector<const qd_family *> blk_fam = qd_blk_families(scen, arma::conv_to<arma::u32_vec>::from(l_rx), S.n_term);
    std::vector<std::vector<int>> t_indoor(S.n_term), t_floor(S.n_term); // Per terminal and segment
    for (size_t t = 0; t < S.n_term; ++t)
        t_indoor[t].assign(seg[t].size(), 0), t_floor[t].assign(seg[t].size(), 1);
    arma::mat o2i_rnd(S.n_term, 4, arma::fill::zeros);
    arma::u32_vec o2i_model(S.n_term, arma::fill::zeros);
    std::vector<std::vector<int>> t_fixed(S.n_term); // Building state of a segment fixed by an exact name, and the name
    std::vector<std::vector<std::string>> t_fixed_name(S.n_term);
    for (size_t t = 0; t < S.n_term; ++t)
        t_fixed[t].assign(seg[t].size(), -1), t_fixed_name[t].resize(seg[t].size());
    for (arma::uword l = 0; l < n_link; ++l)
        if (scen[l].fam == term_fam[l_rx[l]] && scen[l].los >= 0 && t_fixed[l_rx[l]][l_seg[l]] < 0)
            t_fixed[l_rx[l]][l_seg[l]] = scen[l].building, t_fixed_name[l_rx[l]][l_seg[l]] = scen[l].name;
    for (const qd_family &f : qd_layout::families())
    {
        std::vector<size_t> T;
        for (size_t t = 0; t < S.n_term; ++t)
            if (term_fam[t] == &f)
                T.push_back(t);
        if (T.empty())
            continue;
        arma::mat xy(T.size(), 2);
        for (size_t k = 0; k < T.size(); ++k)
        {
            const arma::uword r = seg[T[k]][0];
            xy(k, 0) = L.rx.pos(0, r), xy(k, 1) = L.rx.pos(1, r);
        }
        const arma::vec u_io = qd_layout::o2i_field(master, f.name, qd_layout::s_io, xy);
        const arma::vec u_class = f.p_residential > 0.0 ? qd_layout::o2i_field(master, f.name, qd_layout::s_o2i_class, xy) : arma::vec();
        arma::mat rnd = qd_layout::o2i_rnd(master, f.name, xy);
        for (size_t k = 0; k < T.size(); ++k)
        {
            const size_t t = T[k];
            const arma::uword i = S.term_nodes[t][0];
            const int drawn_cls = u_class.is_empty() ? 1 : (u_class[k] < f.p_residential ? 3 : 1); // Building class of a drawn state
            double d_fixed = arma::datum::nan;                                                     // A fixed d2d_in: one value for all segment starts of the terminal
            int d_cls = -1;
            for (size_t m = 0; m < seg[t].size(); ++m)
            {
                const arma::uword r = seg[t][m];
                const int fixed = L.rx.indoor.is_empty() ? -1 : L.rx.indoor[r];
                const int b = t_fixed[t][m];
                if ((b == 1 && (fixed == 0 || fixed == 2)) || (b == 0 && (fixed == 1 || fixed == 3)))
                    throw std::invalid_argument("Terminal '" + L.rx.name[i] + "': the conf '" + t_fixed_name[t][m] + "' fixes " +
                                                (b == 1 ? "a building" : "an outdoor") + " state, but 'indoor' is " + std::to_string(fixed) + ".");
                const int cls = (fixed == 1 || fixed == 3) ? fixed : drawn_cls;
                int state = fixed;
                if (b == 1 && fixed < 0)
                    state = cls;
                else if (b == 0 && fixed < 0)
                    state = f.car ? 2 : 0;
                else if (fixed < 0)
                    state = u_io[k] < f.building_share ? cls : (f.car ? 2 : 0);
                t_indoor[t][m] = state;
                t_floor[t][m] = qd_floor(L.rx, r);
                const double dmax = qd_d2d_in_max(f, cls), d = L.rx.d2d_in.is_empty() ? arma::datum::nan : L.rx.d2d_in[r];
                if (!std::isnan(d) && (state == 1 || state == 3) && d > dmax)
                    throw std::invalid_argument("Terminal '" + L.rx.name[i] + "': 'd2d_in' of " + qd_num::format_message(d, 6) + " m is above the maximum indoor distance " +
                                                qd_num::format_message(dmax, 6) + " m of the family '" + f.name + "'.");
                if (!std::isnan(d) && !std::isnan(d_fixed) && d != d_fixed)
                    throw std::invalid_argument("Terminal '" + L.rx.name[i] + "': 'd2d_in' is " + qd_num::format_message(d_fixed, 6) + " m and " + qd_num::format_message(d, 6) +
                                                " m at the starts of its segments; a terminal has one indoor distance.");
                if (!std::isnan(d) && std::isnan(d_fixed))
                    d_fixed = d, d_cls = cls;
            }
            const double dmax = qd_d2d_in_max(f, d_cls);
            if (!std::isnan(d_fixed) && d_fixed <= dmax)
                rnd(k, 1) = rnd(k, 2) = dmax > 0.0 ? d_fixed / dmax : 0.0;
            o2i_rnd.row(t) = rnd.row(k);
        }
        arma::uvec mi; // The building model of each terminal, from column 0
        quadriga_lib::o2i_loss(arma::vec{L.center_freq[0]}, rnd, f.o2i_models, qd_o2i_weights(f, o2i_low), f.d2d_in_max, nullptr, &mi);
        for (size_t k = 0; k < T.size(); ++k)
            o2i_model[T[k]] = (arma::u32)mi[k];
    }

    // States of the links
    K.reset();
    K.i_tx.set_size(n_link), K.i_rx.set_size(n_link), K.i_segment.set_size(n_link), K.image.set_size(n_link), K.i_conf.set_size(n_link);
    K.los.set_size(n_link), K.indoor.set_size(n_link), K.floor_id.set_size(n_link), K.d2d_in.set_size(n_link), K.gbsm_seed.set_size(n_link);
    for (arma::uword l = 0; l < n_link; ++l)
    {
        const size_t t = l_rx[l];
        const arma::uword m = l_seg[l];
        K.i_tx[l] = (arma::u32)l_tx[l], K.i_rx[l] = (arma::u32)t, K.i_segment[l] = (arma::u32)m, K.image[l] = (arma::u32)l_img[l];
        const qd_family *f = scen[l].has_o2i() ? term_fam[t] : nullptr;
        K.indoor[l] = f != nullptr ? t_indoor[t][m] : 0;
        qd_o2i_geometry(f, K.indoor[l], o2i_rnd(t, 1), o2i_rnd(t, 2), t_floor[t][m], K.floor_id[l], K.d2d_in[l], L.rx.name[S.term_nodes[t][0]]);
    }

    // LOS states: fixed by name, always LOS (InF-HH), or drawn per site, image and family
    std::map<std::tuple<size_t, arma::uword, const qd_family *>, std::vector<arma::uword>> draw;
    for (arma::uword l = 0; l < n_link; ++l)
    {
        const qd_scen &s = scen[l];
        if (s.fam == nullptr)
            K.los[l] = 0; // A user conf is used in either state
        else if (s.los >= 0)
            K.los[l] = (arma::u32)s.los;
        else if (s.fam->nlos_conf.empty())
            K.los[l] = 1;
        else
            draw[{l_tx[l], l_img[l], s.fam}].push_back(l);
    }
    std::map<const qd_family *, double> lambda;
    for (const auto &kv : draw)
    {
        const size_t s = std::get<0>(kv.first);
        const arma::uword k = std::get<1>(kv.first), i_node = S.site_nodes[s][0], rt = L.tx.offset[i_node];
        const qd_family *f = std::get<2>(kv.first);
        if (lambda.find(f) == lambda.end())
            lambda[f] = quadriga_lib::conf_file_read(conf_files[conf_index(f->nlos_conf)]).at("LOS_state_lambda");
        const double dcl = L.tx.clutter.is_empty() ? arma::datum::nan : L.tx.clutter(0, i_node);
        const double rcl = L.tx.clutter.is_empty() ? arma::datum::nan : L.tx.clutter(1, i_node);
        const double hcl = L.tx.clutter.is_empty() ? arma::datum::nan : L.tx.clutter(2, i_node);
        const bool inf = f->name.compare(0, 3, "InF") == 0;
        double lam = (inf && dcl > 0.0) ? 0.5 * dcl : lambda[f]; // TR 38.901 Table 7.6.3.1-2: d_clutter / 2
        const auto ov = L.tx.scenpar_override.find("LOS_state_lambda");
        if (ov != L.tx.scenpar_override.end() && !std::isnan(ov->second[i_node]))
            lam = ov->second[i_node];
        if (!(lam >= 0.0 && std::isfinite(lam)))
            throw std::invalid_argument("Site '" + L.tx.name[i_node] + "': Value of 'LOS_state_lambda' must be finite and >= 0.");
        const std::vector<arma::uword> &ls = kv.second;
        const arma::uword n = (arma::uword)ls.size();
        arma::mat xy(n, 2);
        arma::vec d_out(n), h_ut(n);
        for (arma::uword j = 0; j < n; ++j)
        {
            const arma::uword r = l_row[ls[j]];
            xy(j, 0) = L.rx.pos(0, r), xy(j, 1) = L.rx.pos(1, r), h_ut(j) = L.rx.pos(2, r);
            d_out(j) = std::max(l_d2d[ls[j]] - K.d2d_in[ls[j]], 0.0);
        }
        const arma::vec p = quadriga_lib::los_probability(f->name, L.tx.pos(2, rt), h_ut, d_out, {dcl, rcl, hcl});
        const std::string key = "los|" + L.tx.name[i_node] + "|" + std::to_string(k) + "|" + f->name;
        arma::mat u;
        quadriga_lib::sos_rand<double>(arma::vec{lam}, xy, u, arma::mat(), arma::vec(), "Exp256",
                                       qd_layout_seed_hash(qd_site_base(L.tx, i_node, master), key));
        for (arma::uword j = 0; j < n; ++j)
            K.los[ls[j]] = u(j, 0) < p(j) ? 1 : 0;
    }

    // Confs and seeds
    for (arma::uword l = 0; l < n_link; ++l)
    {
        const std::string c = qd_conf_of(scen[l], K.los[l], K.indoor[l]);
        K.i_conf[l] = conf_index(c);
        const arma::uword i_node = S.site_nodes[l_tx[l]][0];
        K.gbsm_seed[l] = qd_layout_seed_hash(qd_site_base(L.tx, i_node, master), "gbsm|" + L.tx.name[i_node] + "|" + std::to_string(l_img[l]) + "|" + c);
    }
    K.conf_names = conf_names, K.conf_files = conf_files;
    K.o2i_rnd = o2i_rnd, K.o2i_model = o2i_model;
    K.seed = master, K.method = method, K.sos_preset = preset, K.anchor_freq = anchor_freq, K.polvar = polvar;
    K.sns = sns, K.nearfield = nearfield;
    K.bandwidth = bandwidth, K.n_ray_max = n_ray_max;
    if (blockers) // all NaN = family values; a terminal without family needs the given values
    {
        K.blockage.set_size(8);
        K.blockage.fill(arma::datum::nan);
        K.blockage.head(blockage.n_elem) = blockage;
        for (size_t t = 0; t < S.n_term; ++t)
            try
            {
                qd_layout::blockage_values(K.blockage, blk_fam[t] != nullptr ? blk_fam[t]->name : std::string(), false);
            }
            catch (const std::invalid_argument &e)
            {
                throw std::invalid_argument("Terminal '" + L.rx.name[S.term_nodes[t][0]] + "': " + e.what());
            }
    }
    K.selfblock = selfblock;
    K.layout_hash = qd_links_hash(L);
}

/*!MD
# init_link_states
Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline)

- Draws for each propagation link (one site, one terminal, one segment) the state that the later stages need: the wrap
  image, the scenario (conf file), the LOS and indoor state and the seeds, stored in `layout.links` ([[layout_links]])
- The states follow from the seeds and the positions, so adding a terminal does not change the states of the others
- `layout.pairing` does not limit the links; it selects at the output of the channel functions

## Declaration:
```
void quadriga_lib::init_link_states(
    layout &layout,
    const std::string &method = "38.901",
    const flag_list &flags = {},
    const double_list &anchor = {},
    const double_list &o2i_low = {},
    const double_list &blockage = {},
    const std::string &sos_preset = "",
    arma::sword seed = -1,
    const std::vector<std::string> &config_dirs = {});
```

## Inputs:
- **`layout`** — Layout, valid, with `center_freq`; `layout.links` and `layout.seed` are written, the rest is unchanged
- **`method`** *(optional)* — `"38.901"`, `"38.901_MF"` (TR 38.901 clause 7.6.5.1), `"38.901_LB"`, `"38.901_MF_LB"`
  (clause 7.6.2.2) or `"quadriga"`, see [[ssf_models]] and [[generate_rays]]
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"polvar"`: polarization power variability of TR 38.901 clause 7.6.16; TR methods only
  - `"sns"`: visibility regions at the Tx arrays (spatial non-stationarity, TR 38.901 clause 7.6.14.1.3, see
    [[ssf_models]]); stored in `layout.links.sns`; [[generate_rays]] draws them, and the channels and the `"rsrp"` rule
    of [[attach_terminals]] apply them
  - `"nearfield"`: curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13, see [[ssf_models]]); stored
    in `layout.links.nearfield`; [[generate_rays]] draws them, and the channels and the `"rsrp"` rule of
    [[attach_terminals]] apply them
  - `"blockage"`: blockers around each terminal (TR 38.901 clause 7.6.4.1, blockage model A; [[ssf_models]]), stored in
    `layout.links.blockage`
  - `"selfblock"`: the self-blocking region of each terminal ([[ssf_models]]); the mode comes from the grip of its antenna, so
    call [[set_grip]] before [[attach_terminals]] and the channels; a terminal without a grip gets landscape
- **`anchor`** *(optional)* — Ray models of the `_MF` and `_LB` methods; `[anchor_freq, bandwidth, n_ray_max]`:
  - `anchor_freq`: anchor frequency of `"38.901_MF"` and `"38.901_MF_LB"` in Hz; default: 2 GHz
  - `bandwidth`: in Hz, for the number of rays per cluster of the `_LB` methods (Notes); default: 0, only the array
    size counts
  - `n_ray_max`: upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
    1000; default: 100, the only value of the other methods
- **`o2i_low`** *(optional)* — Share of the low-loss model among the building UTs of UMa and UMi, in [0, 1]; omitted:
  the share of TR 38.901 Table 7.8-1 (0.5); the other families have one building model; `[1]`
- **`blockage`** *(optional)* — The blockers of `"blockage"` (see [[ssf_models]]); the span of each blocker is uniform
  between its minimum and maximum; NaN or a missing entry: the default;
  `[n_blocker, width_min, width_max, height_min, height_max, distance, d_corr, speed]`:
  - `n_blocker`: number of blockers per terminal, 0 to 100; default: 4
  - `width_min`: smallest azimuth span in degrees, > 0; default: UMi, UMa, SMa, RMa: 5°; InH, InF: 15°
  - `width_max`: largest azimuth span in degrees, at least `width_min` and < 60°; default: UMi, UMa, SMa, RMa: 15°;
    InH, InF: 45°
  - `height_min`: smallest elevation span in degrees, > 0; default: 5°
  - `height_max`: largest elevation span in degrees, at least `height_min` and < 60°; default: UMi, UMa, SMa, RMa: 5°;
    InH, InF: 15°
  - `distance`: of the blockers from the terminal in m; default: UMi, UMa, SMa, RMa: 10 m; InH, InF: 2 m
  - `d_corr`: correlation distance of the blocker centers in m; default: UMi, UMa, SMa, RMa: 10 m outdoors and in cars,
    5 m in buildings; InH, InF: 5 m
  - `speed`: of the blockers in m/s, for the correlation time `d_corr / speed`; default: 0, static
- **`sos_preset`** *(optional)* — SOS preset of the GBSM random sets, see [[sos_preset]]; omitted: `Exp256` (TR
  methods), `Comb256` (`"quadriga"`)
- **`seed`** *(optional)* — Master seed, >= -1; -1 = `layout.seed`, if that is -1 one draw of the system random device.
  The seed used is written to `layout.seed`
- **`config_dirs`** *(optional)* — Folders of user conf files, searched before the shipped folder

## Notes:
- **Links**: one per site, terminal and segment, for pairs farther apart than 1e-4 m at the first row, terminal-major
  (all sites of terminal 0 first). Co-located pairs have no link; a later segment that starts at the site throws. A
  layout without any pair farther apart gives links without entries, and the later stages return empty results
- **Scenario** of a link: the `scenario` value of the terminal, else that of the site. A scenario family (e.g. `UMa`)
  draws the LOS and indoor state, a conf name of the family table (e.g. `UMa_NLOS_O2I`, also with the prefix
  `3GPP_38.901_v19_`) fixes them, and any other name is a user conf file, used in either state without O2I loss. A conf
  that several families list (`InH_LOS`, `InF_LOS`) belongs to the family of the site if that lists it, else to the
  first. Conf files are found by name as in [[conf_file_read]], the folders of `config_dirs` first, so a file
  `UMa_NLOS.conf` there replaces the shipped file of that conf, as does a copy under the full name of the shipped file
  (e.g. `3GPP_38.901_v19_UMa_NLOS.conf`)
- **Wrap image** (`layout.links.image`): the lattice image $m a_1 + n a_2$ of the site (`layout.wrap`; one
  vector: $m a_1$) nearest in 2D to the first position of the terminal; all distances of the link use this virtual site
  position, the `tx_pos` of its rays and channels
  - Ties go to the lower index
  - Indices 0-6: 0, $+a_1$, $-a_1$, $+a_2$, $-a_2$, $+(a_1 - a_2)$, $-(a_1 - a_2)$
  - Then ring by ring: ring $k = \max(|m|, |n|, |m + n|)$ starts at index $1 + 3k(k - 1)$ and lists the points
    $(m, n) = (k - j, j)$ for $j = 0 \ldots k - 1$, $(-j, k)$ for $j = 0 \ldots k - 1$ and $(k, -j)$ for
    $j = 1 \ldots k$, each followed by its negative
  - One vector: $2k - 1$ is $+k a_1$, $2k$ is $-k a_1$
- **O2I state** per terminal ([[lsf_models]]), from spatially correlated fields at its first position (TR 38.901 clause
  7.6.3.3): building UTs with the share of TR 38.901 Table 7.2-1 (0.8 in UMa and UMi), Table 7.2-3 (0.5 in RMa) and
  Table 7.8-1A (0.8 in SMa), the other UTs outdoors or, in RMa and SMa, in cars; residential or commercial building in
  SMa (0.9); the O2I model and `d2d_in` as in [[o2i_loss]]. The values `indoor`, `floor` and `d2d_in` of the Rx nodes
  fix them; an exact conf name that contradicts a fixed `indoor` throws
- **One O2I state per terminal** (TR 38.901: all the links from a UT have the same indoor/outdoor state): a terminal
  linked to sites of several families has the state of the first family with O2I in site order, and an exact name on a
  site fixes it for the links to all sites; InH and InF have none
- **LOS state** per link ([[lsf_models]]): a uniform field per site, image and family at the first position of the
  segment, at the `LOS_state_lambda` of the NLOS conf (InF with `d_clutter`: `d_clutter / 2`), below [[los_probability]]
  at $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$; InF-HH is always LOS
- **Segments**: on the Rx nodes, a row whose `scenario` or `indoor` differs from the row before it starts a segment (an
  empty `scenario` differs from an explicit one). A segment has its own propagation links (order: terminal, site,
  segment), LOS state, indoor state, conf and seed, drawn at its first row, with the distances to a moving site at the
  time of the segment start. The wrap image and the O2I random values (`o2i_rnd`, `o2i_model`, a drawn indoor state) are
  those of the first row of the track; a fixed `d2d_in` must be equal at all segment starts. A segment keeps its LOS
  state and its ray data along its length; the ray data are valid only up to the validity limit of the path model
  ([[ssf_models]]), which the layout functions do not check, so long tracks must be split into explicit segments by the
  user
- **Random values**: [[sos_rand]] with the preset `Exp256`; each field has its own seed, hashed from the site seed (else
  the layout seed) and a key of its purpose, site, image and family or conf. `gbsm_seed` is the seed of
  [[gbsm_init]]
- **Rays per cluster** of the `_LB` methods follow TR 38.901 eq. (7.6-8), per site, scenario and
  frequency:
  $$ M = \min\left(\max\left(M_t M_\mathrm{AOD}, M_\mathrm{min}\right), M_\mathrm{max}\right), \quad
  M_t = \lceil 2 c_\mathrm{DS} B \rceil, \quad M_\mathrm{AOD} = \lceil 2 c_\mathrm{ASD} D_h / \lambda \rceil $$
  - $c_\mathrm{DS}$ in s and $c_\mathrm{ASD}$ in rad from the scenario (Table 7.5-6), $B$ = `bandwidth` in Hz,
    sparseness 0.5; each factor at least 1
  - $D_h$: the largest horizontal size ([[calc_aperture]]) of the arrays of the site's nodes; an antenna spaced in
    wavelengths must be evaluated first (`eval_antennas`), nodes without an array count as 0
  - $M_\mathrm{min}$ = `NumSubPaths`, $M_\mathrm{max}$ = `n_ray_max`
  - $M_\mathrm{ZOD}$ is taken as 1: it depends on the link (its ZSD), and in the TR calibration setups it was 1 or did
    not change $M$; so the count does not depend on the other terminals
- **Memory** of the ray generation grows with the links per group, $M$ and the number of frequencies: one UMi site with
  450 links at three frequencies took about 0.7 GB on one thread at $M$ = 100 and 2.2 GB at $M$ = 400
- **Frequencies**: the TR methods draw the cluster and ray sets of frequency `k` with the index `k` into
  `layout.center_freq`, so a frequency inserted below another changes the rays of the higher bands

## See also:
- [[layout_links]] (the link states)
- [[generate_rays]], [[get_channels_from_rays]] (stages 2 and 3)
- [[get_channels_layout]] (all stages in one call)
MD!*/

void quadriga_lib::init_link_states(layout &layout, const std::string &method, const flag_list &flags, const double_list &anchor_in,
                                    const double_list &o2i_low_in, const double_list &blockage_in, const std::string &sos_preset, arma::sword seed,
                                    const std::vector<std::string> &config_dirs)
{
    const arma::vec &o2i_low = o2i_low_in.vec();
    flags.check({"polvar", "sns", "nearfield", "blockage", "selfblock"});
    double anchor_freq = 2.0e9, bandwidth = 0.0;
    arma::uword n_ray_max = 100;
    qd_anchor(anchor_in.vec(), anchor_freq, bandwidth, n_ray_max);
    const arma::vec &blockage = blockage_in.vec();
    if (!blockage.is_empty() && !flags.has("blockage"))
        throw std::invalid_argument("Input 'blockage' needs the flag 'blockage'.");
    layout_links K;
    qd_init_links(layout, method, o2i_low, flags.has("polvar"), flags.has("sns"), flags.has("nearfield"), anchor_freq, bandwidth, n_ray_max,
                  flags.has("blockage") ? arma::vec(blockage) : arma::vec(), flags.has("blockage"), flags.has("selfblock"), sos_preset, seed, config_dirs, K);
    layout.seed = K.seed;
    layout.links = std::move(K);
}

// ---- Pipeline helpers of stages 2 and 3 ----

namespace
{
    using qd_spmap = std::unordered_map<std::string, double>;
    using qd_plmap = std::unordered_map<std::string, std::vector<double>>;

    // Runs f and puts 'who' in front of the message of an error, keeping std::invalid_argument
    template <class F>
    void qd_named(const std::string &who, F &&f)
    {
        try
        {
            f();
        }
        catch (const std::invalid_argument &e)
        {
            throw std::invalid_argument(who + e.what());
        }
        catch (const std::exception &e)
        {
            throw std::runtime_error(who + e.what());
        }
    }

    // Cheap checks of the sizes of all members of one side that the pipeline indexes, O(n_node + number of members)
    bool qd_sizes_ok(const quadriga_lib::layout_nodes &N)
    {
        const arma::uword nn = (arma::uword)N.name.size(), nr = N.pos.n_cols;
        const bool none = nn == 0 && N.pos.is_empty() && N.orientation.is_empty(); // a side without nodes, e.g. default-constructed
        if (N.sector.n_elem != nn || N.i_antenna.n_elem != nn || N.offset.n_elem != nn ||
            (!none && (N.pos.n_rows != 3 || N.orientation.n_rows != 3 || N.orientation.n_cols != nr || nn == 0)))
            return false;
        for (arma::uword i = 0; i < nn; ++i)
            if ((i == 0 && N.offset[0] != 0) || (i > 0 && N.offset[i] <= N.offset[i - 1]) || N.offset[i] >= nr)
                return false;
        auto per_row = [nr](arma::uword n)
        { return n == 0 || n == nr; };
        auto per_node = [nn](arma::uword n)
        { return n == 0 || n == nn; };
        if (!per_row(N.speed.n_elem) || !per_row(N.time.n_elem) || !per_row(N.indoor.n_elem) || !per_row(N.floor.n_elem) ||
            !per_row(N.d2d_in.n_elem) || !per_row((arma::uword)N.scenario.size()) || !per_node(N.seed.n_elem) || !per_node(N.relative.n_elem))
            return false;
        if ((!N.direction.is_empty() && (N.direction.n_rows != 2 || N.direction.n_cols != nr)) ||
            (!N.clutter.is_empty() && (N.clutter.n_rows != 3 || N.clutter.n_cols != nn)))
            return false;
        for (const auto &kv : N.scenpar_override)
            if (kv.second.n_elem != nn)
                return false;
        return true;
    }

    // Stages 2 and 3 do not repeat layout.is_valid (about 0.4 us per row, too much for calls on a few links of a large layout);
    // the hash covers the validated members that determine the links, and these checks the sizes of the members that the
    // pipeline indexes, including the antennas. A failed check reports the message of is_valid
    void qd_check_sizes(const quadriga_lib::layout &L)
    {
        const arma::uword n_ant = L.n_antenna(), n_freq = L.center_freq.n_elem;
        bool ok = qd_sizes_ok(L.tx) && qd_sizes_ok(L.rx) && (L.antenna.empty() || L.antenna.size() == n_ant);
        for (const quadriga_lib::layout_nodes *N : {&L.tx, &L.rx})
            ok = ok && (N->i_antenna.is_empty() || N->i_antenna.max() <= n_ant);
        for (const auto &v : L.antenna)
            ok = ok && (v.empty() || v.size() == 1 || v.size() == n_freq);
        for (const auto &v : L.antenna_args)
            ok = ok && (v.empty() || v.size() == 1 || v.size() == n_freq);
        if (!ok)
        {
            const std::string msg = L.is_valid();
            throw std::invalid_argument("Input 'layout' is not valid: " + (msg.empty() ? std::string("the sizes of its members do not match.") : msg));
        }
        const std::string msg = L.screens.is_valid(); // screens are often set after init_link_states
        if (!msg.empty())
            throw std::invalid_argument("Input 'layout' is not valid: screens: " + msg);
    }

    // Checks of the arguments shared by the channel functions
    // Output form and mobility from the flags: "taps" or "rays", "auto", "phase" or "drift"
    void qd_check_channel_args(const quadriga_lib::flag_list &flags, double overlap, std::string &output, std::string &mobility)
    {
        if (flags.has("phase") && flags.has("drift"))
            throw std::invalid_argument("Flags 'phase' and 'drift' cannot be combined.");
        output = flags.has("rays") ? "rays" : "taps";
        mobility = flags.has("phase") ? "phase" : (flags.has("drift") ? "drift" : "auto");
        if (!(overlap >= 0.0 && overlap <= 1.0))
            throw std::invalid_argument("Input 'overlap' must be in [0, 1].");
    }

    // One conf file as read
    struct qd_conf
    {
        qd_spmap sp;
        std::string pl;
        qd_plmap pp;
    };

    // The array of node i of a side at frequency k (defined below)
    const quadriga_lib::arrayant<double> *qd_array(const quadriga_lib::layout &L, const quadriga_lib::layout_nodes &N, const char *side, arma::uword i,
                                                   arma::uword k, const std::vector<quadriga_lib::arrayant<double>> &xpol);

    // The stages 2 and 3 of one layout with its links: derived confs, seeds and O2I geometry, groups of links with one site,
    // image, conf and seed, cached SOS phases of the "lsf" sets
    class qd_pipe
    {
    public:
        const quadriga_lib::layout &L;
        const quadriga_lib::layout_links &K;
        qd_sides S;
        arma::mat img;   // Per link: offset of the wrap image, [2, n_link]
        bool qd, mf, lb; // lb: an _LB method, NumSubPaths from TR 38.901 eq. (7.6-8)
        arma::uword n_freq;
        std::vector<qd_scen> scen;                 // Per link
        std::vector<const qd_family *> term_fam;   // Per terminal
        std::vector<const qd_family *> blk_fam;    // Per terminal: the family of its first link (blockage model A); nullptr = user conf
        std::vector<std::string> blk_state;        // Per link: field state of blockage model A, "out" or "in<floor_id>", shared by
                                                   // the links of its terminal and segment (building if any of them is)
        std::vector<std::vector<arma::uword>> seg; // Per terminal: the Rx rows at which its segments start
        std::vector<arma::uword> conf, group, row; // Per link: derived conf index, group, Rx row at the segment start
        std::vector<arma::sword> seed;             // Per link
        arma::u32_vec floor_id;                    // Per link, from the (edited) indoor state
        arma::vec d2d_in;                          // Per link, from the (edited) indoor state
        std::vector<char> dual;                    // Per site
        std::vector<qd_conf> confs;                // Per conf name
        std::vector<char> loaded;                  // Conf files read
        struct grp
        {
            arma::uword site, image, conf;
            arma::sword seed;
            std::vector<arma::uword> links;
            qd_spmap sp;       // Conf with the overrides of the site
            arma::cube lsf;    // SOS phases of the "lsf" set; empty until needed
            arma::mat lsf_rot; // Rotation of the spatial frequencies of the "lsf" set
            arma::mat tx;      // Virtual position of the site at the start of the segments of the group, [3, 1]
        };
        std::vector<grp> groups;

        static constexpr size_t qd_par_rays = 4; // Size limit of the parallel ray generation (groups), see qd_par_channels

        qd_pipe(const quadriga_lib::layout &layout, const quadriga_lib::layout_links &links, bool check_hash, bool check_pairing = true) : L(layout), K(links)
        {
            if (K.method.empty())
                throw std::invalid_argument("Call 'init_link_states' first.");
            std::string msg = K.is_valid();
            if (!msg.empty())
                throw std::invalid_argument("Member 'links' of 'layout' is not valid: " + msg);
            qd_check_sizes(L);
            if (check_hash && qd_links_hash(L) != K.layout_hash)
                throw std::invalid_argument("The layout has changed since 'init_link_states': call 'init_link_states' again.");
            qd_check_method(K.method);
            const qd_gbsm_method_t mt = qd_gbsm_method(K.method);
            qd = mt.qd, mf = mt.mf;
            lb = mt.lb;
            n_freq = L.center_freq.n_elem;
            S = qd_make_sides(L);
            if (check_pairing && !L.pairing.is_empty() && (L.pairing.n_rows != 2 || L.pairing.row(0).max() >= S.n_site || L.pairing.row(1).max() >= S.n_term))
                throw std::invalid_argument("Input 'layout' is not valid: member 'pairing' must have 2 rows with indices of sites and terminals.");
            const arma::uword n_link = K.n_link();
            if (K.o2i_rnd.n_rows != S.n_term || K.conf_files.size() != K.conf_names.size())
                throw std::invalid_argument("Member 'links' of 'layout' does not match the layout: call 'init_link_states' again.");
            seg.resize(S.n_term);
            for (size_t t = 0; t < S.n_term; ++t)
                seg[t] = qd_segment_starts(L, S, t);
            img.set_size(2, n_link);
            for (arma::uword l = 0; l < n_link; ++l)
            {
                if (K.i_tx[l] >= S.n_site || K.i_rx[l] >= S.n_term || K.i_segment[l] >= seg[K.i_rx[l]].size())
                    throw std::invalid_argument("Member 'links' of 'layout' has a site, terminal or segment index outside the layout.");
                const std::array<double, 2> o = qd_wrap_offset(L.wrap, K.image[l]);
                img(0, l) = o[0], img(1, l) = o[1];
            }

            // Derived confs, seeds and O2I geometry
            qd_scenarios SC;
            scen.resize(n_link), conf.resize(n_link), seed.resize(n_link), row.resize(n_link);
            for (arma::uword l = 0; l < n_link; ++l)
            {
                row[l] = seg[K.i_rx[l]][K.i_segment[l]];
                scen[l] = SC.of(L, S, K.i_tx[l], row[l]);
                const std::string c = qd_conf_of(scen[l], K.los[l], K.indoor[l]);
                const auto jt = std::find(K.conf_names.begin(), K.conf_names.end(), c);
                if (c.empty())
                    throw std::invalid_argument("Entry " + std::to_string(l) + ": the family '" + scen[l].fam->name + "' has no conf for the state of the link (NLOS).");
                if (jt == K.conf_names.end())
                    throw std::invalid_argument("Entry " + std::to_string(l) + ": the conf '" + c + "' of the state of the link is not in 'links.conf_names'.");
                conf[l] = (arma::uword)(jt - K.conf_names.begin());
                const arma::uword i_node = S.site_nodes[K.i_tx[l]][0];
                seed[l] = conf[l] == K.i_conf[l] ? (arma::sword)K.gbsm_seed[l]
                                                 : qd_layout_seed_hash(qd_site_base(L.tx, i_node, K.seed), "gbsm|" + L.tx.name[i_node] + "|" +
                                                                                                               std::to_string(K.image[l]) + "|" + c);
            }
            term_fam = qd_term_families(scen, K.i_rx, S.n_term);
            blk_fam = qd_blk_families(scen, K.i_rx, S.n_term);
            floor_id.set_size(n_link), d2d_in.set_size(n_link);
            for (arma::uword l = 0; l < n_link; ++l)
            {
                const arma::uword t = K.i_rx[l];
                qd_o2i_geometry(scen[l].has_o2i() ? term_fam[t] : nullptr, K.indoor[l], K.o2i_rnd(t, 1), K.o2i_rnd(t, 2), qd_floor(L.rx, row[l]),
                                floor_id[l], d2d_in[l], L.rx.name[S.term_nodes[t][0]]);
            }
            std::map<std::pair<arma::uword, arma::uword>, std::string> st; // terminal, segment
            for (arma::uword l = 0; l < n_link; ++l)
                if (K.indoor[l] == 1 || K.indoor[l] == 3)
                    st.emplace(std::make_pair((arma::uword)K.i_rx[l], (arma::uword)K.i_segment[l]), "in" + std::to_string(floor_id[l]));
            blk_state.resize(n_link);
            for (arma::uword l = 0; l < n_link; ++l)
            {
                const auto it = st.find(std::make_pair((arma::uword)K.i_rx[l], (arma::uword)K.i_segment[l]));
                blk_state[l] = it == st.end() ? "out" : it->second;
            }
            dual.resize(S.n_site);
            for (size_t s = 0; s < S.n_site; ++s)
                dual[s] = qd_site_moves(L.tx, S.site_nodes[s][0]) ? 1 : 0;

            // Groups; the site position paired with the first row of the segment (a moving site: at the same time)
            std::map<std::tuple<arma::uword, arma::uword, arma::uword, arma::sword, double, double, double>, arma::uword> gi;
            group.resize(n_link);
            for (arma::uword l = 0; l < n_link; ++l)
            {
                const arma::vec p = qd_tx_at(L, S.site_nodes[K.i_tx[l]][0], S.term_nodes[K.i_rx[l]][0], row[l]);
                const auto key = std::make_tuple((arma::uword)K.i_tx[l], (arma::uword)K.image[l], conf[l], seed[l], p[0], p[1], p[2]);
                auto it = gi.find(key);
                if (it == gi.end())
                {
                    it = gi.emplace(key, (arma::uword)groups.size()).first;
                    grp g;
                    g.site = K.i_tx[l], g.image = K.image[l], g.conf = conf[l], g.seed = seed[l];
                    g.tx = arma::mat(p);
                    g.tx(0, 0) += img(0, l), g.tx(1, 0) += img(1, l);
                    groups.push_back(g);
                }
                group[l] = it->second;
                groups[it->second].links.push_back(l);
            }
            confs.resize(K.conf_names.size());
            loaded.assign(K.conf_names.size(), 0);
        }

        // Position of the terminal of a link at the start of its segment, [3, 1]
        arma::mat rx0(arma::uword l) const { return L.rx.pos.col(row[l]); }

        bool building(arma::uword l) const { return K.indoor[l] == 1 || K.indoor[l] == 3; }

        // Reads the confs and prepares scenpar and the "lsf" phases of the groups of 'links' (serial: file access)
        void prepare(const std::vector<arma::uword> &links)
        {
            std::vector<char> need(groups.size(), 0);
            for (arma::uword l : links)
                need[group[l]] = 1;
            for (size_t g = 0; g < groups.size(); ++g)
                if (need[g] && groups[g].sp.empty())
                {
                    grp &G = groups[g];
                    if (!loaded[G.conf])
                    {
                        qd_conf &c = confs[G.conf];
                        c.sp = quadriga_lib::conf_file_read(K.conf_files[G.conf], {}, {}, &c.pl, &c.pp);
                        loaded[G.conf] = 1;
                    }
                    G.sp = confs[G.conf].sp;
                    const arma::uword i_node = S.site_nodes[G.site][0];
                    for (const auto &kv : L.tx.scenpar_override)
                        if (!std::isnan(kv.second[i_node]))
                            G.sp[kv.first] = kv.second[i_node];
                    const auto nm = L.tx.scenpar_override.find("NumClusters_min");
                    if (nm == L.tx.scenpar_override.end() || std::isnan(nm->second[i_node])) // NumClusters may be below that of the conf
                        G.sp["NumClusters_min"] = std::min(G.sp["NumClusters_min"], G.sp["NumClusters"]);
                    if (!L.tx.scenpar_override.empty())
                        qd_named("Site '" + L.tx.name[i_node] + "': ", [&]
                                 { quadriga_lib::scenpar_validate(G.sp); });
                }
        }

        // The "lsf" phases of a group; bias removal over the first positions of all its links for quadriga
        const arma::cube &lsf(arma::uword g)
        {
            grp &G = groups[g];
            if (G.lsf.is_empty())
            {
                arma::mat rx;
                if (qd)
                {
                    rx.set_size(3, G.links.size());
                    for (size_t j = 0; j < G.links.size(); ++j)
                        rx.col(j) = rx0(G.links[j]);
                }
                G.lsf = quadriga_lib::gbsm_init(G.sp, "lsf", qd_flags({{"dual", dual[G.site] != 0}}), -1, G.seed, K.sos_preset,
                                                qd ? G.tx : arma::mat(), rx, &G.lsf_rot);
            }
            return G.lsf;
        }
        // Rays per NLOS cluster of the _LB methods at frequency k, TR 38.901 eq. (7.6-8) with M_ZOD = 1:
        // min(max(M_t·M_AOD, NumSubPaths), n_ray_max), M_t = ceil(4·k_s·c_DS·B), M_AOD = ceil(4·k_s·c_ASD·D_h/lambda) (c_ASD
        // in rad), each at least 1, k_s = 0.5; D_h the largest horizontal size of the arrays of the nodes of the site
        // (calc_aperture), so the count depends on the site, the scenario and the frequency, not on the other links
        arma::uword n_ray(const grp &G, arma::uword k) const
        {
            const qd_spmap &sp = G.sp;
            const double f = L.center_freq[k], lambda = qd_speed_of_light / f, ks = 0.5;
            double d_h = 0.0;
            const std::vector<quadriga_lib::arrayant<double>> xpol(n_freq); // nodes without an array: size 0
            for (arma::uword i : S.site_nodes[G.site])
            {
                const quadriga_lib::arrayant<double> *A = qd_array(L, L.tx, "Tx", i, k, xpol);
                if (A->n_elements() > 0)
                    d_h = std::max(d_h, quadriga_lib::calc_aperture(*A)[0]);
            }
            auto up = [](double x)
            { return std::max(1.0, std::ceil(x * (1.0 - 1e-12))); }; // ceil, robust to rounding at integers
            const double m_t = up(4.0 * ks * qd_gbsm_cds(sp, f) * K.bandwidth);
            const double m_aod = up(4.0 * ks * sp.at("PerClusterAS_D") * arma::datum::pi / 180.0 * d_h / lambda);
            const double m = std::max(m_t * m_aod, sp.at("NumSubPaths"));
            return (arma::uword)std::min(m, (double)K.n_ray_max);
        }

        // Large-scale parameters of the links 'ls' of group g at the start of their segments, [n, n_freq, 8], and their
        // positions rx [3, n], floors fl [n] and the "lsf" set rnd; the optional outputs of lsp_generate on request. The draw
        // of group_rays and get_link_lsp, so that the returned values are those the rays are drawn from
        void group_lsp(arma::uword g, const std::vector<arma::uword> &ls, arma::mat &rx, arma::u32_vec &fl, arma::mat &rnd, arma::cube &lsp,
                       arma::vec *toa = nullptr, arma::cx_mat *gre = nullptr, arma::mat *eod = nullptr, arma::cube *mu = nullptr, arma::cube *sg = nullptr)
        {
            const grp &G = groups[g];
            const qd_conf &c = confs[G.conf];
            const arma::uword n = (arma::uword)ls.size();
            rx.set_size(3, n), fl.set_size(n);
            arma::vec d2d(n);
            for (arma::uword j = 0; j < n; ++j)
                rx.col(j) = rx0(ls[j]), fl[j] = floor_id[ls[j]], d2d[j] = d2d_in[ls[j]];
            const arma::cube &ph_lsf = lsf(g); // Initializes the phases and the rotation of the group on first use
            rnd = quadriga_lib::gbsm_draw(G.sp, "lsf", ph_lsf, G.tx, rx, qd_flags({{"dual", dual[G.site] != 0}}), -1, G.lsf_rot,
                                          K.sos_preset, fl);
            arma::mat sf;
            quadriga_lib::path_loss(c.pl, c.pp, G.sp, L.center_freq, G.tx, rx, &sf, qd ? d2d : arma::vec(), arma::vec(rnd.col(10)));
            lsp = quadriga_lib::lsp_generate(G.sp, L.center_freq, G.tx, rx, rnd, sf, {}, toa, gre, eod, mu, sg);
        }

        // Rays of the links 'ls' of group g into out[pos[j]]
        void group_rays(arma::uword g, const std::vector<arma::uword> &ls, const std::vector<arma::uword> &pos, bool scatterers,
                        std::vector<std::vector<quadriga_lib::gbsm_rays>> &out)
        {
            const grp &G = groups[g];
            const qd_spmap &sp = G.sp;
            const std::string &preset = K.sos_preset;
            const bool dm = dual[G.site] != 0;
            const arma::uword n = (arma::uword)ls.size();
            const arma::vec &fc = L.center_freq;
            std::vector<bool> o2i(n);
            for (arma::uword j = 0; j < n; ++j)
                o2i[j] = building(ls[j]);
            const arma::mat &tx = G.tx;

            arma::mat rx, rnd, eod, rc;
            arma::u32_vec fl;
            arma::cx_mat gre;
            const bool gr = sp.at("GR_enabled") != 0.0;
            arma::cube lsp, mu, sg;
            arma::vec toa;
            group_lsp(g, ls, rx, fl, rnd, lsp, &toa, gr ? &gre : nullptr, &eod, &mu, &sg);
            arma::mat rot;
            // The shared cluster set, also with the columns of the near field and the visibility regions
            const char *cl_set = "cluster";
            arma::cube ph = quadriga_lib::gbsm_init(sp, cl_set, {}, -1, G.seed, preset, {}, {}, &rot);
            rc = quadriga_lib::gbsm_draw(sp, cl_set, ph, tx, rx, qd_flags({{"dual", dm}}), -1, rot, preset, fl);
            arma::cube D, P, AOD, EOD, AOA, EOA;
            std::vector<quadriga_lib::gbsm_rays> rays;
            if (qd)
            {
                quadriga_lib::ssf_clusters(sp, tx, rx, lsp, rc, D, P, AOD, EOD, AOA, EOA, "quadriga", {}, {}, eod, toa, gre, o2i);
                arma::mat rr;
                ph = quadriga_lib::gbsm_init(sp, "ray", {}, -1, G.seed, preset, {}, {}, &rot);
                rr = quadriga_lib::gbsm_draw(sp, "ray", ph, tx, rx, qd_flags({{"dual", dm}}), -1, rot, preset, fl, fc);
                const arma::cube rnd_ray(rr.memptr(), rr.n_rows, rr.n_cols, 1, false, true);
                rays = quadriga_lib::ssf_rays(sp, tx, rx, fc, lsp, mu, sg, D, P, AOD, EOD, AOA, EOA, rnd_ray,
                                              qd_flags({{"sns", K.sns}, {"nearfield", K.nearfield}}), "quadriga", 0, gre, rc);
                for (arma::uword j = 0; j < n; ++j)
                    out[pos[j]].assign(1, std::move(rays[j]));
            }
            else
            {
                // Per-frequency sets: the cluster sets of all frequencies first (the multi-frequency methods draw the clusters
                // once), then per frequency the "ray" set, used and released; the _LB methods draw it with their own NumSubPaths
                const arma::uword N = (arma::uword)sp.at("NumClusters") - 1;
                arma::cube rf(n, N, n_freq);
                for (arma::uword k = 0; k < n_freq; ++k)
                {
                    arma::mat x;
                    ph = quadriga_lib::gbsm_init(sp, "clsf", {}, (arma::sword)k, G.seed, preset, {}, {}, &rot);
                    x = quadriga_lib::gbsm_draw(sp, "clsf", ph, tx, rx, qd_flags({{"dual", dm}}), (arma::sword)k, rot, preset, fl);
                    if (N > 0)
                        rf.slice(k) = x;
                }
                if (mf)
                {
                    arma::cube la;
                    la = quadriga_lib::lsp_generate(sp, arma::vec{K.anchor_freq}, tx, rx, rnd);
                    quadriga_lib::ssf_clusters(sp, tx, rx, lsp, rc, D, P, AOD, EOD, AOA, EOA, K.method, rf, la, eod, toa, gre, o2i);
                }
                for (arma::uword j = 0; j < n; ++j)
                    out[pos[j]].resize(n_freq);
                for (arma::uword k = 0; k < n_freq; ++k)
                {
                    qd_spmap spk = sp;
                    if (lb)
                        spk["NumSubPaths"] = (double)n_ray(G, k);
                    arma::mat x;
                    ph = quadriga_lib::gbsm_init(spk, "ray", {}, (arma::sword)k, G.seed, preset, {}, {}, &rot);
                    x = quadriga_lib::gbsm_draw(spk, "ray", ph, tx, rx, qd_flags({{"dual", dm}}), (arma::sword)k, rot, preset, fl, fc);
                    const arma::cube rr(x.memptr(), x.n_rows, x.n_cols, 1, false, true); // the set of frequency k
                    if (mf)
                        rays = quadriga_lib::ssf_rays(spk, tx, rx, fc, lsp, mu, sg, D, P, AOD, EOD, AOA, EOA, rr,
                                                      qd_flags({{"polvar", K.polvar}, {"sns", K.sns}, {"nearfield", K.nearfield}}), K.method, k,
                                                      gre, rc);
                    else
                    {
                        const arma::cube lk = lsp.cols(k, k), mk = mu.cols(k, k), sk = sg.cols(k, k), rfk = rf.slices(k, k);
                        const arma::mat ek = eod.col(k);
                        const arma::cx_mat grk = gr ? arma::cx_mat(gre.col(k)) : arma::cx_mat();
                        quadriga_lib::ssf_clusters(sp, tx, rx, lk, rc, D, P, AOD, EOD, AOA, EOA, K.method, rfk, {}, ek, toa, grk, o2i);
                        rays = quadriga_lib::ssf_rays(spk, tx, rx, arma::vec{fc(k)}, lk, mk, sk, D, P, AOD, EOD, AOA,
                                                      EOA, rr, qd_flags({{"polvar", K.polvar}, {"sns", K.sns}, {"nearfield", K.nearfield}}),
                                                      K.method, 0, grk, rc);
                    }
                    for (arma::uword j = 0; j < n; ++j)
                        out[pos[j]][k] = std::move(rays[j]);
                }
            }
            if (scatterers || qd)
                for (arma::uword j = 0; j < n; ++j)
                    for (auto &r : out[pos[j]])
                        quadriga_lib::ssf_scatterers(r);
        }

        // Calls f(g, ls, pos) for each group g with links in 'sel': its links ls and their positions pos in 'sel'; the groups
        // in parallel, each by one thread
        template <typename F>
        void for_groups(const std::vector<arma::uword> &sel, F &&f)
        {
            prepare(sel);
            std::vector<std::vector<arma::uword>> ls(groups.size()), pos(groups.size());
            for (size_t j = 0; j < sel.size(); ++j)
                ls[group[sel[j]]].push_back(sel[j]), pos[group[sel[j]]].push_back((arma::uword)j);
            std::vector<arma::uword> todo;
            for (size_t g = 0; g < groups.size(); ++g)
                if (!ls[g].empty())
                {
                    todo.push_back((arma::uword)g);
                    if (qd)
                        lsf((arma::uword)g); // bias removal before the parallel region; cached for stage 3
                }
            qd_batch_loop(todo.size(), todo.size() >= qd_par_rays, nullptr, [&](size_t i)
                          {
                          const arma::uword g = todo[i];
                          qd_named("Site '" + L.tx.name[S.site_nodes[groups[g].site][0]] + "', conf '" + K.conf_names[groups[g].conf] + "': ", [&]
                                   { f(g, ls[g], pos[g]); }); });
        }

        // Rays of the links 'sel' in this order, [n_out][1 or n_freq]
        std::vector<std::vector<quadriga_lib::gbsm_rays>> rays(const std::vector<arma::uword> &sel, bool scatterers)
        {
            std::vector<std::vector<quadriga_lib::gbsm_rays>> out(sel.size());
            for_groups(sel, [&](arma::uword g, const std::vector<arma::uword> &ls, const std::vector<arma::uword> &pos)
                       { group_rays(g, ls, pos, scatterers, out); });
            return out;
        }

        // Large-scale parameters of the links 'sel' in this order, [n_out, n_freq, 8]
        arma::cube lsp(const std::vector<arma::uword> &sel)
        {
            arma::cube out(sel.size(), n_freq, 8);
            for_groups(sel, [&](arma::uword g, const std::vector<arma::uword> &ls, const std::vector<arma::uword> &pos)
                       {
                       arma::mat rx, rnd;
                       arma::u32_vec fl;
                       arma::cube x;
                       group_lsp(g, ls, rx, fl, rnd, x);
                       for (size_t j = 0; j < ls.size(); ++j)
                           out.row(pos[j]) = x.row(j); });
            return out;
        }

        // Link gain [n_snap or 1, n_freq] and K-factor ratio of link l at the Tx and Rx positions T, R [3, n] (virtual Tx)
        void link_gain(arma::uword l, const arma::mat &T, const arma::mat &R, arma::mat &gain, arma::mat &kfr)
        {
            const arma::uword g = group[l];
            const grp &G = groups[g];
            const qd_conf &c = confs[G.conf];
            const arma::uword n = R.n_cols;
            const arma::vec &fc = L.center_freq;
            const arma::mat A = arma::join_rows(G.tx, T), B = arma::join_rows(rx0(l), R); // Segment start, then the snapshots
            const arma::u32_vec fl(n + 1, arma::fill::value(floor_id[l]));
            arma::mat rnd, sf;
            rnd = quadriga_lib::gbsm_draw(G.sp, "lsf", groups[g].lsf, A, B, qd_flags({{"dual", dual[G.site] != 0}}), -1,
                                          groups[g].lsf_rot, K.sos_preset, fl);
            const arma::vec he(n + 1, arma::fill::value(rnd(0, 10))); // hE held at the segment start
            const arma::mat pl = quadriga_lib::path_loss(c.pl, c.pp, G.sp, fc, A, B, &sf, qd ? arma::vec(n + 1, arma::fill::value(d2d_in[l])) : arma::vec(), he);
            arma::cube lsp;
            lsp = quadriga_lib::lsp_generate(G.sp, fc, A, B, rnd, sf);
            arma::mat loss;
            const arma::uword t = K.i_rx[l];
            const qd_family *f = term_fam[t];
            const int io = K.indoor[l];
            if (f != nullptr && scen[l].has_o2i() && io >= 1)
            {
                arma::mat x(n + 1, 4);
                for (arma::uword i = 0; i <= n; ++i)
                    x.row(i) = K.o2i_rnd.row(t);
                // The deviation of a building UT follows its field to the moved positions; that of a car UT is drawn once per
                // UT (TR 38.901 eq. 7.4-4) at the first row of the terminal, where o2i_rnd was drawn
                arma::mat xy;
                std::vector<arma::uword> moved; // positions other than the first row of the terminal
                const arma::uword r0 = seg[t][0];
                for (arma::uword i = 1; i <= n && io != 2; ++i)
                    if (B(0, i) != L.rx.pos(0, r0) || B(1, i) != L.rx.pos(1, r0))
                        moved.push_back(i);
                if (!moved.empty())
                {
                    xy.set_size(moved.size(), 2);
                    for (size_t j = 0; j < moved.size(); ++j)
                        xy(j, 0) = B(0, moved[j]), xy(j, 1) = B(1, moved[j]);
                    const arma::vec dev = qd_layout::o2i_field(K.seed, f->name, qd_layout::s_o2i_dev, xy);
                    for (size_t j = 0; j < moved.size(); ++j)
                        x(moved[j], 3) = dev[j];
                }
                if (io == 2)
                    loss = quadriga_lib::o2i_loss(fc, x, {"car"}, arma::vec{1.0}, 0.0);
                else
                {
                    const arma::uword m = std::min((arma::uword)K.o2i_model[t], (arma::uword)f->o2i_models.size() - 1);
                    loss = quadriga_lib::o2i_loss(fc, x, {f->o2i_models[m]}, arma::vec{1.0}, qd_d2d_in_max(*f, io));
                }
            }
            gain.set_size(n, n_freq), kfr.set_size(n, n_freq);
            for (arma::uword k = 0; k < n_freq; ++k)
                for (arma::uword i = 0; i < n; ++i)
                {
                    gain(i, k) = -pl(i + 1, k) - (loss.is_empty() ? 0.0 : loss(i + 1, k)) + 10.0 * std::log10(lsp(i + 1, k, 2));
                    kfr(i, k) = lsp(i + 1, k, 1) / lsp(0, k, 1);
                }
        }
    };

    // The array of node i of a side at frequency k: inner entry k of its antenna, entry 0 of one for all bands, or the
    // generic antenna for a node without antenna and for an antenna that is not evaluated. An antenna spaced in wavelengths
    // that is not evaluated throws: its size in meters is not defined; so does one with a grip, whose loss the generic
    // antenna would drop
    const quadriga_lib::arrayant<double> *qd_array(const quadriga_lib::layout &L, const quadriga_lib::layout_nodes &N, const char *side, arma::uword i,
                                                   arma::uword k, const std::vector<quadriga_lib::arrayant<double>> &xpol)
    {
        const arma::uword a = N.i_antenna[i];
        if (a == 0)
            return &xpol[k];
        if (!L.antenna.empty() && !L.antenna[a - 1].empty())
        {
            const auto &v = L.antenna[a - 1];
            const quadriga_lib::arrayant<double> &A = v.size() == 1 ? v[0] : v[k];
            if (A.n_elements() != 0)
                return &A;
        }
        if (!L.antenna_args.empty() && !L.antenna_args[a - 1].empty())
        {
            const auto &lines = L.antenna_args[a - 1];
            const std::string &line = lines.size() == 1 ? lines[0] : lines[k];
            const unsigned spaced = qd_layout::t_ula | qd_layout::t_3gpp;
            const qd_layout::antenna_cells cells = line.empty() ? qd_layout::antenna_cells() : qd_layout::parse_antenna_line(line, L.antenna_cols);
            const std::string who = std::string(side) + " node '" + N.name[i] + "' (sector " + std::to_string(N.sector[i]) + "): its antenna ";
            if (qd_layout::antenna_type_mask(cells[qd_layout::c_antenna - qd_layout::c_center_freq]) & spaced)
                throw std::invalid_argument(who + "is spaced in wavelengths and not evaluated; call 'eval_antennas' of the layout.");
            if (qd_layout::has_grip(cells))
                throw std::invalid_argument(who + "has a grip loss and is not evaluated; call 'eval_antennas' of the layout.");
        }
        return &xpol[k];
    }

    // Name of a node in a channel name: "<name>:<sector>", without the sector if all sectors of the side are 0
    std::string qd_node_name(const quadriga_lib::layout_nodes &N, arma::uword i)
    {
        return arma::any(N.sector != 0) ? N.name[i] + ":" + std::to_string(N.sector[i]) : N.name[i];
    }

    // Size limits of the parallel loops, measured (one thread vs. 32, idle machine): a channel costs about 1.2 ms (2x at 4
    // channels), the link gain of a link 0.1 to 0.7 ms (far above 20 us per item); the ray generation of a group 55 ms with
    // the parallel loops inside the GBSM functions, which a parallel loop over the groups switches off (2x at 4 groups)
    constexpr size_t qd_par_channels = 4; // Channels
    constexpr size_t qd_par_links = 2;    // Links of the link gain

    // One channel link: Tx node, Rx node and the positions (in the list of propagation links of a call) of its propagation
    // links, one per segment of the track, in segment order
    struct qd_item
    {
        arma::uword tx, rx;
        std::vector<arma::uword> j;
    };

    // The linked pairs, 1 at [site * n_term + terminal]: those of 'pairing' (empty: all); with 'i_tx_node' (Tx node per
    // terminal, empty = all) only the pair of each terminal with the site of its Tx node, which must be one of its pairs;
    // with 'all' the pairs stay and 'i_tx_node' is only checked
    std::vector<char> qd_pairs(const qd_pipe &P, const arma::uvec &i_tx_node, bool all)
    {
        const quadriga_lib::layout &L = P.L;
        const size_t n_site = P.S.n_site, n_term = P.S.n_term;
        std::vector<char> pair(n_site * n_term, L.pairing.is_empty() ? 1 : 0);
        for (arma::uword p = 0; p < L.pairing.n_cols; ++p)
            pair[L.pairing(0, p) * n_term + L.pairing(1, p)] = 1;
        if (i_tx_node.is_empty())
            return pair;
        if (i_tx_node.n_elem != n_term)
            throw std::invalid_argument("Input 'i_tx_node' must be empty or have one entry per Rx terminal.");
        for (size_t t = 0; t < n_term; ++t)
        {
            if (i_tx_node[t] >= L.tx.n_node())
                throw std::invalid_argument("Entry " + std::to_string(t) + ": Input 'i_tx_node' must be the index of a Tx node.");
            const size_t s_tx = P.S.site_of_tx[i_tx_node[t]];
            bool any = false;
            for (size_t s = 0; s < n_site; ++s)
            {
                char &linked = pair[s * n_term + t];
                any = any || linked;
                linked = linked && (all || s == s_tx);
            }
            if (any && !pair[s_tx * n_term + t])
                throw std::invalid_argument("Terminal '" + L.rx.name[P.S.term_nodes[t][0]] + "': 'pairing' of the layout does not link it to the site '" +
                                            L.tx.name[i_tx_node[t]] + "' of its Tx node in 'i_tx_node'.");
        }
        return pair;
    }

    // The channel links of the propagation links 'sel' of the pairs 'pair' (from qd_pairs, with the same 'i_tx_node'; empty
    // for "all"), in canonical order: Rx node, then Tx node
    std::vector<qd_item> qd_items(const qd_pipe &P, const std::vector<arma::uword> &sel, const std::vector<char> &pair, const arma::uvec &i_tx_node)
    {
        std::map<std::pair<arma::uword, arma::uword>, std::vector<arma::uword>> pairs; // (site, terminal) -> propagation links
        for (size_t j = 0; j < sel.size(); ++j)
        {
            const arma::uword s = P.K.i_tx[sel[j]], u = P.K.i_rx[sel[j]];
            if (pair[s * P.S.n_term + u])
                pairs[{s, u}].push_back((arma::uword)j);
        }
        std::vector<qd_item> items;
        for (auto &kv : pairs)
        {
            std::sort(kv.second.begin(), kv.second.end(), [&](arma::uword a, arma::uword b)
                      { return P.K.i_segment[sel[a]] < P.K.i_segment[sel[b]]; });
            for (arma::uword r : P.S.term_nodes[kv.first.second])
                for (arma::uword t : P.S.site_nodes[kv.first.first])
                    if (i_tx_node.is_empty() || t == i_tx_node[kv.first.second])
                        items.push_back({t, r, kv.second});
        }
        std::sort(items.begin(), items.end(), [](const qd_item &a, const qd_item &b)
                  { return a.rx != b.rx ? a.rx < b.rx : a.tx < b.tx; });
        return items;
    }

    // Checks the entries of 'rays': 1 or n_freq objects per link with the frequencies of the layout
    void qd_check_rays(const quadriga_lib::layout &L, const std::vector<std::vector<quadriga_lib::gbsm_rays>> &rays)
    {
        const arma::uword n_freq = L.center_freq.n_elem;
        for (size_t j = 0; j < rays.size(); ++j)
        {
            const auto &r = rays[j];
            if (r.size() != 1 && r.size() != n_freq)
                throw std::invalid_argument("Entry " + std::to_string(j) + ": Input 'rays' must have 1 or n_freq objects per link.");
            for (size_t k = 0; k < r.size(); ++k)
            {
                const bool one = r.size() == 1;
                const arma::uword nf = one ? n_freq : 1;
                bool ok = r[k].center_freq.n_elem == nf;
                for (arma::uword i = 0; ok && i < nf; ++i)
                    ok = qd_layout::same_freq(r[k].center_freq[i], L.center_freq[one ? i : k]);
                if (!ok)
                    throw std::invalid_argument("Entry " + std::to_string(j) + ": The frequencies of 'rays' do not match 'center_freq' of the layout.");
            }
        }
    }

    // Blockage screens of a layout (TR 38.901 clause 7.6.4.2, model B): the loss [n_ray, n_freq] in [dB] of the screens at
    // their positions at 'time' that are within their range of the terminal R; screen_loss with the LBS as source where
    // 'lbs' is given, else the plane wave
    arma::mat qd_screen_loss(const quadriga_lib::layout_screens &S, double time, const arma::vec &fc, const arma::vec &T, const arma::vec &R,
                             const arma::vec &aoa, const arma::vec &eoa, const arma::u32_vec &path_type, const arma::mat *lbs)
    {
        const arma::uword n = S.n_screen();
        std::vector<arma::uword> act;
        arma::mat P(3, n);
        for (arma::uword s = 0; s < n; ++s)
        {
            const double d = S.speed.is_empty() ? 0.0 : S.speed[s] * time, az = S.direction.is_empty() ? 0.0 : S.direction[s];
            P(0, s) = S.pos(0, s) + d * std::cos(az), P(1, s) = S.pos(1, s) + d * std::sin(az), P(2, s) = S.pos(2, s);
            if (S.range.is_empty() || std::hypot(std::hypot(P(0, s) - R[0], P(1, s) - R[1]), P(2, s) - R[2]) <= S.range[s])
                act.push_back(s);
        }
        if (act.empty())
            return arma::mat(aoa.n_elem, fc.n_elem, arma::fill::zeros);
        const arma::uvec a(act);
        return quadriga_lib::screen_loss(fc, T, R, aoa, eoa, arma::mat(P.cols(a)), arma::mat(S.size.cols(a)), path_type,
                                         lbs != nullptr ? *lbs : arma::mat());
    }

    // Self-blocking region [4] in [rad] of the Rx node 'i' by the grip of its antenna (TR 38.901 Table 7.6.4.1-1, elevation
    // = 90° - zenith): grip 1 (one hand) and 3 (head and one hand): portrait; otherwise (dual hand, no grip): landscape.
    // The grip is the cell of the antenna line, else the name "3gpp-ut-grip<g>" of the array
    arma::vec qd_self_region(const quadriga_lib::layout &L, arma::uword i)
    {
        const double deg = arma::datum::pi / 180.0;
        const arma::vec portrait = {260.0 * deg, -10.0 * deg, 120.0 * deg, 80.0 * deg}, landscape = {40.0 * deg, -20.0 * deg, 160.0 * deg, 75.0 * deg};
        const arma::u32 e = L.rx.i_antenna.is_empty() ? 0 : L.rx.i_antenna[i];
        int grip = -1;
        if (e > 0 && e <= L.antenna_args.size() && !L.antenna_args[e - 1].empty() && !L.antenna_args[e - 1][0].empty())
        {
            const std::string g = qd_layout::parse_antenna_line(L.antenna_args[e - 1][0], L.antenna_cols)[(size_t)(qd_layout::c_grip - qd_layout::c_center_freq)];
            double v = 0.0;
            if (!g.empty() && qd_csv::parse_number(g, v) == qd_csv::number_status::ok)
                grip = (int)v;
        }
        else if (e > 0 && e <= L.antenna.size() && !L.antenna[e - 1].empty())
        {
            const std::string &n = L.antenna[e - 1][0].name;
            if (n.size() == 13 && n.compare(0, 12, "3gpp-ut-grip") == 0 && n[12] >= '0' && n[12] <= '3')
                grip = n[12] - '0';
        }
        return (grip == 1 || grip == 3) ? portrait : landscape;
    }

    // Blockage model A of a propagation link (TR 38.901 clause 7.6.4.1): the values of its terminal, the seed and field
    // state of blockers_at and the self-blocking region; empty members = none
    struct qd_blk_link
    {
        arma::vec v, self;
        std::string state;
        arma::sword seed = -1;
        bool on() const { return !v.is_empty() || !self.is_empty(); }
    };
    qd_blk_link qd_blk_of(const qd_pipe &P, arma::uword l)
    {
        const quadriga_lib::layout &L = P.L;
        const quadriga_lib::layout_links &K = P.K;
        qd_blk_link B;
        const arma::uword t = K.i_rx[l];
        if (!K.blockage.is_empty())
        {
            B.state = P.blk_state[l], B.seed = K.seed;
            B.v = qd_layout::blockage_values(K.blockage, P.blk_fam[t] != nullptr ? P.blk_fam[t]->name : std::string(), B.state != "out");
        }
        if (K.selfblock)
            B.self = qd_self_region(L, P.S.term_nodes[t][0]);
        return B;
    }

    // Blocker regions [5, n_blocker, n] of a link at the terminal positions R [3, n] and times ([n], [1] or empty)
    arma::cube qd_blk_regions(const qd_blk_link &B, const arma::mat &R, const arma::vec &time)
    {
        if (B.v.is_empty())
            return arma::cube();
        return qd_layout::blockers_at(B.seed, B.v, B.state, arma::mat(R.rows(0, 1).t()), time);
    }

    // The loss of blockage model A [n_ray] at one frequency: LOS rays arrive from the Tx; with scatterers ('lbs'), the
    // source distance is that of the last-bounce scatterer, for LOS that of the Tx; without, the plane wave of the TR
    arma::mat qd_blk_loss(const qd_blk_link &B, const arma::mat &blk, double heading, const arma::vec &fc, const arma::vec &T, const arma::vec &R,
                          const arma::vec &aoa_in, const arma::vec &eoa_in, const arma::u32_vec &path_type, const arma::mat *lbs)
    {
        const arma::uword n = aoa_in.n_elem;
        arma::vec aoa = aoa_in, eoa = eoa_in, src;
        const double dx = T[0] - R[0], dy = T[1] - R[1], dz = T[2] - R[2], dT = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (lbs != nullptr)
            src.set_size(n);
        for (arma::uword i = 0; i < n; ++i)
        {
            const bool los = path_type.n_elem == n && path_type[i] == 0;
            if (los && dT > 0.0)
                aoa[i] = std::atan2(dy, dx), eoa[i] = std::asin(std::max(-1.0, std::min(1.0, dz / dT)));
            if (lbs != nullptr)
            {
                const double d = los ? dT : arma::norm(lbs->col(i) - R);
                src[i] = std::max(d, 1e-12);
            }
        }
        return quadriga_lib::blocker_loss(fc, aoa, eoa, blk, B.self, heading, src);
    }

    // The loss of the screens and of blockage model A for qd_gbsm_channel at one frequency; per snapshot of the call: the
    // time [n_snap] or [1] (screens), the heading of the terminal [n_snap] or [1] (self-blocking) and the blocker regions
    // [5, n_blocker, n_snap or 1]
    struct qd_layout_hook : qd_ray_loss_hook
    {
        const quadriga_lib::layout_screens &S;
        const qd_blk_link &B;
        const arma::vec fc, time, heading;
        const arma::cube &blk; // the caller keeps it for the call
        qd_layout_hook(const quadriga_lib::layout_screens &S, const qd_blk_link &B, double fc, const arma::vec &time, const arma::vec &heading, const arma::cube &blk)
            : S(S), B(B), fc{fc}, time(time.is_empty() ? arma::vec{0.0} : time), heading(heading.is_empty() ? arma::vec{0.0} : heading), blk(blk) {}
        bool active() const { return S.n_screen() != 0 || B.on(); }
        void loss(arma::uword t, const arma::vec &T, const arma::vec &R, const arma::vec &aoa, const arma::vec &eoa,
                  const arma::u32_vec &path_type, const arma::mat *lbs, arma::vec &loss_dB) const override
        {
            if (S.n_screen() != 0)
                loss_dB = qd_screen_loss(S, time[time.n_elem == 1 ? 0 : t], fc, T, R, aoa, eoa, path_type, lbs).col(0);
            else
                loss_dB.zeros(aoa.n_elem);
            if (B.on())
                loss_dB += qd_blk_loss(B, blk.n_slices == 0 ? arma::mat() : arma::mat(blk.slice(blk.n_slices == 1 ? 0 : t)),
                                       heading[heading.n_elem == 1 ? 0 : t], fc, T, R, aoa, eoa, path_type, lbs).col(0);
        }
    };

    // Time in [s] of each snapshot of a link [n_snap] for moving screens: 'times' if given, else the time of the row of the
    // terminal (of the Tx node when only the Tx moves), 0 for a node without row times
    arma::vec qd_snap_times(const quadriga_lib::layout &L, arma::uword nt, arma::uword nr, const arma::vec &times, const arma::uvec &i_rx_row,
                            const arma::uvec &i_tx_row, bool tx_track)
    {
        if (!times.is_empty())
            return times;
        const arma::uvec &rows = tx_track ? i_tx_row : i_rx_row;
        const quadriga_lib::layout_nodes &N = tx_track ? L.tx : L.rx;
        const arma::uword node = tx_track ? nt : nr;
        const arma::vec rt = qd_row_times(N, node);
        arma::vec ts(rows.n_elem);
        for (arma::uword s = 0; s < rows.n_elem; ++s)
            ts[s] = rt[rows[s] - N.offset[node]];
        return ts;
    }

    // Stage 3 for the channel links 'items' of the propagation links 'sel' with their rays; channels [n_freq * n_item],
    // frequency slowest; 'link0' [n_item]: the propagation link (entry of 'sel') of the first segment with snapshots
    std::vector<quadriga_lib::channel<double>> qd_channels(qd_pipe &P, const std::vector<std::vector<quadriga_lib::gbsm_rays>> &rays,
                                                           const std::vector<arma::uword> &sel, const std::vector<qd_item> &items, const arma::vec &times,
                                                           const std::string &output, const std::string &mobility, bool oxygen, bool absolute,
                                                           double overlap, bool pathloss, std::vector<arma::uword> &link0)
    {
        const quadriga_lib::layout &L = P.L;
        const quadriga_lib::layout_links &K = P.K;
        const arma::uword n_freq = P.n_freq;
        if (rays.size() != sel.size())
            throw std::invalid_argument("Input 'rays' must have one entry per link of 'i_link'.");
        qd_check_rays(L, rays);
        for (arma::uword k = 0; k < times.n_elem; ++k)
            if (!std::isfinite(times[k]))
                throw std::invalid_argument("Input 'times' must be finite.");

        // The arrays of the nodes in use (serial: an antenna that is not evaluated may throw)
        std::vector<quadriga_lib::arrayant<double>> xpol(n_freq), iso(n_freq);
        for (arma::uword k = 0; k < n_freq; ++k)
            xpol[k] = quadriga_lib::generate_antenna<double>("xpol", NAN, L.center_freq[k]), iso[k] = quadriga_lib::generate_antenna<double>("iso", NAN, L.center_freq[k]);
        std::vector<const quadriga_lib::arrayant<double> *> atx(L.tx.n_node() * n_freq, nullptr), arx(L.rx.n_node() * n_freq, nullptr);
        for (const qd_item &it : items)
            for (arma::uword k = 0; k < n_freq; ++k)
            {
                if (atx[it.tx * n_freq + k] == nullptr)
                    atx[it.tx * n_freq + k] = qd_array(L, L.tx, "Tx", it.tx, k, xpol);
                if (arx[it.rx * n_freq + k] == nullptr)
                    arx[it.rx * n_freq + k] = qd_array(L, L.rx, "Rx", it.rx, k, xpol);
            }

        // Positions per propagation link over all snapshots, and the snapshots [own0, own1) of its segment
        const size_t n_sel = sel.size();
        std::vector<arma::mat> T(n_sel), R(n_sel), G(n_sel), KF(n_sel);
        std::vector<arma::vec> TS(n_sel), HD(n_sel); // Snapshot times for moving screens and blockers, heading of the terminal
        std::vector<qd_blk_link> BL(n_sel);          // Blockage model A per link
        std::vector<arma::cube> BK(n_sel);           // Its blocker regions per snapshot
        std::vector<arma::uword> own0(n_sel, 0), own1(n_sel, 0), first(n_sel, 0), last(n_sel, 0), n_lead(n_sel, 0);
        std::vector<char> used(n_sel, 0);
        for (const qd_item &it : items)
            for (arma::uword j : it.j)
                used[j] = 1;
        qd_batch_loop(n_sel, n_sel >= qd_par_links, nullptr, [&](size_t j)
                      {
                      if (!used[j])
                          return;
                      const arma::uword l = sel[j], t = K.i_rx[l], nt = P.S.site_nodes[K.i_tx[l]][0], nr = P.S.term_nodes[t][0];
                      arma::mat o;
                      arma::uvec i_row, i_tx_row;
                      quadriga_lib::sample_track(L.tx, nt, times, T[j], o, &i_tx_row);
                      quadriga_lib::sample_track(L.rx, nr, times, R[j], o, &i_row);
                      BL[j] = qd_blk_of(P, l);
                      if (L.screens.n_screen() != 0 || !BL[j].v.is_empty())
                          TS[j] = qd_snap_times(L, nt, nr, times, i_row, i_tx_row, R[j].n_cols == 1 && T[j].n_cols > 1);
                      if (!BL[j].self.is_empty())
                          HD[j] = o.row(2).t();
                      if (T[j].n_cols != R[j].n_cols)
                      {
                          if (T[j].n_cols == 1)
                              T[j] = arma::repmat(T[j], 1, R[j].n_cols);
                          else if (R[j].n_cols == 1)
                              R[j] = arma::repmat(R[j], 1, T[j].n_cols), i_row = arma::repmat(i_row, R[j].n_cols, 1), HD[j] = arma::repmat(HD[j], R[j].n_cols, 1);
                          else
                              throw std::invalid_argument("Channel '" + qd_node_name(L.tx, nt) + "_" + qd_node_name(L.rx, nr) + "': the Tx and the Rx track have " +
                                                          std::to_string(T[j].n_cols) + " and " + std::to_string(R[j].n_cols) +
                                                          " rows; give 'times' or tracks with equal row counts.");
                      }
                      T[j].row(0) += P.img(0, l), T[j].row(1) += P.img(1, l);
                      const std::vector<arma::uword> &st = P.seg[t];
                      own1[j] = R[j].n_cols;
                      if (st.size() > 1) // the snapshots whose row is in the segment, in one run
                      {
                          const arma::uword k = K.i_segment[l], a = st[k], b = k + 1 < st.size() ? st[k + 1] : (arma::uword)-1;
                          own0[j] = own1[j] = 0;
                          bool found = false;
                          for (arma::uword s = 0; s < i_row.n_elem; ++s)
                          {
                              const bool in = i_row[s] >= a && i_row[s] < b;
                              if (in && found && own1[j] != s)
                                  throw std::invalid_argument("Terminal '" + L.rx.name[nr] + "': the snapshots of a segment are not consecutive; a track with several segments needs increasing 'times'.");
                              if (in)
                                  own0[j] = found ? own0[j] : s, own1[j] = s + 1, found = true;
                          }
                      } });

        // The segments of each channel link with snapshots: the ramp between two segments has n_r = round(overlap n) snapshots,
        // n the snapshots of the shorter one, centered on the first snapshot of the new segment (floor(n_r / 2) before it);
        // each segment also covers the ramp snapshots of its neighbors, [first, last)
        link0.assign(items.size(), 0);
        for (size_t i = 0; i < items.size(); ++i)
        {
            const qd_item &it = items[i];
            long long prev = -1;
            for (arma::uword j : it.j)
            {
                if (own1[j] == own0[j])
                    continue;
                if (prev < 0)
                    link0[i] = sel[j];
                first[j] = own0[j], last[j] = own1[j];
                if (prev >= 0)
                {
                    const arma::uword p = (arma::uword)prev;
                    if (own1[p] != own0[j]) // segments between them have no snapshots
                        throw std::invalid_argument("Channel '" + qd_node_name(L.tx, it.tx) + "_" + qd_node_name(L.rx, it.rx) +
                                                    "': the selected segments of a track and their snapshots must be consecutive.");
                    const arma::uword n_r = (arma::uword)std::floor(overlap * (double)std::min(own1[p] - own0[p], own1[j] - own0[j]) + 0.5);
                    first[j] = own0[j] - n_r / 2, last[p] = own1[p] + (n_r - n_r / 2), n_lead[j] = n_r;
                }
                prev = (long long)j;
            }
            if (prev < 0)
                throw std::invalid_argument("Channel '" + qd_node_name(L.tx, it.tx) + "_" + qd_node_name(L.rx, it.rx) + "': no snapshot is in its selected segments.");
        }

        // Link gain per propagation link over its snapshots
        std::vector<arma::uword> need;
        for (size_t j = 0; j < n_sel; ++j)
            if (used[j])
                need.push_back(sel[j]);
        P.prepare(need);
        for (arma::uword l : need)
            P.lsf(P.group[l]);
        qd_batch_loop(n_sel, n_sel >= qd_par_links, nullptr, [&](size_t j)
                      {
                      if (!used[j] || own1[j] == own0[j])
                          return;
                      const arma::uword l = sel[j];
                      if (first[j] != 0 || last[j] != R[j].n_cols)
                      {
                          if (TS[j].n_elem == R[j].n_cols)
                              TS[j] = TS[j].subvec(first[j], last[j] - 1);
                          if (HD[j].n_elem == R[j].n_cols)
                              HD[j] = HD[j].subvec(first[j], last[j] - 1);
                          T[j] = T[j].cols(first[j], last[j] - 1), R[j] = R[j].cols(first[j], last[j] - 1);
                      }
                      BK[j] = qd_blk_regions(BL[j], R[j], TS[j]);
                      auto fixed = [](const arma::mat &X)
                      {
                          for (arma::uword i = 1; i < X.n_cols; ++i)
                              if (X(0, i) != X(0, 0) || X(1, i) != X(1, 0) || X(2, i) != X(2, 0))
                                  return false;
                          return true;
                      };
                      if (fixed(T[j]) && fixed(R[j])) // A link whose ends do not move needs one evaluation
                          P.link_gain(l, T[j].col(0), R[j].col(0), G[j], KF[j]);
                      else
                          P.link_gain(l, T[j], R[j], G[j], KF[j]);
                      if (!pathloss) // The K-factor ratio stays: it belongs to the rays, not to the link gain
                          G[j].zeros(); });

        // Channels; a channel link with several segments: one channel per segment, joined by the cross-fade of
        // crossfade_segments with the ray statistics of the ramps from isotropic arrays. "phase":
        // each segment with the requested delays (its paths relative to its own LOS); "drift": absolute delays, then minus
        // the LOS delay at the snapshot positions (equal to the per-segment form, and one reference for empty tap slots)
        const size_t n_item = items.size(), n_out = n_item * n_freq;
        std::vector<quadriga_lib::channel<double>> out(n_out);
        qd_batch_loop(n_out, n_out >= qd_par_channels, nullptr, [&](size_t c)
                      {
                      const arma::uword k = (arma::uword)(c / n_item);
                      const qd_item &it = items[c % n_item];
                      const std::string name = qd_node_name(L.tx, it.tx) + "_" + qd_node_name(L.rx, it.rx);
                      qd_named("Channel '" + name + "': ", [&]
                               {
                                   arma::mat pos, otx, orx;
                                   quadriga_lib::sample_track(L.tx, it.tx, times, pos, otx);
                                   quadriga_lib::sample_track(L.rx, it.rx, times, pos, orx);
                                   std::vector<arma::uword> chain;
                                   for (arma::uword j : it.j)
                                       if (own1[j] > own0[j])
                                           chain.push_back(j);
                                   const bool merge = chain.size() > 1, taps = output == "taps";
                                   const size_t n_q = chain.size();
                                   std::vector<quadriga_lib::channel<double>> parts(n_q), st(merge ? n_q : 0), st0(st.size());
                                   const quadriga_lib::gbsm_rays &ray0 = rays[chain[0]].size() == n_freq ? rays[chain[0]][k] : rays[chain[0]][0];
                                   const bool drift = mobility == "drift" || (mobility == "auto" && ray0.method == "quadriga");
                                   // Ray sets shared by all frequencies: the fade orders of frequency 0, so that the clusters fade in the
                                   // same order in all bands
                                   bool shared = merge && k != 0;
                                   for (arma::uword j : chain)
                                       shared = shared && rays[j].size() != n_freq;
                                   arma::uvec n_ov(n_q, arma::fill::zeros), t0(n_q, arma::fill::zeros), t0o(n_q, arma::fill::zeros);
                                   for (size_t q = 0; q < n_q; ++q)
                                   {
                                       const arma::uword j = chain[q], a = first[j], b = last[j] - 1;
                                       const arma::mat ot = otx.n_cols == 1 ? otx : otx.cols(a, b), orr = orx.n_cols == 1 ? orx : orx.cols(a, b);
                                       const auto &r = rays[j];
                                       const quadriga_lib::gbsm_rays &ray = r.size() == n_freq ? r[k] : r[0];
                                       const arma::uword i_freq = r.size() == n_freq ? 0 : k;
                                       const bool abs_delays = absolute || (merge && drift);
                                       const double fc = L.center_freq[k];
                                       const qd_layout_hook hp(L.screens, BL[j], fc, TS[j], HD[j], BK[j]);
                                       const bool scr = hp.active();
                                       parts[q] = qd_gbsm_channel(
                                               *atx[it.tx * n_freq + k], *arx[it.rx * n_freq + k], ray,
                                               qd_flags({{"rays", !taps}, {"phase", mobility == "phase"}, {"drift", mobility == "drift"}, {"oxygen", oxygen}, {"absolute", abs_delays}}),
                                               i_freq, G[j].col(k), T[j], R[j], ot, orr, KF[j].col(k), {}, scr ? &hp : nullptr);
                                       if (!merge)
                                           continue;
                                       // Ray statistics of the ramp snapshots with isotropic arrays (path gains, delays and angles
                                       // do not depend on the arrays), the same for both output forms, delays relative to the LOS unless
                                       // requested: the first n_lead of the segment, the last n_lead of the next
                                       const arma::uword S = b - a + 1, n_tr = q + 1 < n_q ? n_lead[chain[q + 1]] : 0;
                                       n_ov[q] = q == 0 ? 0 : n_lead[j], t0[q] = n_ov[q], t0o[q] = n_ov[q];
                                       arma::uvec idx(n_ov[q] + n_tr);
                                       for (arma::uword i = 0; i < n_ov[q]; ++i)
                                           idx[i] = i;
                                       for (arma::uword i = 0; i < n_tr; ++i)
                                           idx[n_ov[q] + i] = S - n_tr + i;
                                       if (idx.is_empty())
                                           continue;
                                       auto pick = [&idx](const arma::mat &M) { return M.n_cols == 1 ? M : arma::mat(M.cols(idx)); };
                                       auto pickv = [&idx](const arma::vec &v) { return v.n_elem <= 1 ? v : arma::vec(v.elem(idx)); };
                                       auto pickc = [&idx](const arma::cube &c)
                                       {
                                           if (c.n_slices <= 1)
                                               return c;
                                           arma::cube o(c.n_rows, c.n_cols, idx.n_elem);
                                           for (arma::uword i = 0; i < idx.n_elem; ++i)
                                               o.slice(i) = c.slice(idx[i]);
                                           return o;
                                       };
                                       const arma::vec ts = pickv(TS[j]), hd = pickv(HD[j]);
                                       const arma::cube bk = pickc(BK[j]);
                                       const qd_layout_hook hs(L.screens, BL[j], fc, ts, hd, bk), h0(L.screens, BL[j], L.center_freq[0], ts, hd, bk);
                                       st[q] = qd_gbsm_channel(
                                               iso[k], iso[k], ray,
                                               qd_flags({{"rays", true}, {"phase", mobility == "phase"}, {"drift", mobility == "drift"}, {"oxygen", oxygen}, {"absolute", absolute}}),
                                               i_freq, pickv(G[j].col(k)), pick(T[j]), pick(R[j]), pick(ot), pick(orr),
                                               pickv(KF[j].col(k)), {}, scr ? &hs : nullptr);
                                       if (shared)
                                           st0[q] = qd_gbsm_channel(
                                                   iso[0], iso[0], ray,
                                                   qd_flags({{"rays", true}, {"phase", mobility == "phase"}, {"drift", mobility == "drift"}, {"oxygen", oxygen}, {"absolute", absolute}}),
                                                   0, pickv(G[j].col(0)), pick(T[j]), pick(R[j]), pick(ot), pick(orr),
                                                   pickv(KF[j].col(0)), {}, scr ? &h0 : nullptr);
                                   }
                                   if (!merge)
                                   {
                                       out[c] = std::move(parts[0]);
                                       out[c].name = name;
                                       return;
                                   }
                                   std::vector<const quadriga_lib::channel<double> *> pd(n_q), ps(n_q), po(n_q);
                                   for (size_t q = 0; q < n_q; ++q)
                                       pd[q] = &parts[q], ps[q] = &st[q], po[q] = &st0[q];
                                   out[c] = qd_crossfade(pd, ps, shared ? &po : nullptr, t0, t0o, n_ov, taps);
                                   out[c].name = name;
                                   if (drift && !absolute)
                                       for (arma::uword i = 0; i < out[c].n_snap(); ++i)
                                           out[c].delay[i] -= arma::norm(out[c].rx_pos.col(i) - out[c].tx_pos.col(i)) / qd_speed_of_light;
                               }); });
        return out;
    }

    // Index of the channels [5, n_freq * n_item]: Tx node, Rx node, frequency, the propagation link 'link0' of the item and
    // the Tx node of the terminal of the Rx node in 'i_tx_node' (n_tx_node where it is empty)
    void qd_index(const qd_pipe &P, const std::vector<qd_item> &items, const std::vector<arma::uword> &link0, const arma::uvec &i_tx_node,
                  arma::umat *chan_ind)
    {
        if (chan_ind == nullptr)
            return;
        const size_t n_item = items.size();
        chan_ind->set_size(5, n_item * P.n_freq);
        for (size_t c = 0; c < n_item * P.n_freq; ++c)
        {
            const qd_item &it = items[c % n_item];
            arma::uword *col = chan_ind->colptr(c);
            col[0] = it.tx, col[1] = it.rx, col[2] = c / n_item, col[3] = link0[c % n_item];
            col[4] = i_tx_node.is_empty() ? P.L.tx.n_node() : i_tx_node[P.S.term_of_rx[it.rx]];
        }
    }

    // The links of an i_link argument: all, or the given ones without repetition
    std::vector<arma::uword> qd_selection(const quadriga_lib::uint_list &i_link, arma::uword n_link)
    {
        std::vector<arma::uword> sel;
        const arma::uvec &v = i_link.vec();
        if (v.is_empty())
        {
            sel.resize(n_link);
            for (arma::uword l = 0; l < n_link; ++l)
                sel[l] = l;
            return sel;
        }
        std::vector<char> seen(n_link, 0);
        for (arma::uword l : v)
        {
            if (l >= n_link)
                throw std::invalid_argument("Input 'i_link' has an index outside the links.");
            if (seen[l])
                throw std::invalid_argument("Input 'i_link' must not repeat a link.");
            seen[l] = 1;
            sel.push_back(l);
        }
        return sel;
    }

    // RSRP of Tx port p at snapshot s of a channel with one path per ray (output "rays"), linear: per Rx port the sum of
    // |h|^2 over the paths, the mean over the Rx ports (TR 36.873 eq. (8.1-1)). A channel statistic; 0 without Rx ports
    double qd_rsrp(const quadriga_lib::channel<double> &c, arma::uword p, arma::uword s = 0)
    {
        const arma::cx_cube &C = c.coeff[s];
        double sum = 0.0;
        for (arma::uword i = 0; i < C.n_slices; ++i)
            for (arma::uword r = 0; r < C.n_rows; ++r)
                sum += std::norm(C(r, p, i));
        return C.n_rows == 0 ? 0.0 : sum / (double)C.n_rows;
    }

    // Antenna gain of one unit-gain LOS path from the Tx position T to the Rx position R (get_channels_planar, Jones matrix
    // diag(1, -1) of TR 38.901 eq. (7.5-29)): the mean over the Rx ports of |h|^2 of Tx port p, linear
    double qd_los_gain(const quadriga_lib::arrayant<double> &ta, const quadriga_lib::arrayant<double> &ra, const arma::mat &T, const arma::mat &To,
                       const arma::mat &R, const arma::mat &Ro, double fc, arma::uword p)
    {
        const double dx = R(0, 0) - T(0, 0), dy = R(1, 0) - T(1, 0), dz = R(2, 0) - T(2, 0), dh = std::hypot(dx, dy);
        const arma::vec aod = {std::atan2(dy, dx)}, eod = {std::atan2(dz, dh)}, aoa = {std::atan2(-dy, -dx)}, eoa = {-eod[0]};
        arma::mat M(8, 1, arma::fill::zeros);
        M(0, 0) = 1.0, M(6, 0) = -1.0;
        arma::cx_cube C;
        arma::cube dl;
        quadriga_lib::get_channels_planar<double>(ta, ra, T, To, R, Ro, aod, eod, aoa, eoa, arma::vec{1.0}, arma::vec{std::sqrt(dh * dh + dz * dz)}, M,
                                                  C, dl, fc);
        double sum = 0.0;
        for (arma::uword r = 0; r < C.n_rows; ++r)
            sum += std::norm(C(r, p, 0));
        return C.n_rows == 0 ? 0.0 : sum / (double)C.n_rows;
    }

    // Size limits of the parallel evaluation of node pairs in attach_terminals (one thread vs. 32, the loop follows serial work,
    // so waking the threads costs about 0.3 ms): the LOS gain of a pair costs 4 us (generic antennas) to 23 us (32-element
    // panel), 2x at 32 pairs for the panel; the RSRP of a pair about 0.4 ms (full TR ray sets), 2x at 4 pairs
    constexpr size_t qd_par_attach_ls = 32;
    constexpr size_t qd_par_attach_rsrp = 4;
    // Links per batch of the rays that attach_terminals generates for "rsrp" without rays. UMa drop at 6 GHz (10,830 links in
    // 232 groups of 1 to 426 links), 32 threads: 5.4 s and a peak of 1.95 GB, against 5.2 s and 2.25 GB in one batch and
    // 5.9 s and 1.83 GB with 2048 links (batches of few groups leave threads idle); one thread: 0.29 GB, 0.52 GB in one batch
    constexpr size_t qd_attach_batch = 4096;
    // Positions [3, n] in the local coordinates of a QRT export: x and y minus the shift
    arma::mat qd_local(arma::mat X, const arma::vec &shift)
    {
        if (X.n_cols > 0)
            X.row(0) -= shift[0], X.row(1) -= shift[1];
        return X;
    }

    // The content of a QRT export besides the paths: origins, destinations with their CIRs, the paired links and the shift
    struct qd_export
    {
        arma::mat site_pos, site_ori;                     // Position and orientation (sector 0, else the first node) of each site, [3, n_site]
        std::vector<arma::mat> cir_pos, cir_ori;          // Rows of the first node of each terminal, [n_term] of [3, n_row]
        arma::u32_vec cir_offset;                         // First CIR of each terminal, [n_term]
        std::vector<std::string> dest_names;              // Terminal names, [n_term]
        std::vector<std::vector<arma::uword>> site_links; // Paired links of each site, terminal-major, [n_site]
        arma::vec shift;                                  // Centroid of the site and CIR positions in x and y, [2]
        arma::uword n_cir = 0;
    };

    // Checks of export_rays_qrt that need the pipeline, and the content of the file; throws before anything is written
    qd_export qd_export_setup(const qd_pipe &P, const std::vector<std::vector<quadriga_lib::gbsm_rays>> &rays)
    {
        const quadriga_lib::layout &L = P.L;
        const quadriga_lib::layout_links &K = P.K;
        const quadriga_lib::layout_nodes &TX = L.tx, &RX = L.rx;
        const qd_sides &S = P.S;
        const arma::uword n_link = K.n_link();
        const size_t n_site = S.n_site, n_term = S.n_term;
        if (!P.qd && P.n_freq != 1)
            throw std::invalid_argument("The method '" + K.method + "' exports one frequency, but 'center_freq' of the layout has " + std::to_string(P.n_freq) +
                                        "; use one layout per frequency, or 'quadriga'.");
        if (P.n_freq > 127)
            throw std::invalid_argument("A QRT file holds at most 127 frequencies, but 'center_freq' of the layout has " + std::to_string(P.n_freq) + ".");
        if (!L.wrap.is_empty())
            throw std::invalid_argument("Input 'layout' has wrap-around, which a QRT file cannot hold (an origin has one position, the wrap images of a site "
                                        "differ per terminal); clear 'wrap' and call 'init_link_states' again.");
        if (n_site == 0)
            throw std::invalid_argument("Input 'layout' has no Tx nodes.");
        if (n_term == 0)
            throw std::invalid_argument("Input 'layout' has no Rx nodes.");
        for (arma::uword i = 0; i < TX.n_node(); ++i)
            if (qd_site_moves(TX, i))
                throw std::invalid_argument("Tx node '" + TX.name[i] + "' (sector " + std::to_string(TX.sector[i]) +
                                            "): a QRT origin has one position; it must have one row and no speed.");
        std::vector<char> paired(n_site * n_term, L.pairing.is_empty() ? 1 : 0);
        for (arma::uword p = 0; p < L.pairing.n_cols; ++p)
            paired[L.pairing(0, p) * n_term + L.pairing(1, p)] = 1;
        std::vector<std::vector<arma::uword>> link(n_site * n_term); // The propagation links of each pair, one per segment
        for (arma::uword l = 0; l < n_link; ++l)
            link[K.i_tx[l] * n_term + K.i_rx[l]].push_back(l);

        qd_export E;
        E.site_pos.set_size(3, n_site), E.site_ori.set_size(3, n_site);
        for (size_t s = 0; s < n_site; ++s)
        {
            arma::uword i = S.site_nodes[s][0];
            for (arma::uword j : S.site_nodes[s])
                if (TX.sector[j] == 0)
                {
                    i = j;
                    break;
                }
            arma::mat pos, o;
            quadriga_lib::sample_track(TX, i, {}, pos, o);
            E.site_pos.col(s) = pos.col(0), E.site_ori.col(s) = o.col(0);
        }
        E.cir_pos.resize(n_term), E.cir_ori.resize(n_term), E.cir_offset.set_size(n_term), E.dest_names.resize(n_term), E.site_links.resize(n_site);
        for (size_t t = 0; t < n_term; ++t)
        {
            const arma::uword i = S.term_nodes[t][0];
            quadriga_lib::sample_track(RX, i, {}, E.cir_pos[t], E.cir_ori[t]);
            E.cir_offset[t] = (arma::u32)E.n_cir, E.dest_names[t] = RX.name[i];
            E.n_cir += E.cir_pos[t].n_cols;
            bool any = false;
            for (size_t s = 0; s < n_site; ++s)
            {
                if (!paired[s * n_term + t])
                    continue;
                any = true;
                const std::vector<arma::uword> &ls = link[s * n_term + t];
                bool at_site = ls.empty(); // co-located at the first row: no propagation link
                for (arma::uword r = 0; r < E.cir_pos[t].n_cols && !at_site; ++r)
                    at_site = arma::norm(E.cir_pos[t].col(r) - E.site_pos.col(s)) <= 1.0e-4;
                if (at_site)
                    throw std::invalid_argument("Terminal '" + RX.name[i] + "' has a row at the position of site '" + TX.name[S.site_nodes[s][0]] +
                                                "'; a CIR needs a LOS path of non-zero length.");
                E.site_links[s].insert(E.site_links[s].end(), ls.begin(), ls.end());
            }
            if (!any)
                throw std::invalid_argument("Terminal '" + RX.name[i] + "' has no site in 'pairing': each QRT destination needs the CIRs of at least one origin.");
        }
        if (!rays.empty())
        {
            if (rays.size() != n_link)
                throw std::invalid_argument("Input 'rays' must be empty or hold the rays of all links of the layout (from 'generate_rays').");
            for (size_t j = 0; j < rays.size(); ++j)
                if (rays[j].size() != 1)
                    throw std::invalid_argument("Entry " + std::to_string(j) + ": Input 'rays' must hold one object with all frequencies per link.");
            qd_check_rays(L, rays);
        }
        E.shift = arma::sum(E.site_pos.rows(0, 1), 1);
        for (const arma::mat &X : E.cir_pos)
            E.shift += arma::sum(X.rows(0, 1), 1);
        E.shift /= (double)(n_site + E.n_cir);
        return E;
    }

    // The paths of the CIRs of one link for qrt_file_append: per row of its segment the link gain and K-factor ratio of
    // stage 3, ssf_paths ("drift") in the coordinates of the layout, qrt_paths_from_scatterers in local coordinates
    std::vector<quadriga_lib::path> qd_export_link(qd_pipe &P, const qd_export &E, arma::uword l, const quadriga_lib::gbsm_rays &rays)
    {
        const arma::uword t = P.K.i_rx[l], k = P.K.i_segment[l], off = P.L.rx.offset[P.S.term_nodes[t][0]];
        const std::vector<arma::uword> &st = P.seg[t];
        const arma::uword r0 = st[k] - off, r1 = k + 1 < st.size() ? st[k + 1] - off : E.cir_pos[t].n_cols; // rows of the segment
        const quadriga_lib::gbsm_rays *r = &rays;
        quadriga_lib::gbsm_rays with_scatterers;
        if (r->fbs_pos.is_empty())
        {
            with_scatterers = *r;
            quadriga_lib::ssf_scatterers(with_scatterers);
            r = &with_scatterers;
        }
        const arma::mat R = E.cir_pos[t].cols(r0, r1 - 1), &T = P.groups[P.group[l]].tx;
        arma::mat g, kfr, pg, fbs, lbs;
        P.link_gain(l, arma::repmat(T, 1, R.n_cols), R, g, kfr);
        const arma::mat tx = qd_local(T, E.shift);
        std::vector<quadriga_lib::path> out;
        const quadriga_lib::layout_screens &S = P.L.screens;
        const qd_blk_link B = qd_blk_of(P, l); // blockage model A
        const bool loss = S.n_screen() != 0 || B.on();
        const arma::vec rt = loss ? qd_row_times(P.L.rx, P.S.term_nodes[t][0]) : arma::vec();
        arma::mat o_rows, p_rows; // orientation of the device (first node) per row, for the heading
        if (!B.self.is_empty())
            quadriga_lib::sample_track(P.L.rx, P.S.term_nodes[t][0], {}, p_rows, o_rows);
        const arma::cube BK = B.v.is_empty() ? arma::cube() : qd_blk_regions(B, R, arma::vec(rt.subvec(r0, r1 - 1)));
        for (arma::uword i = 0; i < R.n_cols; ++i)
        {
            arma::vec len, aoa, eoa;
            arma::cube pm;
            arma::u32_vec type;
            quadriga_lib::ssf_paths(*r, pg, len, pm, "drift", g.row(i).t(), T, R.col(i), kfr.row(i).t(), nullptr,
                                    nullptr, loss ? &aoa : nullptr, loss ? &eoa : nullptr, &fbs, &lbs, &type);
            if (S.n_screen() != 0 && pg.n_rows != 0) // the screens at the time of the row
            {
                pg %= arma::exp10(-0.1 * qd_screen_loss(S, rt[r0 + i], P.L.center_freq, T, R.col(i), aoa, eoa, type, &lbs));
            }
            if (B.on() && pg.n_rows != 0) // the blockers at the time of the row
                pg %= arma::exp10(-0.1 * qd_blk_loss(B, BK.n_slices == 0 ? arma::mat() : arma::mat(BK.slice(i)), o_rows.is_empty() ? 0.0 : o_rows(2, r0 + i),
                                                     P.L.center_freq, T, R.col(i), aoa, eoa, type, &lbs));
            std::vector<quadriga_lib::path> q = quadriga_lib::qrt_paths_from_scatterers(P.L.center_freq, tx, qd_local(R.col(i), E.shift), qd_local(fbs, E.shift),
                                                                                        qd_local(lbs, E.shift), pg, pm, type, E.cir_offset[t] + (unsigned)(r0 + i));
            out.insert(out.end(), std::make_move_iterator(q.begin()), std::make_move_iterator(q.end()));
        }
        return out;
    }

    // Size limit of the parallel loop over the links of a site in export_rays_qrt (one thread vs. 32): a link costs about
    // 0.5 ms plus 0.25 ms per CIR. Passive wait policy: 1.6x at 3 one-row links, 2x at 4, 3.3x at 8; default policy: the
    // wake-up of the threads after serial work varied between runs from below 0.1 ms to 9 ms, unstable below 8 links and
    // 1.5x to 2x at 8; 8 is safe with both policies
    constexpr size_t qd_par_export = 8;
} // namespace

void qd_layout::update_link_confs(quadriga_lib::layout &L)
{
    const qd_pipe P(L, L.links, true);
    arma::u32_vec i_conf = arma::conv_to<arma::u32_vec>::from(P.conf);
    arma::s64_vec seed = arma::conv_to<arma::s64_vec>::from(P.seed);
    L.links.i_conf = i_conf, L.links.gbsm_seed = seed;
}

/*!MD
# generate_rays
Rays of the propagation links of a layout (stage 2 of the channel pipeline)

- Runs the chain of the section [Geometry-based stochastic model](cpp_api.html#sec-geometry-based-stochastic-model) for
  the chosen links, from the link states of [[init_link_states]]: large-scale parameters, clusters, rays and, on
  request, the scatterers
- The rays have no antennas; [[get_channels_from_rays]] applies them. Edit the rays in between to study a change of the
  propagation, or pass them to [[attach_terminals]] and [[export_rays_qrt]]
- The rays of a link do not depend on the other requested links

## Declaration:
```
std::vector<std::vector<gbsm_rays>> quadriga_lib::generate_rays(
    const layout &layout,
    const uint_list &i_link = {},
    const flag_list &flags = {});
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]]; throws if a member that determines the links changed since
  then, or if the sizes of its members do not match
- **`i_link`** *(optional)* — Propagation links, 0-based, without repetition; omitted = all (none for links without
  entries); `[n_out]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"scatterers"`: solve the first- and last-bounce scatterers, needed for the path model `"drift"`

## Returns:
- Rays per link and frequency, `[n_out][n_freq]` with one frequency each for the TR methods, `[n_out][1]` with all
  frequencies for `"quadriga"` (used by [[get_channels_from_rays]], [[attach_terminals]], [[export_rays_qrt]])

## Notes:
- **Chain**: [[gbsm_init]] and [[gbsm_draw]] of the random sets, [[path_loss]] (for `rnd_he` and the SF standard
  deviation), [[lsp_generate]], [[ssf_clusters]], [[ssf_rays]] and, with the flag `"scatterers"`, [[ssf_scatterers]],
  once for the links of one site, image, conf and seed
- **Visibility regions and near field**: with the flags `"sns"` and `"nearfield"` of [[init_link_states]] (stored in
  `layout.links`), generate_rays draws both for each link, from the `"cluster"` set of [[random_sets]] and with the same flags
  of [[ssf_rays]]; the rays then hold `vis_region` and `nf_scale`
- **Position**: the first row of the segment of the terminal and the site (moved by its wrap image) at the same time; a
  moving site is sampled at the time of the row, without times on the Rx track at the row of the same index. A site with
  more than one row or a speed moves with both ends of its links (flag `"dual"` of [[gbsm_draw]]); the other sites are
  not affected
- **TR methods**: the sum-of-sinusoids (SOS) preset of the links (default `Exp256`), no bias removal, path loss at the
  geometric distance, one set of clusters and rays per frequency (`"38.901_MF"`, `"38.901_MF_LB"`: clusters at the
  anchor frequency, rays per frequency)
- **`"quadriga"`**: bias removal over the positions of all links of the group, the outdoor part of the distances in the
  path loss (the `d2d_in` of the links passed to [[path_loss]], see its Notes; the TR methods use the geometric
  distances), the angle and polarization models of the method `"quadriga"` ([[ssf_models]]), one ray set for all
  frequencies, always with scatterers
- **Edited link states**: the conf and the seed of a link follow from its `scenario` value and the `los` and `indoor` of
  `layout.links`; a changed conf uses its hashed seed, an edited `gbsm_seed` is used while the conf is unchanged.
  Building UTs are on the floor of the Rx nodes (else from z) at the distance of the stored O2I inputs, the others on
  floor 0 at 0 m

## See also:
- [[init_link_states]] (stage 1), [[get_channels_from_rays]] (stage 3)
- [[gbsm_rays]] (the ray data)
- [[get_link_lsp]] (the large-scale parameters the rays are drawn from)
MD!*/

std::vector<std::vector<quadriga_lib::gbsm_rays>> quadriga_lib::generate_rays(const layout &layout, const uint_list &i_link, const flag_list &flags)
{
    qd_pipe P(layout, layout.links, true);
    const auto sel = qd_selection(i_link, layout.links.n_link());
    flags.check({"scatterers"});
    return P.rays(sel, flags.has("scatterers"));
}

/*!MD
# get_link_lsp
Large-scale parameters of the propagation links of a layout, as drawn for their rays

- The delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that [[generate_rays]] draws
  for each link from its conf file before it draws the clusters and rays, without drawing the rays: the output of
  [[lsp_generate]] for the random values ([[gbsm_draw]], `"lsf"`) and the SF standard deviation ([[path_loss]]) of each
  link
- The values at the segment start: the first row of the segment of the terminal and the site at its wrap image, as in
  [[generate_rays]]; the values of a link do not depend on the other requested links

## Declaration:
```
arma::cube quadriga_lib::get_link_lsp(
    const layout &layout,
    const uint_list &i_link = {});
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]]; throws if a member that determines the links changed since
  then, or if the sizes of its members do not match
- **`i_link`** *(optional)* — Propagation links, 0-based, without repetition; omitted = all; `[n_out]`

## Returns:
- LSPs per link (in the order of `i_link`) and frequency, the last dimension as in [[lsp_generate]]: delay spread DS in
  [s], K-factor KF and shadow fading SF as power ratios, azimuth spreads of departure and arrival ASD, ASA and elevation
  spreads ESD, ESA in [deg], cross-polarization ratio XPR (power ratio); `[n_out, n_freq, 8]`

## Example:
```
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9);
const auto ut = quadriga_lib::generate_antenna<double>("xpol");
quadriga_lib::layout L;
arma::umat chan_ind;
auto chan = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 10, 1, {}, {}, {}, {}, {}, {},
                                               {}, "", {}, NAN, 0.0, 100, {}, {}, {},
                                               nullptr, &L, &chan_ind);
arma::cube lsp = quadriga_lib::get_link_lsp(L);
arma::vec lsp_c = lsp.tube(chan_ind(3, 0), chan_ind(2, 0));       // The 8 values of channel 0
unsigned los = L.links.los[chan_ind(3, 0)];                       // 1 = LOS
```

## Notes:
- **KF**: the power of the LOS ray over that of the other rays; 1e-10 for links whose conf file has no LOS ray
  (`KF_mu` = -100 dB: NLOS and O2I). **SF**: the shadow fading of the link gain at the segment start,
  $10 \log_{10} \mathrm{SF}$ in dB
- **Drawn and measured**: how the rays reproduce these values
  - `"quadriga"`: the drawn KF and DS, at one frequency (several frequencies share the delays)
  - TR methods: random cluster delays and powers; the DS is 0.75 to 1.2 times the drawn value for 80 % of the UMa NLOS
    links, their KF slightly higher where clusters 25 dB below the strongest are dropped; the `_MF` methods shape the
    clusters with the LSPs at the anchor frequency
  - The angular spreads agree only statistically

## See also:
- [[generate_rays]] (the rays drawn from these values)
- [[get_channels_tr38901]] (`chan_ind` names the link of each channel)
- [[lsp_generate]] (the model of the values)
MD!*/

arma::cube quadriga_lib::get_link_lsp(const layout &layout, const uint_list &i_link)
{
    qd_pipe P(layout, layout.links, true);
    return P.lsp(qd_selection(i_link, layout.links.n_link()));
}

/*!MD
# get_channels_from_rays
Channel coefficients of a layout from given rays (stage 3 of the channel pipeline)

- The channels of a layout are computed in three stages: [[init_link_states]] draws the state of each propagation link
  (LOS, indoor state, seeds), [[generate_rays]] draws its rays, and this function turns the rays into channel
  coefficients with the antennas and the motion of the nodes and the link gain; one channel per Tx node, Rx node and
  frequency
- [[get_channels_layout]] runs all three stages in one call. Use the stages one by one to inspect or edit rays, to
  generate rays in batches, or to compute several Tx-node selections from the same rays. Blockage screens of the
  layout (`layout.screens`, see [[layout_screens]]) act on each ray in stage 3
- Only the channel links of the given propagation links and of the pairs in `layout.pairing` (empty: all) are computed;
  the sectors of a site share the rays of their propagation link; `i_tx_node` selects one Tx node per terminal or,
  with `"all"`, only marks it in `chan_ind`
- Tracks with several segments are joined by the cross-fade of [[crossfade_segments]], over a ramp centered on the
  first row of each new segment

## Declaration:
```
std::vector<channel<double>> quadriga_lib::get_channels_from_rays(
    const layout &layout,
    const std::vector<std::vector<gbsm_rays>> &rays,
    const flag_list &flags = {},
    const uint_list &i_link = {},
    const uint_list &i_tx_node = {},
    const double_list &times = {},
    double overlap = 0.5,
    arma::umat *chan_ind = nullptr);
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]]; throws if a member that determines the links changed since
  then
- **`rays`** — Rays of the links from [[generate_rays]], possibly edited, with the frequencies of the layout;
  `[n_out][1 or n_freq]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"rays"`: one path per ray; without it, the rays summed per tap, see [[gbsm_channel]]
  - `"phase"`: path model with plane waves ([[ssf_models]]), delays and angles fixed over a segment; the default for the
    TR methods
  - `"drift"`: path model with spherical waves ([[ssf_models]]), delays and angles follow the node, needs rays with
    scatterers; the default for `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]])
  - `"absolute"`: include the LOS delay in all delays
  - `"nolinkgain"`: the link gain is left out of the coefficients (0 dB), so they have no path loss, O2I loss and
    shadow fading; the K-factor ratio stays
  - `"all"`: with `i_tx_node`, the channels to all Tx nodes of the pairs, see Notes
- **`i_link`** *(optional)* — Propagation links (each one site, one terminal and one segment) in `layout.links` that
  `rays` belongs to, as passed to [[generate_rays]], 0-based: `rays[k]` is link `i_link[k]`; omitted = `rays` holds
  all links; `[n_out]`
- **`i_tx_node`** *(optional)* — Tx node of each Rx terminal, 0-based, e.g. from [[attach_terminals]]; omitted = all Tx
  nodes; `[n_rx_terminal]`
- **`times`** *(optional)* — Times in [s] at which all nodes are sampled along their tracks, see [[sample_track]]; one
  time grid for all nodes; omitted = each row of a node's positions is one snapshot; `[n_snap]`
- **`overlap`** *(optional)* — Length of the cross-fade ramp between consecutive segments as a part of the shorter one,
  in [0, 1], centered on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]

## Output:
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[5, n_channel]`:
  - row 0: Tx node, the entry of `layout.tx`
  - row 1: Rx node, the entry of `layout.rx`
  - row 2: frequency, the entry of `layout.center_freq`
  - row 3: propagation link of the first segment that holds a snapshot, the entry of `layout.links`
  - row 4: serving Tx node of the terminal of the Rx node, from `i_tx_node`; the number of Tx nodes without it

## Returns:
- Channels, see [[channel]]; each one made by [[gbsm_channel]], which describes the taps or paths it holds; `[n_channel]`

## Notes:
- **Order and names**: Tx node fastest, then Rx node, then frequency; name `<tx>:<sector>_<rx>:<sector>`, without the
  sector where all Tx nodes (or all Rx nodes) have sector 0
- **Link row** of `chan_ind`: a terminal on a track has one propagation link per segment; row 3 names the first one
  with a snapshot, the others of its site and terminal are in `layout.links`
- **Snapshots** of both ends from [[sample_track]] over `times`; a node with one snapshot is repeated to the count of
  the other; two tracks without `times` need equal row counts
- **Link gain** $G$ of [[lsf_models]] per snapshot: the path loss PL of [[path_loss]] with the random environment height
  `rnd_he` held at the start of the segment, the shadow fading SF and the K-factor ratio of [[lsp_generate]] from
  [[gbsm_draw]] of the `"lsf"` set at the snapshot, and the O2I loss of [[o2i_loss]] for building and car UTs with the
  model of the link state (the deviation of a building UT at the snapshot, that of a car UT at the first row of the
  terminal for its whole track, TR 38.901 eq. (7.4-4)). A link whose ends do not move is evaluated once
- **Antennas**: [[gbsm_channel]] with the antenna of each node at the frequency (its band `i_freq` in `layout.antenna`,
  or its only entry for all bands) and the Tx positions moved by the wrap image of the link. Nodes without an antenna
  use the generic antenna, as do antennas that are not evaluated, except the antennas listed under **Evaluation** in
  [[layout]]. Rays with `vis_region` apply the visibility regions at the Tx array of each node in its own orientation,
  so the sectors of a site share the regions of their link; rays with `nf_scale` the near field ([[ssf_models]])
- **Screens** (`layout.screens`, see [[layout_screens]]): each path loses the loss of [[screen_loss]] at its snapshot,
  with the screens at the snapshot time, also in the cross-fade ramps
- **Blockers** (flags `"blockage"` and `"selfblock"` of [[init_link_states]]): the loss of [[blocker_loss]] attenuates each
  path at its snapshot, also in the cross-fade ramps
- **Frequencies**: rays with `n_freq` entries are used as entry `i_freq` (TR methods), rays with one entry at frequency
  `i_freq` (`"quadriga"`)
- **Segments**: the snapshots of a segment are those whose row (see [[sample_track]]) is in it; each segment is also
  evaluated over the cross-fade ramps into its neighbors, with its own rays, link gain and K-factor ratio, referred to
  its first row. The selected segments of a channel link must be consecutive (segments without snapshots are skipped),
  with increasing `times`
- **Segment length**: the ray data of a segment are valid only up to the validity limit of the path model
  ([[ssf_models]]: about 0.1 to 1 m with `"phase"`, 1.5 to 12 m with `"drift"`). The layout functions start a new
  segment only where the `scenario` value or the indoor state changes ([[init_link_states]]) and do not check the limit,
  so long tracks must be split into segments by the user. A channel of a single segment holds the `par_data` entries of
  [[gbsm_channel]], among them `limit`, `ratio` and `ratio_total`; a cross-faded channel of several segments has none
- **Relative delays**: in `"phase"` the paths of each segment relative to its own LOS, in `"drift"` relative to the LOS
  at the snapshot
- **Selected Tx nodes**: `i_tx_node` keeps only the channels between the Tx node of each terminal and all its Rx nodes,
  for the whole track (no handover), and combines with `i_link` and `layout.pairing`. A terminal without pairs in a
  non-empty `layout.pairing`, or without a given propagation link to the site of its Tx node, has no channel; a terminal
  with pairs, but none with that site, throws. For several Tx nodes per terminal, call the function once for each with
  the same rays
  - with `"all"`, the channels to all Tx nodes of the pairs are kept, with the same checks of `i_tx_node`, which then
    only fills row 4 of `chan_ind`; a terminal without a given propagation link to the site of its Tx node keeps its
    other channels, so row 4 can name a Tx node without a channel

## See also:
- [[generate_rays]] (stage 2)
- [[get_channels_layout]] (all stages in one call)
MD!*/

std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_from_rays(const layout &layout, const std::vector<std::vector<gbsm_rays>> &rays,
                                                                                const flag_list &flags, const uint_list &i_link, const uint_list &i_tx_node_in,
                                                                                const double_list &times_in, double overlap, arma::umat *chan_ind)
{
    const arma::uvec &i_tx_node = i_tx_node_in.vec();
    const arma::vec &times = times_in.vec();
    flags.check({"rays", "phase", "drift", "oxygen", "absolute", "nolinkgain", "all"});
    std::string output, mobility;
    qd_check_channel_args(flags, overlap, output, mobility);
    const bool oxygen = flags.has("oxygen"), absolute = flags.has("absolute"), pathloss = !flags.has("nolinkgain"), all = flags.has("all");
    qd_pipe P(layout, layout.links, true);
    const std::vector<arma::uword> sel = qd_selection(i_link, layout.links.n_link());
    const std::vector<qd_item> items = qd_items(P, sel, qd_pairs(P, i_tx_node, all), all ? arma::uvec() : i_tx_node);
    std::vector<arma::uword> link0;
    std::vector<channel<double>> out = qd_channels(P, rays, sel, items, times, output, mobility, oxygen, absolute, overlap, pathloss, link0);
    qd_index(P, items, link0, i_tx_node, chan_ind);
    return out;
}

/*!MD
# get_channels_layout
Channel coefficients of a layout in one call

- Computes the channels in one call from the layout: one channel per Tx node, Rx node and frequency, for the pairs in
  `layout.pairing` (empty: all pairs); `i_tx_node` selects one Tx node per terminal or, with `"all"`, only marks it in
  `chan_ind`; [[get_channels_from_rays]] is the third stage alone, from given rays
- Supports tracks (with times or speeds), point drops that move with their speed, tracks of several segments, joined by
  the cross-fade of [[crossfade_segments]], and both output forms, taps and rays (flag `"rays"`)
- Runs the stages [[init_link_states]], [[generate_rays]] and [[get_channels_from_rays]] with their default settings;
  the results are those of the stages called one by one
- Without link states in `layout.links`, draws them for this call only and leaves the layout unchanged; with link
  states, uses them, also when they were edited

## Declaration:
```
std::vector<channel<double>> quadriga_lib::get_channels_layout(
    const layout &layout,
    const flag_list &flags = {},
    const uint_list &i_tx_node = {},
    const double_list &times = {},
    double overlap = 0.5,
    const std::string &method = "",
    arma::sword seed = -1,
    const std::vector<std::string> &config_dirs = {},
    arma::umat *chan_ind = nullptr);
```

## Inputs:
- **`layout`** — Layout with `center_freq`; antennas as evaluated in `layout.antenna`, nodes without one use the generic
  antenna (see [[get_channels_from_rays]])
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"rays"`: one path per ray; without it, the rays summed per tap, see [[gbsm_channel]]
  - `"phase"`: path model with plane waves ([[ssf_models]]), as in [[get_channels_from_rays]]; the default for the TR
    methods
  - `"drift"`: path model with spherical waves ([[ssf_models]]), as in [[get_channels_from_rays]]; the default for
    `"quadriga"`; not together with `"phase"`
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]]); applied on
    top of the link gain, so also with `"nolinkgain"`
  - `"nolinkgain"`: the link gain left out of the coefficients, as in [[get_channels_from_rays]]
  - `"all"`: with `i_tx_node`, the channels to all Tx nodes of the pairs, as in [[get_channels_from_rays]]
- **`i_tx_node`** *(optional)* — Tx node of each Rx terminal, 0-based, e.g. from [[attach_terminals]]; omitted = all Tx
  nodes; `[n_rx_terminal]`
- **`times`** *(optional)* — Times in [s] at which all nodes are sampled along their tracks, see [[sample_track]]; one
  time grid for all nodes; omitted = each row of a node's positions is one snapshot; `[n_snap]`
- **`overlap`** *(optional)* — Length of the cross-fade ramp between consecutive segments as a part of the shorter one,
  in [0, 1], centered on the first row of the new segment; 0 = a switch at that row, see [[crossfade_segments]]
- **`method`** *(optional)* — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; omitted = the
  method of filled links, else `"38.901"`; another method than that of filled links throws
- **`seed`** *(optional)* — Master seed for empty links, as in [[init_link_states]]; with filled links only -1
- **`config_dirs`** *(optional)* — Folders of user conf files for empty links, searched before the shipped folder



## Output:
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[5, n_channel]`:
  - row 0: Tx node, the entry of `layout.tx`
  - row 1: Rx node, the entry of `layout.rx`
  - row 2: frequency, the entry of `layout.center_freq`
  - row 3: propagation link of the first segment that holds a snapshot, the entry of `layout.links`
  - row 4: serving Tx node of the terminal of the Rx node, from `i_tx_node`; the number of Tx nodes without it

## Returns:
- Channels, see [[channel]], Tx node fastest, then Rx node, then frequency; `[n_channel]`

## Example:
```
quadriga_lib::layout L = quadriga_lib::generate_layout("UMa", 1, {3.5e9});
auto channels = quadriga_lib::get_channels_layout(L);
```

## Notes:
- **Memory**: the links are processed in batches of at most 256 propagation links (the segments of a track in one
  batch), so that the rays of one batch bound the memory; the results do not depend on the batches
- **Link states**: `layout.links` holds none when `layout.links.method` is empty, e.g. after `layout.links.reset()`.
  With link states, `seed` and `config_dirs` are not used. A layout without linked pairs gives an empty result
- **Scatterers**: the path model `"drift"` (also without a path-model flag with `"quadriga"`) solves the scatterers
- **Selected Tx nodes**: `i_tx_node` selects the channels as in [[get_channels_from_rays]]; rays are generated only for
  the links of each terminal to the site of its Tx node (with `"all"`: of all pairs). With `i_tx_node` from
  [[attach_terminals]], pass the same layout with its link states; link states drawn in this call can differ, e.g. with
  another seed
- **Link row** of `chan_ind`: as in [[get_channels_from_rays]]; for links drawn in this call, row 3 is the index that
  [[init_link_states]] gives the same link of the layout; the link states are those of this call

## See also:
- [[init_link_states]], [[generate_rays]], [[get_channels_from_rays]] (the three stages)
- [[generate_layout]] (layouts of the TR scenario families)
- [[get_link_lsp]] (large-scale parameters of the links; it needs the link states, so call [[init_link_states]] first
  and pass that layout to both functions)
MD!*/

std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_layout(const layout &layout, const flag_list &flags, const uint_list &i_tx_node_in,
                                                                             const double_list &times_in, double overlap, const std::string &method,
                                                                             arma::sword seed, const std::vector<std::string> &config_dirs,
                                                                             arma::umat *chan_ind)
{
    const arma::uvec &i_tx_node = i_tx_node_in.vec();
    const arma::vec &times = times_in.vec();
    flags.check({"rays", "phase", "drift", "oxygen", "nolinkgain", "all"});
    std::string output, mobility;
    qd_check_channel_args(flags, overlap, output, mobility);
    const bool oxygen = flags.has("oxygen"), pathloss = !flags.has("nolinkgain"), all = flags.has("all");
    if (!method.empty())
        qd_check_method(method);
    layout_links local;
    const bool filled = !layout.links.method.empty();
    if (filled)
    {
        if (!method.empty() && method != layout.links.method)
            throw std::invalid_argument("Input 'method' is '" + method + "', but the links of the layout were drawn for '" + layout.links.method + "'.");
        if (seed != -1)
            throw std::invalid_argument("Input 'seed' must be -1 when the links of the layout are filled.");
    }
    else
        qd_init_links(layout, method.empty() ? "38.901" : method, {}, false, false, false, 2.0e9, 0.0, 100, {}, false, false, "", seed, config_dirs, local);
    qd_pipe P(layout, filled ? layout.links : local, filled);
    const std::vector<char> pair = qd_pairs(P, i_tx_node, all);
    const bool scatterers = mobility == "drift" || (mobility == "auto" && P.qd);

    // The paired links ordered by the group of the first segment of their pair, the segments of a pair together, in
    // batches of up to 256 links that do not split a pair; the random sets are drawn once per group and batch, the SOS
    // phases of the "lsf" sets stay cached in P, and the values of a link do not depend on its batch
    std::vector<arma::uword> links;
    {
        std::vector<arma::uword> head(pair.size(), P.K.n_link()); // the first link of each pair
        for (arma::uword l = 0; l < P.K.n_link(); ++l)
        {
            const size_t q = P.K.i_tx[l] * P.S.n_term + P.K.i_rx[l];
            if (pair[q])
                links.push_back(l), head[q] = std::min(head[q], l);
        }
        auto key = [&](arma::uword l)
        {
            const arma::uword h = head[P.K.i_tx[l] * P.S.n_term + P.K.i_rx[l]];
            return std::make_tuple(P.group[h], h, P.K.i_segment[l]);
        };
        std::sort(links.begin(), links.end(), [&](arma::uword x, arma::uword y)
                  { return key(x) < key(y); });
    }
    const std::vector<qd_item> items = qd_items(P, links, pair, all ? arma::uvec() : i_tx_node); // All channel links, canonical; j indexes 'links'
    const size_t batch = 256, n_item = items.size();
    std::vector<size_t> start = {0}; // First position in 'links' of each batch
    for (size_t a = 0; a < links.size();)
    {
        size_t e = a + 1;
        while (e < links.size() && P.K.i_segment[links[e]] != 0) // the rest of the pair
            ++e;
        if (e - start.back() > batch && a > start.back())
            start.push_back(a);
        a = e;
    }
    start.push_back(links.size());
    const size_t n_batch = start.size() - 1;
    std::vector<std::vector<size_t>> of_batch(n_batch); // The channel links of each batch
    for (size_t i = 0; i < n_item; ++i)
        of_batch[(size_t)(std::upper_bound(start.begin(), start.end(), (size_t)items[i].j[0]) - start.begin()) - 1].push_back(i);
    std::vector<channel<double>> out(n_item * P.n_freq);
    std::vector<arma::uword> link0(n_item), lb;
    for (size_t b = 0; b < n_batch; ++b)
    {
        const size_t a = start[b];
        const std::vector<arma::uword> sel(links.begin() + (std::ptrdiff_t)a, links.begin() + (std::ptrdiff_t)start[b + 1]);
        std::vector<qd_item> bi;
        for (size_t i : of_batch[b])
        {
            bi.push_back(items[i]);
            for (arma::uword &j : bi.back().j)
                j -= (arma::uword)a;
        }
        auto ch = qd_channels(P, P.rays(sel, scatterers), sel, bi, times, output, mobility, oxygen, false, overlap, pathloss, lb);
        for (size_t q = 0; q < bi.size(); ++q)
            link0[of_batch[b][q]] = lb[q];
        for (arma::uword k = 0; k < P.n_freq; ++k)
            for (size_t q = 0; q < bi.size(); ++q)
                out[k * n_item + of_batch[b][q]] = std::move(ch[k * bi.size() + q]);
    }
    qd_index(P, items, link0, i_tx_node, chan_ind);
    return out;
}

/*!MD
# attach_terminals
Serving Tx node of each terminal of a layout by the coupling gain or by RSRP

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain or, with the flag
  `"rsrp"`, the highest RSRP, with its site and the gains of all nodes
- Pass the result as `i_tx_node` to [[get_channels_layout]] or [[get_channels_from_rays]] to compute only the channels
  of the serving Tx nodes, or all channels with the flag `"all"` of those functions and the serving node in row 4 of
  `chan_ind`; or link each terminal to its serving site in `layout.pairing` (see Example) for all its sectors
- One call attaches at one frequency, the band of `i_port_freq`, the first band by default; this suits networks in which
  one band decides the serving cell for all, e.g. a 3.5 GHz layer whose cells also serve the 28 GHz carriers of the same
  sites. The result is one serving Tx node per terminal

## Declaration:
```
arma::uvec quadriga_lib::attach_terminals(
    const layout &layout,
    const flag_list &flags = {},
    const uint_list &i_port_freq = {},
    const std::vector<std::vector<gbsm_rays>> &rays = {},
    arma::uvec *i_site = nullptr,
    arma::mat *gain_dB = nullptr);
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]]; Tx nodes required if there are terminals
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"rsrp"`: the RSRP of the rays decides (Notes); without it, the coupling gain
  - `"oxygen"`: oxygen absorption of each path over its length, TR 38.901 clause 7.6.1 (see [[ssf_models]]); also in the
    gains and the choice of the node (Notes)
- **`i_port_freq`** *(optional)* — `{i_tx_port, i_freq}`: port of the Tx antennas and frequency index into
  `layout.center_freq`, both 0-based; empty: `{0, 0}`
- **`rays`** *(optional)* — `"rsrp"`: rays of all links from [[generate_rays]], possibly edited; omitted = generated
  (Notes); `[n_link][1 or n_freq]`

## Outputs:
- **`i_site`** *(optional)* — Serving site per terminal, 0-based; `[n_rx_terminal]`
- **`gain_dB`** *(optional)* — Received power over transmitted power in dB, of each terminal from each Tx node;
  `[n_rx_terminal, n_tx_node]`
  - without `"rsrp"`: the coupling gain: path loss, shadow fading, O2I loss and the antenna gains, without small-scale
    fading
  - with `"rsrp"`: the RSRP for a transmit power of 1, i.e. the same with the small-scale fading of the rays
  - for the Tx port of `i_port_freq`, averaged over the Rx ports
  - the serving Tx node of a terminal is the column with the highest value; the SIR and SINR follow from the row of the
    terminal (Notes)

## Returns:
- Serving Tx node per terminal, `i_tx_node`, 0-based (used by [[get_channels_layout]], [[get_channels_from_rays]]);
  `[n_rx_terminal]`

## Example:
```
quadriga_lib::layout L = quadriga_lib::generate_layout("UMa", 1, {3.5e9});
quadriga_lib::init_link_states(L);
arma::uvec i_site;
arma::uvec i_tx_node = quadriga_lib::attach_terminals(L, {}, {}, {}, &i_site);
auto chan = quadriga_lib::get_channels_layout(L, {}, i_tx_node);   // serving sectors
L.pairing = arma::join_cols(i_site.t(), arma::regspace<arma::urowvec>(0, i_site.n_elem - 1));
auto chan_site = quadriga_lib::get_channels_layout(L);   // all sectors of the serving sites
```

## Notes:
- **Evaluation**: at the first rows of both nodes and the frequency of `i_port_freq`, with the link states of the first
  segment, the wrap image and the antennas as in [[get_channels_from_rays]]; `layout.pairing` is ignored
- **Coupling gain** (default, TR 38.901 Table 7.8-1): the link gain of [[get_channels_from_rays]] plus the gain of one
  unit-gain LOS path through both antennas (port weights, element positions, orientations), as [[get_channels_planar]]
  gives it; no rays
- **`"rsrp"`** (TR 36.873 eq. (8.1-1)): per Rx port the sum of $\lvert h \rvert^2$ over the rays of [[gbsm_channel]]
  (flags `"rays"` and `"phase"`), link gain included, transmit power 1
- **Screens** (`layout.screens`, see [[layout_screens]]): `"rsrp"` includes their loss, with the screens at the time of
  the first row of the Rx node; the coupling gain has no rays and ignores them
- **Blockers** (flags `"blockage"` and `"selfblock"` of [[init_link_states]]): `"rsrp"` includes their loss at the first
  row of the terminal; the coupling gain ignores them
- **Visibility regions and near field** (flags `"sns"` and `"nearfield"` of [[init_link_states]]): `"rsrp"` applies them
  as the channels do; the coupling gain ignores them
- **Rays**: without `rays`, `"rsrp"` generates the rays of the first segment of each link, at all frequencies of the
  layout and at the cost of one [[generate_rays]] call, from the current `layout.links` (also when edited), in batches
  of up to 4096 links that it discards after use. Edited rays must be passed. Passing the rays avoids generating them
  twice when the channels need them anyway
- **Oxygen** (flag `"oxygen"`, see [[ssf_models]]): `"rsrp"` attenuates each ray over its path length, as the channel
  functions do; rays that are already attenuated get the loss twice. The coupling gain subtracts
  $\alpha(f)\, d_\mathrm{3D} / 1000$ dB, with $\alpha(f)$ in dB/km of TR 38.901 Table 7.6.1-1 at the frequency $f$ of
  `i_port_freq` and the LOS distance $d_\mathrm{3D}$ in m to the wrap image of the site; the TR does not define the loss
  for this rule, so this extends it, and in NLOS $d_\mathrm{3D}$ is a lower bound of the path length. Set the flag
  `"oxygen"` the same in the channel functions
- **Ports**: both take $\lvert h \rvert^2$ of the Tx port of `i_port_freq` only (default: the first polarization,
  sub-array and beam) and average it over the Rx ports, so a dual-polarized UT (such as the generic antenna) reads 3 dB
  below one co-polarized element; a calibration sets the UT antenna of the TR. A Tx port with zero weights (a disabled
  beam) has the gain -Inf; if that port has zero weights at all Tx nodes, the call throws
- **Choice**: a terminal takes the highest value of its nodes; ties go to the lowest index. A Tx node without a
  propagation link (co-located) has -Inf; a terminal without any link gets node 0
- **SIR and SINR** of a terminal with one Rx node (metric 2 of TR 38.901 Tables 7.8-1 and 7.8-2; with several Rx nodes,
  `gain_dB` holds the best one for each Tx node): with $g_n = 10^{0.1 G_n}$ for the values $G_n$ of the terminal in
  `gain_dB` (-Inf gives $g_n = 0$), its serving node $s$ and all nodes transmitting with power $P$ on that port,
  $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$. The noise power
  $N$ in dBm is $-174 + 10 \log_{10} B + F_\mathrm{N}$ with the bandwidth $B$ in Hz and the noise figure $F_\mathrm{N}$
  in dB; $P$ and $N$ are linear in the same unit. Without links, the SIR is NaN. For unequal powers, use $P_n g_n$ for
  $g_n$, also to choose $s$, and $N$ for $N/P$
- **Pairing**: `layout.pairing` holds pairs of site and terminal, so the Example links all sectors of the serving site,
  while `i_tx_node` of the channel functions selects the serving sector; given together, the pairs of a terminal must
  include the site of its Tx node. For multi-connectivity, `layout.pairing` may list several sites per terminal, e.g.
  all sites within a margin of the best value in `gain_dB`, and without `i_tx_node` the channel functions compute the
  links to all of them

## See also:
- [[init_link_states]], [[generate_rays]] (link states and rays)
- [[get_channels_from_rays]] (channels of the linked pairs)
MD!*/

arma::uvec quadriga_lib::attach_terminals(const layout &layout, const flag_list &flags, const uint_list &i_port_freq,
                                          const std::vector<std::vector<gbsm_rays>> &rays, arma::uvec *i_site, arma::mat *gain_dB)
{
    flags.check({"rsrp", "oxygen"});
    const bool rsrp = flags.has("rsrp"), oxygen = flags.has("oxygen");
    const arma::uvec &pf = i_port_freq.vec();
    if (pf.n_elem != 0 && pf.n_elem != 2)
        throw std::invalid_argument("Input 'i_port_freq' must be empty or hold 2 values (Tx port, frequency index).");
    const arma::uword i_tx_port = pf.n_elem == 2 ? pf[0] : 0, i_freq = pf.n_elem == 2 ? pf[1] : 0;
    qd_pipe P(layout, layout.links, true, false); // pairing is not used
    const layout_links &K = layout.links;
    const arma::uword n_freq = P.n_freq, n_link = K.n_link(), n_tx = layout.tx.n_node(), n_rx = layout.rx.n_node();
    const size_t n_term = P.S.n_term, n_site = P.S.n_site;
    if (i_freq >= n_freq)
        throw std::invalid_argument("Input 'i_port_freq': the frequency index must select one of the " + std::to_string(n_freq) + " frequencies of the layout.");
    const bool own = rsrp && rays.empty(); // the rays are generated here
    if (rsrp && !own)
    {
        if (rays.size() != n_link)
            throw std::invalid_argument("Input 'rays' must be empty or hold the rays of all links of the layout (from 'generate_rays').");
        qd_check_rays(layout, rays);
    }
    if (n_term == 0) // no terminals: empty outputs
    {
        if (i_site != nullptr)
            i_site->set_size(0);
        if (gain_dB != nullptr)
            gain_dB->set_size(0, n_tx);
        return arma::uvec();
    }
    if (n_tx == 0)
        throw std::invalid_argument("Input 'layout' has no Tx nodes.");

    // The arrays at frequency i_freq (serial: an antenna that is not evaluated may throw), the port of the Tx arrays
    std::vector<arrayant<double>> xpol(n_freq);
    xpol[i_freq] = generate_antenna<double>("xpol", NAN, layout.center_freq[i_freq]);
    std::vector<const arrayant<double> *> atx(n_tx), arx(n_rx);
    for (arma::uword i = 0; i < n_tx; ++i)
    {
        atx[i] = qd_array(layout, layout.tx, "Tx", i, i_freq, xpol);
        if (i_tx_port >= atx[i]->n_ports())
            throw std::invalid_argument("Input 'i_port_freq': the Tx port must select one of the " + std::to_string(atx[i]->n_ports()) + " ports of the antenna of Tx node '" +
                                        layout.tx.name[i] + "' (sector " + std::to_string(layout.tx.sector[i]) + ").");
    }
    if (std::all_of(atx.begin(), atx.end(), [&](const arrayant<double> *a) // Empty port weights are the identity
                    { return !a->port_weights.is_empty() && arma::abs(a->port_weights.col(i_tx_port)).max() == 0.0; }))
        throw std::invalid_argument("Input 'i_port_freq' selects a Tx port with zero weights at all Tx nodes.");
    for (arma::uword i = 0; i < n_rx; ++i)
        arx[i] = qd_array(layout, layout.rx, "Rx", i, i_freq, xpol);

    // Orientations of the nodes at their first row (in the GCS, as sample_track gives them)
    arma::mat otx(3, n_tx), orx(3, n_rx);
    for (int side = 0; side < 2; ++side)
    {
        const layout_nodes &N = side == 0 ? layout.tx : layout.rx;
        arma::mat &O = side == 0 ? otx : orx;
        for (arma::uword i = 0; i < N.n_node(); ++i)
        {
            arma::mat pos, o;
            sample_track(N, i, {}, pos, o);
            O.col(i) = o.col(0);
        }
    }

    // Link gain of the first segment of each pair at the drop
    std::vector<arma::uword> all, link(n_site * n_term, n_link);
    for (arma::uword l = 0; l < n_link; ++l)
        if (K.i_segment[l] == 0)
            all.push_back(l), link[K.i_tx[l] * n_term + K.i_rx[l]] = l;
    P.prepare(all);
    for (arma::uword l : all)
        P.lsf(P.group[l]);
    arma::vec lg(n_link);
    qd_batch_loop(all.size(), all.size() >= qd_par_links, nullptr, [&](size_t i)
                  {
                      const arma::uword l = all[i];
                      arma::mat g, kfr;
                      P.link_gain(l, P.groups[P.group[l]].tx, P.rx0(l), g, kfr);
                      lg[l] = g(0, i_freq); });

    // Batches of the first-segment links: own rays are generated for one batch at a time and dropped after it, whole groups
    // of up to qd_attach_batch links together, a larger group split; given rays and the coupling gain use one batch
    std::vector<std::vector<arma::uword>> batch;
    if (own)
        for (const auto &G : P.groups)
        {
            std::vector<arma::uword> s; // the first-segment links of the group
            for (arma::uword l : G.links)
                if (K.i_segment[l] == 0)
                    s.push_back(l);
            for (size_t j = 0; j < s.size(); j += qd_attach_batch)
            {
                const size_t n = std::min(qd_attach_batch, s.size() - j);
                if (batch.empty() || batch.back().size() + n > qd_attach_batch)
                    batch.emplace_back();
                batch.back().insert(batch.back().end(), s.begin() + (std::ptrdiff_t)j, s.begin() + (std::ptrdiff_t)(j + n));
            }
        }
    else
        batch.push_back(all);

    // Value of each pair of a Tx node and an Rx node with a link, [n_rx, n_tx], per batch of its link; oxygen absorption
    // over the LOS distance (large scale) or over the length of each ray (RSRP)
    const double alpha = oxygen ? qd_gbsm_oxygen(layout.center_freq[i_freq]) : 0.0; // [dB/km]
    arma::mat V(n_rx, n_tx);
    std::vector<arma::uword> b_of(n_link, 0), at(n_link, 0); // Batch of a link and its position in the batch
    for (size_t b = 0; b < batch.size(); ++b)
        for (size_t j = 0; j < batch[b].size(); ++j)
            b_of[batch[b][j]] = (arma::uword)b, at[batch[b][j]] = (arma::uword)j;
    std::vector<std::vector<size_t>> pairs(batch.size());
    for (size_t c = 0; c < (size_t)(n_rx * n_tx); ++c)
    {
        const arma::uword l = link[P.S.site_of_tx[c / n_rx] * n_term + P.S.term_of_rx[c % n_rx]];
        if (l == n_link)
            V(c % n_rx, c / n_rx) = -arma::datum::inf;
        else
            pairs[b_of[l]].push_back(c);
    }
    // Blockage model A at the first row of each terminal: one set of blocker regions per terminal and field state, shared
    // by its links to all sites
    std::vector<qd_blk_link> BL(rsrp ? n_link : 0);
    std::vector<arma::cube> BK(BL.size());
    if (rsrp && (!K.blockage.is_empty() || K.selfblock))
    {
        std::map<std::pair<arma::uword, std::string>, arma::uword> done;
        for (arma::uword l : all)
        {
            BL[l] = qd_blk_of(P, l);
            const auto key = std::make_pair((arma::uword)K.i_rx[l], BL[l].state);
            const auto it = done.find(key);
            if (it != done.end())
                BK[l] = BK[it->second];
            else
            {
                const arma::uword r0 = P.S.term_nodes[K.i_rx[l]][0];
                double t0 = 0.0;
                if (!qd_row_time(layout.rx, r0, layout.rx.offset[r0], t0))
                    t0 = 0.0;
                BK[l] = qd_blk_regions(BL[l], P.rx0(l), arma::vec{t0}), done[key] = l;
            }
        }
    }
    for (size_t b = 0; b < batch.size(); ++b)
    {
        const std::vector<std::vector<gbsm_rays>> gen = own ? P.rays(batch[b], false) : std::vector<std::vector<gbsm_rays>>();
        const std::vector<size_t> &cs = pairs[b];
        qd_batch_loop(cs.size(), cs.size() >= (rsrp ? qd_par_attach_rsrp : qd_par_attach_ls), nullptr, [&](size_t q)
                      {
                          const size_t c = cs[q];
                          const arma::uword r = (arma::uword)(c % n_rx), i = (arma::uword)(c / n_rx);
                          const arma::uword l = link[P.S.site_of_tx[i] * n_term + P.S.term_of_rx[r]];
                          const arma::mat T = P.groups[P.group[l]].tx, R = P.rx0(l);
                          qd_named("Channel '" + qd_node_name(layout.tx, i) + "_" + qd_node_name(layout.rx, r) + "': ", [&]
                                   {
                                       if (!rsrp)
                                           V(r, i) = lg[l] + 10.0 * std::log10(qd_los_gain(*atx[i], *arx[r], T, otx.col(i), R, orx.col(r), layout.center_freq[i_freq], i_tx_port)) -
                                                     alpha * qd_gbsm_dist(T.memptr(), R.memptr()) / 1000.0;
                                       else
                                       {
                                           const auto &y = own ? gen[at[l]] : rays[l];
                                           const bool per_freq = y.size() == n_freq; // as in stage 3
                                           const gbsm_rays &ray = per_freq ? y[i_freq] : y[0];
                                           double t0 = 0.0; // screens at the time of the first row
                                           if (!qd_row_time(layout.rx, r, layout.rx.offset[r], t0))
                                               t0 = 0.0;
                                           const arma::uword r0 = P.S.term_nodes[P.S.term_of_rx[r]][0]; // the device: the first node
                                           const qd_layout_hook h(layout.screens, BL[l], layout.center_freq[i_freq], arma::vec{t0}, arma::vec{orx(2, r0)}, BK[l]);
                                           const channel<double> ch = qd_gbsm_channel(
                                                   *atx[i], *arx[r], ray,
                                                   qd_flags({{"rays", true}, {"phase", true}, {"oxygen", oxygen}}),
                                                   per_freq ? 0 : i_freq, lg[l], T, R, otx.col(i), orx.col(r), {}, {},
                                                   h.active() ? &h : nullptr);
                                           V(r, i) = 10.0 * std::log10(qd_rsrp(ch, i_tx_port));
                                       }
                                   }); });
    }

    // The highest value of the nodes of each terminal; the serving node, ties to the lowest index
    arma::mat G(n_term, n_tx);
    G.fill(-arma::datum::inf);
    for (arma::uword r = 0; r < n_rx; ++r)
        for (arma::uword i = 0; i < n_tx; ++i)
            if (V(r, i) > G(P.S.term_of_rx[r], i))
                G(P.S.term_of_rx[r], i) = V(r, i);
    arma::uvec serving(n_term, arma::fill::zeros);
    for (size_t t = 0; t < n_term; ++t)
        for (arma::uword i = 1; i < n_tx; ++i)
            if (G(t, i) > G(t, serving[t]))
                serving[t] = i;
    if (i_site != nullptr)
    {
        i_site->set_size(n_term);
        for (size_t t = 0; t < n_term; ++t)
            (*i_site)[t] = (arma::uword)P.S.site_of_tx[serving[t]];
    }
    if (gain_dB != nullptr)
    {
        gain_dB->set_size(n_term, n_tx);
        std::copy(G.begin(), G.end(), gain_dB->begin());
    }
    return serving;
}

/*!MD
# export_rays_qrt
Write the rays of a layout with their link gain to a QRT file

- Stores the rays of the linked pairs with their link gain as channel impulse responses (CIRs): one origin per site, one
  destination per terminal and one CIR per row of the terminal
- Separates the ray generation from the antennas: [[qrt_file_read]], [[gbsm_paths2rays]] and
  [[gbsm_channel]] turn a CIR into channels for any arrays, orientations and positions, without the GBSM
  chain
- Positions in the file are local (see [QRT file format: precision](formats.html#qrt-precision)); add the returned shift
  to the positions read back

## Declaration:
```
arma::vec quadriga_lib::export_rays_qrt(
    const std::string &fn,
    const layout &layout,
    const std::vector<std::vector<gbsm_rays>> &rays = {});
```

## Inputs:
- **`fn`** — QRT file, replaced if it exists
- **`layout`** — Layout with links from [[init_link_states]]: one frequency for the TR methods (`"quadriga"`: 1 to 127),
  Tx nodes with one row and no speed, no wrap-around, each terminal paired with a site and no row of a terminal at a
  site position
- **`rays`** *(optional)* — Rays of all links from [[generate_rays]], possibly edited, one object with all frequencies
  per link; omitted = generated for batches of sites with up to 256 links, which bounds the memory; `[n_link][1]`

## Returns:
- Shift of the local coordinates in x and y in [m]; `[2]`

## Notes:
- **Origins and destinations**: an origin at each site, with the orientation of sector 0 (else of the first node of the
  site) and the site name; a destination per terminal with its name and one CIR per row, with the orientation of the
  first node of the terminal (its nodes share their positions)
- **Content of a CIR**: the rays of the link and of the segment that holds the row (scatterers added where missing), the
  link gain and the K-factor ratio of [[get_channels_from_rays]] at the row, [[ssf_paths]] with `"drift"`,
  [[qrt_paths_from_scatterers]]. A CIR read back gives the channel of [[get_channels_from_rays]] (flags `"rays"` and
  `"drift"`) at the row within float32 accuracy, outside the
  cross-fade ramps between segments. The loss of `layout.screens` ([[layout_screens]]) and of the blockers of the links
  ([[init_link_states]]) at the time of the row is in the path gains
- **Reading back**: [[gbsm_paths2rays]] with the method of the links and the `n_interact` of the file as
  `path_type`, then [[gbsm_channel]] with link gain 0 and path model `"drift"`
- **Point drops with speed**: one CIR; the motion is applied at the evaluation, at the link gain of the segment start
- **Pairs**: only the pairs of `layout.pairing` (empty: all) are written; the other CIRs of an origin hold no paths
- **Shift**: the centroid of the site and CIR positions in x and y is subtracted; z is unchanged
- **Limits of the [QRT file format](formats.html#qrt)**: no tap index and no ground permittivity, so a CIR gives rays,
  not the taps of the TR, and moving a ground-reflection ray from a file throws; no visibility regions and no near
  field, so links drawn with the flags `"sns"` or `"nearfield"` of [[init_link_states]] and rays with `vis_region` or
  `nf_scale` throw
- The file is written to `fn + ".part"` and renamed at the end; a failed call leaves an existing file unchanged

## See also:
- [[generate_rays]], [[get_channels_from_rays]] (the rays and the link gain)
- [[qrt_file_read]], [[gbsm_paths2rays]], [[gbsm_channel]] (evaluation of the file)
- [[qrt_paths_from_scatterers]] (the stored paths)
MD!*/

arma::vec quadriga_lib::export_rays_qrt(const std::string &fn, const layout &layout, const std::vector<std::vector<gbsm_rays>> &rays)
{
    if (fn.empty())
        throw std::invalid_argument("Input 'fn' must not be empty.");
    std::error_code ec;
    if (std::filesystem::is_directory(fn, ec))
        throw std::invalid_argument("Input 'fn' is a folder; give the name of a file.");
    // The visibility regions of the Tx arrays (TR 38.901 clause 7.6.14.1.3) have no place in a QRT file
    // nor the near-field scales (clause 7.6.13)
    if (layout.links.sns)
        throw std::invalid_argument("QRT files cannot store the visibility regions of 'sns'; draw the link states without this flag to export the rays.");
    if (layout.links.nearfield)
        throw std::invalid_argument("QRT files cannot store the near-field scales of 'nearfield'; draw the link states without this flag to export the rays.");
    for (const auto &link : rays)
        for (const auto &r : link)
        {
            if (!r.vis_region.empty())
                throw std::invalid_argument("Input 'rays' holds visibility regions ('vis_region'), which QRT files cannot store.");
            if (!r.nf_scale.empty())
                throw std::invalid_argument("Input 'rays' holds near-field scales ('nf_scale'), which QRT files cannot store.");
        }
    qd_pipe P(layout, layout.links, true);
    const qd_export E = qd_export_setup(P, rays);
    arma::mat cp(E.n_cir, 3), co(E.n_cir, 3);
    for (size_t t = 0; t < E.cir_pos.size(); ++t)
        if (E.cir_pos[t].n_cols > 0)
        {
            cp.rows(E.cir_offset[t], E.cir_offset[t] + E.cir_pos[t].n_cols - 1) = qd_local(E.cir_pos[t], E.shift).t();
            co.rows(E.cir_offset[t], E.cir_offset[t] + E.cir_pos[t].n_cols - 1) = E.cir_ori[t].t();
        }

    // One origin per site, written into a temporary file that replaces fn at the end. Without given rays, the rays are
    // generated for batches of consecutive sites with up to 256 links (at least one site), which bounds the memory
    const std::string tmp = fn + ".part";
    const size_t n_site = P.S.n_site;
    try
    {
        qrt_file_init(tmp, layout.center_freq, cp, co, E.dest_names, E.cir_offset, (unsigned)n_site);
        for (size_t s0 = 0, s1 = 0; s0 < n_site; s0 = s1)
        {
            std::vector<arma::uword> batch;
            for (; s1 < n_site && (s1 == s0 || batch.size() + E.site_links[s1].size() <= 256); ++s1)
                batch.insert(batch.end(), E.site_links[s1].begin(), E.site_links[s1].end());
            const std::vector<std::vector<gbsm_rays>> own = rays.empty() ? P.rays(batch, true) : std::vector<std::vector<gbsm_rays>>();
            P.prepare(batch);
            for (arma::uword l : batch)
                P.lsf(P.group[l]);
            for (size_t s = s0, first = 0; s < s1; first += E.site_links[s].size(), ++s)
            {
                const std::vector<arma::uword> &ls = E.site_links[s];
                std::vector<std::vector<path>> paths(ls.size());
                qd_batch_loop(ls.size(), ls.size() >= qd_par_export, nullptr, [&](size_t j)
                              {
                                  const arma::uword l = ls[j];
                                  qd_named("Terminal '" + E.dest_names[layout.links.i_rx[l]] + "': ", [&]
                                           { paths[j] = qd_export_link(P, E, l, rays.empty() ? own[first + j][0] : rays[l][0]); }); });
                std::vector<path> all;
                for (auto &v : paths)
                    all.insert(all.end(), std::make_move_iterator(v.begin()), std::make_move_iterator(v.end()));
                qrt_file_append(tmp, all, qd_local(E.site_pos.col(s), E.shift), E.site_ori.col(s), layout.tx.name[P.S.site_nodes[s][0]]);
            }
        }
        std::filesystem::rename(tmp, fn);
    }
    catch (...)
    {
        std::filesystem::remove(tmp, ec);
        throw;
    }
    return E.shift;
}

