// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_gbsm.hpp"
#include "qd_helpers_sos.hpp"
#include "quadriga_sos.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Random sets of the geometry-based stochastic model: the spatially correlated sum-of-sinusoids generators, their
// phases (gbsm_init) and their evaluation at the links (gbsm_draw). The machinery in the anonymous namespace
// is generic over a generator table (qd_gbsm_gen_lsf, qd_gbsm_gen_cluster, qd_gbsm_gen_ray): mirroring, floors,
// 2D / 3D, dual mobility and bias removal work the same for every set type. The column layouts are documented in
// the set table of the gbsm_draw doc block below.
//
// Phase cube of a set, [n_sin, n_gen, 2]: slice 0 = Rx side, slice 1 = Tx side, slice1.col(g) = slice0.col(m(g)):
// at the Tx position, generator g evaluates the field of its mirror generator m(g).
//
// Units: positions in [m], rows {x, y, z}; spatial frequencies of the sum-of-sinusoids tables in [1/m]; decorrelation
// distances in [m], 0 used as 0.1 m (as in sos_randn).
//
// Seeds: the "lsf" set uses the seed directly; the "cluster" and "ray" sets use SplitMix64 of the seed and a set tag
// ("cluster": 1 for the shared set, 2 + k for frequency k; "ray": 2^63 + 2^32 + 1 and 2^63 + 2^32 + 2 + k; see
// derive_seed), so the sets are independent streams, distinct from the "lsf" phases; seed -1 passes on (system random
// device). No "cluster" or "ray" generator is bias-corrected; NumClusters = 1 (N = 0) gives empty "cluster" and "ray"
// sets without a sum-of-sinusoids call.
//
// sos_init fills column g from one stream independently of n_gen, and gbsm_draw evaluates each column with its own
// phases only, so the values of a column depend neither on the other columns nor on the other links.

namespace
{
    // Number of sinusoids of a preset of sos_preset; 0 for a name that is not a preset, so that the caller throws its
    // own message in its order of checks
    arma::uword qd_gbsm_n_sin(const std::string &preset)
    {
        int type = 0;
        arma::uword n_sin = 0;
        return qd_sos_preset_lookup(preset, type, n_sin) ? n_sin : 0;
    }

    // Number of generators n_gen of a random set of a completed scenpar: "lsf" 11; "cluster" 14·N + 5 for set_id -1 and N
    // for set_id >= 0; "ray" 14·N·M + N for any set_id; 0 for an unknown set type, so that the caller throws its own
    // message in its order of checks
    arma::uword qd_gbsm_n_gen(const std::unordered_map<std::string, double> &sp, const std::string &set_type,
                              arma::sword set_id)
    {
        if (set_type == "lsf")
            return 11;
        arma::uword N, M, G, n_ray, n_gen;
        qd_gbsm_ray_layout(sp, N, M, G, n_ray, n_gen);
        if (set_type == "cluster")
            return (set_id < 0) ? qd_gbsm_cluster_cols(N) : N;
        return (set_type == "ray") ? n_gen : 0;
    }

    // The set types of the API on the internal sets: "lsf"; "cluster" the shared cluster set; "clsf" the per-cluster
    // shadowing of frequency i_freq (the per-frequency cluster set, i_freq >= 0); "ray" the shared ray set (i_freq = -1)
    // or that of frequency i_freq. Sets 'type' ("lsf", "cluster" or "ray") and 'set_id' (-1 shared, k frequency k);
    // throws for an unknown type or an invalid i_freq
    void qd_gbsm_set(const std::string &set_type, arma::sword i_freq, std::string &type, arma::sword &set_id)
    {
        set_id = -1;
        if (set_type == "lsf" || set_type == "cluster")
            type = set_type;
        else if (set_type == "clsf")
        {
            if (i_freq < 0)
                throw std::invalid_argument("Input 'i_freq' must be >= 0 for the set type 'clsf'.");
            type = "cluster", set_id = i_freq;
        }
        else if (set_type == "ray")
        {
            if (i_freq < -1)
                throw std::invalid_argument("Input 'i_freq' must be >= -1.");
            type = "ray", set_id = i_freq;
        }
        else
            throw std::invalid_argument("Input 'set_type' must be 'lsf', 'cluster', 'clsf' or 'ray'.");
    }

    // The flags of gbsm_init and gbsm_draw with "3D" read as "3d"
    quadriga_lib::flag_list qd_gbsm_flags(const quadriga_lib::flag_list &flags)
    {
        std::vector<std::string> v = flags.names();
        for (std::string &s : v)
            if (s == "3D")
                s = "3d";
        return quadriga_lib::flag_list(std::move(v));
    }

    // One generator of a phase set: decorrelation distance in [m] (0 already replaced by 0.1 m), distribution,
    // mirror partner, bias removal on/off
    struct qd_gbsm_gen
    {
        double lambda;      // Decorrelation distance in [m], > 0
        double lambda_tx;   // Decorrelation distance at the Tx in dual mobility, > 0: that of the mirror generator for a pair
        bool uniform;       // false: Normal(0,1), true: Uniform(0,1)
        arma::uword mirror; // Index of the mirror generator (Tx side); equal to the own index for self-mirrored ones
        bool bias;          // Remove the sample mean in the bias removal
    };

    // The 11 generators of the "lsf" set from a completed scenpar; column layout in the set table of the gbsm_draw
    // doc block
    // - 'sp' must hold all keys (output of scenpar_validate); a missing key throws std::out_of_range
    std::vector<qd_gbsm_gen> qd_gbsm_gen_lsf(const std::unordered_map<std::string, double> &sp)
    {
        const char *keys[11] = {"DS_lambda", "KF_lambda", "SF_lambda", "AS_D_lambda", "AS_A_lambda", "ES_D_lambda",
                                "ES_A_lambda", "XPR_lambda", "absTOA_lambda", "SC_lambda", "SF_lambda"};
        const arma::uword mirror[11] = {0, 1, 2, 4, 3, 6, 5, 7, 8, 9, 10};

        std::vector<qd_gbsm_gen> gen(11);
        for (arma::uword g = 0; g < 11; ++g)
        {
            const double lambda = sp.at(keys[g]);
            gen[g].lambda = (lambda > 0.0) ? lambda : 0.1;
            gen[g].uniform = g >= 9;
            gen[g].mirror = mirror[g];
            gen[g].bias = g < 9;
        }
        for (arma::uword g = 0; g < 11; ++g)
            gen[g].lambda_tx = gen[gen[g].mirror].lambda;
        return gen;
    }

    // Generators of the "cluster" sets from a completed scenpar (column layout in the gbsm_draw set table):
    // set_id = -1 shared set (14·N + 5, qd_gbsm_cluster_cols), >= 0 per-frequency set (N); N = NumClusters - 1, the
    // per-frequency set empty for N = 0; the columns from 9·N (near field, visibility regions) are self-mirrored,
    // Uniform except the SNS delta values
    std::vector<qd_gbsm_gen> qd_gbsm_gen_cluster(const std::unordered_map<std::string, double> &sp, arma::sword set_id)
    {
        const arma::uword mirror_b[9] = {0, 2, 1, 4, 3, 6, 5, 8, 7};
        const arma::uword N = (arma::uword)sp.at("NumClusters") - 1;
        const double lambda = sp.at("SC_lambda");
        const bool shared = set_id < 0;

        std::vector<qd_gbsm_gen> gen(shared ? qd_gbsm_cluster_cols(N) : N);
        const arma::uword s0 = qd_gbsm_sns_col(N); // first SNS column
        for (arma::uword c = 0; c < (arma::uword)gen.size(); ++c)
        {
            gen[c].lambda = (lambda > 0.0) ? lambda : 0.1;
            gen[c].lambda_tx = gen[c].lambda;
            gen[c].bias = false;
            if (c < 9 * N || !shared)
            {
                const arma::uword b = c / N, n = c % N;
                gen[c].uniform = shared && b == 0;
                gen[c].mirror = shared ? mirror_b[b] * N + n : c;
            }
            else // near field and SNS: delta_n at s0 + N + n, delta of LOS at s0 + 4·N + 1
            {
                gen[c].uniform = !((c >= s0 + N && c < s0 + 2 * N) || c == s0 + 4 * N + 1);
                gen[c].mirror = c;
            }
        }
        return gen;
    }

    // Generators of the "ray" sets from a completed scenpar (column layout in the gbsm_draw set table):
    // 14·N·M + N for every set_id; blocks b <= 12 at b·N·M + n·M + m with the mirror blocks
    // (1, 0, 3, 2, 4, 5, 7, 6, 8, 9, 11, 10, 12), block 13 at 13·N·M + n, block 14 (Uniform) at 13·N·M + N + n·M + m,
    // both self-mirrored
    // - 'lambda_14', 'lambda_14_tx': decorrelation distance of block 14 in [m] at the Rx and at the Tx (dual mobility),
    //   > 0; the other blocks use SC_lambda (0 -> 0.1 m)
    std::vector<qd_gbsm_gen> qd_gbsm_gen_ray(const std::unordered_map<std::string, double> &sp, double lambda_14,
                                             double lambda_14_tx)
    {
        const arma::uword mirror_b[13] = {1, 0, 3, 2, 4, 5, 7, 6, 8, 9, 11, 10, 12};
        arma::uword N, M, G, n_ray, n_gen;
        qd_gbsm_ray_layout(sp, N, M, G, n_ray, n_gen);
        const arma::uword NM = N * M;
        const double lambda = sp.at("SC_lambda");

        std::vector<qd_gbsm_gen> gen(n_gen);
        for (arma::uword g = 0; g < n_gen; ++g)
        {
            const bool b14 = g >= 13 * NM + N;
            gen[g].lambda = b14 ? lambda_14 : ((lambda > 0.0) ? lambda : 0.1);
            gen[g].lambda_tx = b14 ? lambda_14_tx : gen[g].lambda;
            gen[g].uniform = b14;
            gen[g].mirror = (g < 13 * NM) ? mirror_b[g / NM] * NM + g % NM : g;
            gen[g].bias = false;
        }
        return gen;
    }

    // Spatial-frequency tables, one per distinct decorrelation distance of 'gen' (in order of first appearance):
    // freq[t] = sos_preset(preset, lambda_t); tab[g] = table index of generator g
    // - 'preset' must be a known preset (checked by the caller with qd_gbsm_n_sin)
    // - Distances are grouped by exact equality: equal input values give identical tables
    // - 'rotation' [3, 3] turns every table (freq * rotation.t()); empty = the preset as it is
    void qd_gbsm_freq(const std::string &preset, const std::vector<qd_gbsm_gen> &gen, const arma::mat &rotation,
                      std::vector<arma::mat> &freq, std::vector<arma::uword> &tab)
    {
        freq.clear();
        tab.assign(gen.size(), 0);
        std::vector<double> lambda;
        for (size_t g = 0; g < gen.size(); ++g)
        {
            size_t t = 0;
            while (t < lambda.size() && lambda[t] != gen[g].lambda)
                ++t;
            if (t == lambda.size())
            {
                lambda.push_back(gen[g].lambda);
                freq.emplace_back();
                freq[t] = quadriga_lib::sos_preset<double>(preset, gen[g].lambda);
                if (!rotation.is_empty())
                    freq[t] = freq[t] * rotation.t();
            }
            tab[g] = (arma::uword)t;
        }
    }

    // Positions for the evaluation in the [n_link, 3] layout of sos_val: R = rx_pos, T = tx_pos broadcast to n_link
    // rows; z = 0 in 2D mode
    // - 'rx_pos' [3, n_link]; 'tx_pos' [3, 1] or [3, n_link] (both from qd_gbsm_cols); R and T [n_link, 3]
    void qd_gbsm_positions(const arma::mat &rx_pos, const arma::mat &tx_pos, bool horizontal,
                           arma::mat &R, arma::mat &T)
    {
        const arma::uword n_link = rx_pos.n_cols;
        R = rx_pos.t();
        if (tx_pos.n_cols == n_link)
            T = tx_pos.t();
        else
        {
            T.set_size(n_link, 3);
            for (arma::uword c = 0; c < 3; ++c)
                T.col(c).fill(tx_pos(c, 0));
        }
        if (horizontal)
            R.col(2).zeros(), T.col(2).zeros();
    }

    // Dual mobility: the two-device generator of sos_val for each column, owner o(g) of a mirror pair the generator of
    // lower index (self-mirrored: o(g) = g)
    // - Owner o: sos_val(freq of o, phases of o, R, T) with the Tx frequencies scaled to the decorrelation distance of
    //   the Tx side (the mirror partner, or lambda_tx for a self-mirrored generator); the partner g of o is the same
    //   field with R and T exchanged, so that swapping Tx and Rx exchanges the two columns bit for bit
    // - Self-mirrored with equal distances at both ends: reciprocal (the value does not change when Tx and Rx swap);
    //   otherwise (block 14 with different cluster angle spreads) not reciprocal
    struct qd_gbsm_dual
    {
        arma::uword owner; // Generator whose phases and Rx table define the field
        bool swapped;      // true: evaluated with R and T exchanged (partner of the owner)
        double scale;      // decorr_ratio of sos_val: Rx-side over Tx-side decorrelation distance of the owner
        bool reciprocal;   // reciprocal mode of sos_val
    };

    qd_gbsm_dual qd_gbsm_dual_of(const std::vector<qd_gbsm_gen> &gen, arma::uword g)
    {
        qd_gbsm_dual d;
        const arma::uword m = gen[g].mirror;
        d.owner = (m < g) ? m : g;
        d.swapped = d.owner != g;
        const qd_gbsm_gen &o = gen[d.owner];
        d.scale = o.lambda / o.lambda_tx;
        d.reciprocal = o.mirror == d.owner && d.scale == 1.0;
        return d;
    }

    // Normalized values of a phase set at a set of links
    // - gen, freq, tab: generator table (qd_gbsm_gen_lsf, _cluster or _ray) and spatial-frequency tables (qd_gbsm_freq)
    // - phase [n_sin, n_gen, 2]: slice 0 Rx side, slice 1 Tx side (mirror of slice 0)
    // - R, T [n_link, 3], n_link >= 1: positions from qd_gbsm_positions (T unused without dual mobility)
    // - floor_id: [n_link] or empty (all on floor 0)
    // - val [n_link, n_gen]: column g Normal(0,1), or Uniform(0,1) (map 0.5·erfc(-x/sqrt(2))) if gen[g].uniform
    // - Single mobility: field of g at R (phases slice0.col(g), table tab[g])
    // - Dual mobility (qd_gbsm_dual_of): the phases of the owner are slice0.col(g) for the owner, slice1.col(g) for its
    //   partner
    // - Floors: the phase offsets of the link's floor are added to all phases, so in dual mobility both devices of a
    //   link are evaluated on the link's floor
    // - One sos_val call per floor and group of columns with the same table and mode
    void qd_gbsm_eval(const std::vector<qd_gbsm_gen> &gen, const std::vector<arma::mat> &freq,
                      const std::vector<arma::uword> &tab, const arma::cube &phase,
                      const arma::mat &R, const arma::mat &T, const arma::u32_vec &floor_id,
                      bool dual, arma::mat &val)
    {
        const arma::uword n_link = R.n_rows, n_gen = (arma::uword)gen.size(), n_sin = phase.n_rows;

        val.set_size(n_link, n_gen);

        // Column groups: same table, scale, orientation and mode; single mobility: same table
        std::vector<qd_gbsm_dual> mode(n_gen);
        std::vector<arma::uword> group_of(n_gen);
        std::vector<arma::uword> group_first; // first column of each group
        for (arma::uword g = 0; g < n_gen; ++g)
        {
            if (dual)
                mode[g] = qd_gbsm_dual_of(gen, g);
            else
                mode[g].owner = g, mode[g].swapped = false, mode[g].scale = 1.0, mode[g].reciprocal = true;
            arma::uword k = 0;
            for (; k < (arma::uword)group_first.size(); ++k)
            {
                const qd_gbsm_dual &a = mode[group_first[k]], &b = mode[g];
                if (tab[a.owner] == tab[b.owner] && a.scale == b.scale && a.swapped == b.swapped && a.reciprocal == b.reciprocal)
                    break;
            }
            if (k == (arma::uword)group_first.size())
                group_first.push_back(g);
            group_of[g] = k;
        }

        // Links grouped by floor ID (ordered map: the groups are processed in increasing order of the ID)
        std::map<arma::uword, std::vector<arma::uword>> floors;
        if (floor_id.empty())
            floors[0] = {};
        else
            for (arma::uword l = 0; l < n_link; ++l)
                floors[floor_id.at(l)].push_back(l);
        const bool one_group = floors.size() == 1; // all links in their order, no copies of the positions

        // Phase offsets of floor q, [n_sin]: 2·pi·(q mod N)·n/N + psi_(q div N)(n)
        // - N = n_sin; psi_0 = 0; psi_b(n) = 2·pi·u_n for b >= 1, with u_n the n-th value of qd_rng_uniform of the
        //   stream qd_rng(b)
        // - Two floors in the same block of N IDs have the cross-correlation (1/N)·sum_n cos(Delta_q(n) - Delta_q'(n))
        //   = 0 at zero horizontal lag; floors in different blocks a random one with standard deviation 1/sqrt(2N)
        // - Phase offsets instead of a coordinate offset per floor: they work in 2D and 3D mode, keep the mirror
        //   relations, need no large coordinates (which would push small decorrelation distances towards the
        //   precision limit of the kernels) and give exactly zero correlation at zero horizontal lag (UTs stacked
        //   above each other, the most relevant case) within a block of N floor IDs
        // - At other horizontal lags the cross-correlation of two floors is not zero (up to about 0.16 for 256
        //   sinusoids), the same level as for random offsets; mirror relations and swap reciprocity hold per floor
        // - Dual mobility: the offsets are added on both sides, so a Tx device on another floor than its Rx (a D2D
        //   link between two floors) is evaluated on the floor of the Rx
        auto floor_offset = [n_sin](arma::uword q)
        {
            const double two_pi = 6.283185307179586;
            const arma::uword k = q % n_sin, blk = q / n_sin;
            arma::vec offset(n_sin);
            for (arma::uword n = 0; n < n_sin; ++n) // k·n is reduced modulo N, which keeps the argument below 2·pi
                offset.at(n) = two_pi * (double)((k * n) % n_sin) / (double)n_sin;
            if (blk > 0)
            {
                std::mt19937_64 rng = qd_rng((arma::sword)blk);
                for (arma::uword n = 0; n < n_sin; ++n)
                    offset.at(n) += two_pi * qd_rng_uniform(rng);
            }
            return offset;
        };

        for (const auto &fl : floors)
        {
            arma::uvec L;
            arma::mat RL, TL;
            if (!one_group)
            {
                L = arma::conv_to<arma::uvec>::from(fl.second);
                RL = R.rows(L);
                if (dual)
                    TL = T.rows(L);
            }
            const arma::uword n_fl = one_group ? n_link : L.n_elem;
            const arma::mat &Rf = one_group ? R : RL, &Tf = one_group ? T : TL;

            arma::vec offset;
            if (fl.first != 0)
                offset = floor_offset(fl.first);

            for (arma::uword k = 0; k < (arma::uword)group_first.size(); ++k)
            {
                std::vector<arma::uword> cols;
                for (arma::uword g = 0; g < n_gen; ++g)
                    if (group_of[g] == k)
                        cols.push_back(g);
                const qd_gbsm_dual &md = mode[group_first[k]];
                const quadriga_lib::flag_list md_flags = md.reciprocal ? quadriga_lib::flag_list() : quadriga_lib::flag_list("directed");

                arma::mat ph(n_sin, cols.size());
                for (arma::uword i = 0; i < (arma::uword)cols.size(); ++i)
                {
                    ph.col(i) = phase.slice(md.swapped ? 1 : 0).col(cols[i]);
                    if (fl.first != 0)
                        ph.col(i) += offset;
                }

                arma::mat v;
                if (!dual)
                    quadriga_lib::sos_val<double>(freq[tab[md.owner]], ph, Rf, v, {}, {}, {}, 1.0, 0);
                else if (md.swapped)
                    quadriga_lib::sos_val<double>(freq[tab[md.owner]], ph, Tf, v, {}, md_flags, Rf, md.scale, 0);
                else
                    quadriga_lib::sos_val<double>(freq[tab[md.owner]], ph, Rf, v, {}, md_flags, Tf, md.scale, 0);

                for (arma::uword i = 0; i < (arma::uword)cols.size(); ++i)
                {
                    const double *pv = v.colptr(i);
                    double *po = val.colptr(cols[i]);
                    for (arma::uword j = 0; j < n_fl; ++j)
                        po[one_group ? j : L.at(j)] = pv[j];
                }
            }
        }

        // Uniform generators
        const double rsqrt2 = std::sqrt(0.5);
        for (arma::uword g = 0; g < n_gen; ++g)
            if (gen[g].uniform)
            {
                double *pv = val.colptr(g);
                for (arma::uword l = 0; l < n_link; ++l)
                    pv[l] = 0.5 * std::erfc(-pv[l] * rsqrt2);
            }
    }

    // Bias removal of the generators with gen[g].bias (Normal fields), in place
    // - P0 [n_sin, n_gen]: Rx-side phases; R, T [n_pos, 3], n_pos > 2: the links where the fields are evaluated
    // - Single mobility: each field over R. Dual mobility: each owner (qd_gbsm_dual_of) over the links with its
    //   two-device mode, so that its link mean is zero; its partner, the same field with Tx and Rx exchanged, is not
    //   corrected
    // - One sos_remove_bias call per group of columns with the same table and mode; the offset is computed per column,
    //   so the result equals one call per generator
    void qd_gbsm_remove_bias(const std::vector<qd_gbsm_gen> &gen, const std::vector<arma::mat> &freq,
                             const std::vector<arma::uword> &tab, arma::mat &P0, const arma::mat &R,
                             const arma::mat &T, bool dual)
    {
        const arma::uword n_gen = (arma::uword)gen.size();
        std::vector<bool> done(n_gen, false);
        for (arma::uword g0 = 0; g0 < n_gen; ++g0)
        {
            const qd_gbsm_dual m0 = qd_gbsm_dual_of(gen, g0);
            if (!gen[g0].bias || done[g0] || (dual && m0.swapped))
                continue;

            std::vector<arma::uword> cols;
            for (arma::uword g = g0; g < n_gen; ++g)
            {
                if (!gen[g].bias || done[g] || tab[g] != tab[g0])
                    continue;
                if (dual)
                {
                    const qd_gbsm_dual m = qd_gbsm_dual_of(gen, g);
                    if (m.swapped || m.scale != m0.scale || m.reciprocal != m0.reciprocal)
                        continue;
                }
                cols.push_back(g), done[g] = true;
            }

            arma::mat ph(P0.n_rows, cols.size());
            for (arma::uword i = 0; i < (arma::uword)cols.size(); ++i)
                ph.col(i) = P0.col(cols[i]);
            if (dual)
                quadriga_lib::sos_remove_bias<double>(freq[tab[g0]], ph, R, {}, m0.reciprocal ? quadriga_lib::flag_list() : quadriga_lib::flag_list("directed"), T, m0.scale);
            else
                quadriga_lib::sos_remove_bias<double>(freq[tab[g0]], ph, R);
            for (arma::uword i = 0; i < (arma::uword)cols.size(); ++i)
                P0.col(cols[i]) = ph.col(i);
        }
    }
}

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# gbsm_init
Draw the SOS phases of one random set of a BS site and scenario

- The GBSM needs random values that change smoothly with the position, so that nearby links get similar large-scale
  parameters, clusters and rays (spatial consistency, TR 38.901 clause 7.6.3). They come in two steps: this function
  draws the random phases (SOS phases) of the sum-of-sinusoids generators of one random set ([[random_sets]]), and
  [[gbsm_draw]] evaluates them at the links
- One call per BS site, scenario and set; store `sos_phase` and `sos_rotation`, or the seed, to evaluate the same fields
  again along tracks or on maps
- With link positions, the `"lsf"` set is corrected so that the mean of its values over these links is 0 (bias removal,
  Notes); without positions, as in TR 38.901, it is not

## Declaration:
```
arma::cube quadriga_lib::gbsm_init(
    const std::unordered_map<std::string, double> &scenpar,
    const std::string &set_type,
    const flag_list &flags = {},
    arma::sword i_freq = -1,
    arma::sword seed = -1,
    const std::string &preset = "Exp256",
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    arma::mat *sos_rotation = nullptr);
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters` and `NumSubPaths` (the size of the
  set) and, for the bias removal, the decorrelation distances of the `"lsf"` set
- **`set_type`** — Random set: `"lsf"`, `"cluster"`, `"clsf"` or `"ray"`, see [[random_sets]]
- **`flags`** *(optional)* — Options of the bias removal ([usage notes](cpp_api.html#sec-general-usage-notes)); default:
  none
  - `"dual"`: Tx and Rx both move, as in [[gbsm_draw]]
  - `"3d"`: 3D mode, as in [[gbsm_draw]]; without it, 2D mode (TR); `"3D"` is accepted too
- **`i_freq`** *(optional)* — Index into `center_freq`, 0-based: for `"clsf"` the set of that frequency, >= 0;
  for `"ray"` -1 = one set for all frequencies (`"quadriga"`), else the set of that frequency (TR methods); not used by
  the other sets
- **`seed`** *(optional)* — Seed of the site and scenario, the same for all sets, >= 0; -1: drawn from the system random
  device, new SOS phases on each call
- **`preset`** *(optional)* — Sum-of-sinusoids preset, see [[sos_preset]]; sets the number of sinusoids per generator,
  `n_sin` (e.g. 256 for `"Exp256"`); default: `"Exp256"` (TR 38.901 clause 7.4.4); `"Comb256"`, smooth at
  distance 0, suits `"quadriga"` and tracks (the layout functions use it for `"quadriga"`)
- **`tx_pos`**, **`rx_pos`** *(optional)* — Link positions in m for the bias removal of the `"lsf"` set, as in
  [[gbsm_draw]]; `rx_pos` with at least 3 links turns the bias removal on, `tx_pos` is needed with `"dual"`; other sets
  throw; omitted: no bias removal; `[3, n_link]`, or `[3, 1]` or `[1, 3]` for all links (Tx), `[3, n_link]` (Rx)

## Output:
- **`sos_rotation`** *(optional)* — Random rotation of the spatial frequencies (used by [[gbsm_draw]]); not requested:
  no rotation; `[3, 3]`

## Returns:
- SOS phases `sos_phase` in rad (used by [[gbsm_draw]]), in [-pi, pi), row = sinusoid, column = generator; slice 0 =
  Rx side, slice 1 = Tx side; `[n_sin, n_gen, 2]`

## Notes:
- **Bias removal**: [[sos_remove_bias]] sets the sample mean of columns 0 to 8 of the `"lsf"` set over the links (in 2D
  mode all on floor 0) to 0, so the mean LSPs of a drop do not vary from drop to drop; with `"dual"`, columns 4 (ASA)
  and 6 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- **Rotation** (`sos_rotation` requested): the random rotation of the spatial frequencies that [[sos_init]] draws for
  the seed of the set, one for all generators of the set; without it, far-apart links keep a correlation residual of
  rms $1/\sqrt{2\, n_\mathrm{sin}}$ that is the same in every drop
  ([SOS section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)). The bias removal uses the rotated
  frequencies, so pass the same `sos_rotation` to [[gbsm_draw]]
- **Sample correlation**: within one drop, the columns of a set keep a sample cross-correlation of rms about
  $1/\sqrt{2\, n_\mathrm{sin}}$ (0.04 for 256 sinusoids, also with the rotation), so the inter-LSP correlations of one
  drop of 3000 links differ from those of the conf file by about 0.04 rms, single pairs by up to about 0.15; this
  averages out over drops
- **Reproducibility**: the SOS phases and the rotation are a fixed function of `seed`, `set_type` and `i_freq`, equal on
  all platforms within rounding (bias-removed `"lsf"` phases within about 2e-14 rad; they also depend on whether the
  rotation is requested); the sets are independent; each scenario of a site needs its own seed
- **`NumClusters = 1`**: all sets but `"lsf"` and `"cluster"` (5 columns) are empty
- **TR 38.901 clause 7.4.4 literally**: the default preset `Exp256` and no positions (no bias removal)

## See also:
- [[gbsm_draw]] (evaluates the SOS phases at the links)
- [[sos_init]], [[sos_val]] (SOS phases, rotation and evaluation of one generator)
- [[sos_remove_bias]] (the bias removal)
MD!*/

arma::cube quadriga_lib::gbsm_init(const std::unordered_map<std::string, double> &scenpar,
                                   const std::string &set_type_in,
                                   const flag_list &flags_in,
                                   arma::sword i_freq,
                                   arma::sword seed,
                                   const std::string &preset,
                                   const double_mat &tx_pos_in,
                                   const double_mat &rx_pos_in,
                                   arma::mat *sos_rotation)
{
    const arma::mat tx_pos = tx_pos_in.view<double>();
    const arma::mat rx_pos = rx_pos_in.view<double>();
    arma::mat *rotation = sos_rotation;
    // Validation
    std::string set_type;
    arma::sword set_id;
    qd_gbsm_set(set_type_in, i_freq, set_type, set_id);
    const bool lsf = set_type == "lsf";
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= -1.");

    const arma::uword n_sin = qd_gbsm_n_sin(preset);
    if (n_sin == 0)
        throw std::invalid_argument("Input 'preset' is not a known preset.");

    std::unordered_map<std::string, double> sp = scenpar;
    quadriga_lib::scenpar_validate(sp);

    if (!lsf && (!tx_pos.empty() || !rx_pos.empty()))
        throw std::invalid_argument("Inputs 'tx_pos' and 'rx_pos' are used for set type 'lsf' only.");
    const flag_list flags = qd_gbsm_flags(flags_in);
    flags.check({"dual", "3d"});
    const bool dual = flags.has("dual"), horizontal = !flags.has("3d");

    const arma::mat tx = !tx_pos.empty() ? qd_gbsm_cols(tx_pos) : arma::mat(),
                    rx = !rx_pos.empty() ? qd_gbsm_cols(rx_pos) : arma::mat();
    qd_gbsm_check_links(!tx_pos.empty() ? &tx : nullptr, !rx_pos.empty() ? &rx : nullptr);
    const arma::uword n_link = rx.n_cols;
    if (lsf && !tx_pos.empty() && rx_pos.n_rows == 0) // rx_pos not given; [3, 0] = no links
        throw std::invalid_argument("Input 'rx_pos' is required with 'tx_pos': the positions are those of the bias removal.");
    const bool do_bias = lsf && n_link > 2; // The bias removal runs exactly when positions are given
    if (do_bias && dual && tx_pos.empty())
        throw std::invalid_argument("Input 'tx_pos' is required for the bias removal with dual mobility.");

    // The decorrelation distances of the "ray" generators are not used here (no bias removal)
    const bool ray = set_type == "ray";
    const std::vector<qd_gbsm_gen> gen = lsf ? qd_gbsm_gen_lsf(sp)
                                             : (ray ? qd_gbsm_gen_ray(sp, 0.1, 0.1) : qd_gbsm_gen_cluster(sp, set_id));
    const arma::uword n_gen = qd_gbsm_n_gen(sp, set_type, set_id);
    arma::cube phase(n_sin, n_gen, 2, arma::fill::none);
    // Seed of a "cluster" or "ray" set (qd_derive_seed): tag set_id + 2 (set_id >= -1), "cluster" 1 shared, 2 + k
    // frequency k; "ray" the same plus 2^63 + 2^32
    auto derive_seed = [ray](arma::sword seed, arma::sword set_id)
    { return qd_derive_seed(seed, (ray ? (1ULL << 63) + (1ULL << 32) : 0ULL) + (unsigned long long)(set_id + 2)); };

    // Raw phases of the Rx side and, when requested, the rotation of the spatial frequencies (sos_init of the set's seed)
    const arma::sword set_seed = lsf ? seed : derive_seed(seed, set_id);
    if (n_gen == 0) // N = 0: empty "cluster" or "ray" set, sos_init rejects zero generators
    {
        if (rotation != nullptr)
            quadriga_lib::sos_init<double>(1, 1, set_seed, rotation);
        return phase;
    }
    arma::mat rot;
    arma::mat P0 = quadriga_lib::sos_init<double>(n_sin, n_gen, set_seed, rotation != nullptr ? &rot : nullptr);

    // "lsf" bias removal over the links where the fields are evaluated, before the mirroring
    // - Each Normal field is corrected once, with its own frequencies; the Tx side is then copied from the corrected
    //   phases. QuaDRiGa's init_sos corrected before the mirroring, so the ASD/ASA and ESD/ESA phases carried a
    //   correction computed with the partner's frequencies, which left a non-zero drop mean whenever the two
    //   decorrelation distances differ (also in single mobility)
    // - Consequences for gbsm_draw at the same positions: in single mobility the link mean of columns 0 to 8 is 0; in
    //   dual mobility the link mean of DS, KF, SF, ASD, ESD, XPR and TOA is 0, while ASA and ESA (the ASD and ESD
    //   fields with Tx and Rx exchanged) are not corrected: one phase offset cannot zero both means
    // - 2D mode: one offset per generator cannot zero the means of several floor fields at once, so all positions
    //   are corrected as floor 0; in 3D mode the correction covers all positions as one 3D field
    if (do_bias)
    {
        std::vector<arma::mat> freq;
        std::vector<arma::uword> tab;
        qd_gbsm_freq(preset, gen, rot, freq, tab);

        arma::mat R, T;
        qd_gbsm_positions(rx, !tx_pos.empty() ? tx : rx, horizontal, R, T);
        qd_gbsm_remove_bias(gen, freq, tab, P0, R, T, dual);
    }

    // Output: slice 0 = Rx side, slice 1 = mirror of the Rx side
    for (arma::uword g = 0; g < n_gen; ++g)
    {
        phase.slice(0).col(g) = P0.col(g);
        phase.slice(1).col(g) = P0.col(gen[g].mirror);
    }
    if (rotation != nullptr)
        *rotation = rot;
    return phase;
}

/*!MD
# gbsm_draw
Evaluate a random set at the links: spatially correlated random values

- Second step of the random values of the GBSM: evaluates the SOS phases of [[gbsm_init]] at the link positions, one
  column per generator, as [[sos_val]] with `sos_rotation`. Nearby links get similar values, links far apart
  independent ones; the sets and their columns are listed in [[random_sets]]
- The value of a link depends neither on the other links nor on the other columns; without the flag `"dual"` not on
  `tx_pos`
- 2D mode (default, as in the TR): the values are correlated in the x-y plane, and links on different floors get
  independent values; 3D mode (flag `"3d"`): correlated over the height as well

## Declaration:
```
arma::mat quadriga_lib::gbsm_draw(
    const std::unordered_map<std::string, double> &scenpar,
    const std::string &set_type,
    const arma::cube &sos_phase,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const flag_list &flags = {},
    arma::sword i_freq = -1,
    const double_mat &sos_rotation = {},
    const std::string &preset = "Exp256",
    const arma::u32_vec &floor_id = {},
    const double_list &center_freq = {});
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: the decorrelation distances of the set (see
  [[random_sets]]), `NumClusters` and `NumSubPaths` (the size of the set) and, for `"ray"`, the `PerClusterDS*` keys,
  `PerClusterAS_A` and `PerClusterAS_D`
- **`set_type`** — Random set: `"lsf"`, `"cluster"`, `"clsf"` or `"ray"`; the one used for [[gbsm_init]]
- **`sos_phase`** — SOS phases (from [[gbsm_init]]); `n_sin` sinusoids (set by `preset`) for each of the
  `n_gen` columns of the set; `[n_sin, n_gen, 2]`
- **`tx_pos`** — Tx positions in m; used only with `"dual"`, else it may be empty; `[3, n_link]`, or `[3, 1]` or
  `[1, 3]` for all links
- **`rx_pos`** — Rx positions in m; empty = no links; `[3, n_link]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"dual"`: Tx and Rx both move (Notes, **Both ends move**)
  - `"3d"`: 3D mode; without it, 2D mode (TR); `"3D"` is accepted too
- **`i_freq`** *(optional)* — Frequency index of the set, as for [[gbsm_init]]; not used by `"lsf"` and `"cluster"`
- **`sos_rotation`** *(optional)* — Rotation of the spatial frequencies (from [[gbsm_init]]), orthogonal within 1e-6;
  omitted = no rotation; `[3, 3]`
- **`preset`** *(optional)* — Preset of [[gbsm_init]]; default: `"Exp256"`
- **`floor_id`** *(optional)* — Floor number of the UT per link, ground floor 0 (`n_fl - 1` for the UT heights of TR
  38.901 Table 7.2-1, 0 for outdoor UTs); omitted = floor 0; 2D mode only; `[n_link]`
- **`center_freq`** *(optional)* — Center frequencies in Hz, > 0; required by the `"ray"` sets, whose block 14 uses the
  c_DS of frequency `i_freq` or, for `i_freq = -1`, their mean c_DS: pass the list of the simulation (for -1 the same
  list as to [[ssf_rays]]); not used by the other sets; `[n_freq]`

## Returns:
- Random values `rnd` (used by [[lsp_generate]], [[path_loss]], [[ssf_clusters]], [[ssf_rays]]); `[n_link, n_gen]`

## Notes:
- **Both ends move** (`"dual"`): each column is the two-device generator of [[sos_val]] with the decorrelation distance
  of the column at the Rx and that of its mirror generator at the Tx (e.g. departure and arrival quantities exchange).
  While one end stays, a column changes as without the flag; when one end moves far, the link decorrelates. Swapping Tx
  and Rx exchanges the mirror columns; a self-mirrored column keeps its value, except block 14 of the `"ray"` set with
  `i_freq = -1` when `PerClusterAS_D` and `PerClusterAS_A` differ. Every column keeps its distribution
- **Floors in 2D mode**: links with equal `floor_id` share one field, fields of different floors are uncorrelated at
  equal horizontal positions (TR 38.901 Table 7.5-6 note 3 and clause 7.6.3.3): exactly for IDs in the same group of
  `n_sin` consecutive IDs (0 to `n_sin - 1`, ...), otherwise up to a random residual of standard deviation
  $1/\sqrt{2\, n_\mathrm{sin}}$. With `"dual"`, both devices of a link are on the link's floor
- **3D mode**: the height separates the floors, so UTs on different floors are correlated by the ACF of their height
  difference. The per-link statistics are the same in both modes
- **Precision**: the values are within $4 \cdot 10^{-7} \sqrt{2\, n_\mathrm{sin}}$ of a double-precision evaluation
  (`n_sin` sinusoids per generator); the self-mirrored columns with `"dual"` within about 1.7 times that
- **Empty sets**: with `NumClusters = 1`, the sets `"clsf"` and `"ray"` are empty, give `[n_link, 0]` and accept any empty
  `sos_phase`; `"cluster"` keeps the 5 columns of the LOS visibility region
- **Mismatches not detected**: the SOS phases of another set or preset of the same size are not detected

## See also:
- [[gbsm_init]] (the SOS phases and the rotation)
- [[random_sets]] (the sets and their columns)
- [[lsp_generate]] (the large-scale parameters from the `"lsf"` set)
- [[path_loss]] (column 10 of the `"lsf"` set as `rnd_he`)
- [[ssf_clusters]] (the clusters from the `"cluster"` and `"clsf"` sets)
- [[ssf_rays]] (the rays from the `"ray"` sets)
MD!*/

arma::mat quadriga_lib::gbsm_draw(const std::unordered_map<std::string, double> &scenpar,
                                  const std::string &set_type_in,
                                  const arma::cube &sos_phase,
                                  const double_mat &tx_pos_in,
                                  const double_mat &rx_pos_in,
                                  const flag_list &flags_in,
                                  arma::sword i_freq,
                                  const double_mat &sos_rotation,
                                  const std::string &preset,
                                  const arma::u32_vec &floor_id,
                                  const double_list &center_freq_in)
{
    const arma::cube &phase = sos_phase;
    const arma::mat rx_pos = rx_pos_in.view<double>();
    const arma::mat rotation = sos_rotation.view<double>();
    const arma::vec &center_freq = center_freq_in.vec();

    // Validation, before any output is touched; 'center_freq' is used by the "ray" sets only
    std::string set_type;
    arma::sword set_id;
    qd_gbsm_set(set_type_in, i_freq, set_type, set_id);
    const bool lsf = set_type == "lsf";
    const flag_list flags = qd_gbsm_flags(flags_in);
    flags.check({"dual", "3d"});
    const bool dual = flags.has("dual"), horizontal = !flags.has("3d");
    // Without "dual" the Tx positions are not used and may be empty
    const arma::mat tx_view = tx_pos_in.view<double>();
    const bool tx_given = !tx_view.empty();
    const arma::mat rx = qd_gbsm_cols(rx_pos);
    if (dual && !tx_given && rx.n_cols > 0)
        throw std::invalid_argument("Input 'tx_pos' is required with the flag 'dual'.");
    const arma::mat tx = tx_given ? qd_gbsm_cols(tx_view) : rx;
    qd_gbsm_check_links(&tx, &rx);
    const arma::uword n_link = rx.n_cols;
    const arma::uword n_sin = qd_gbsm_n_sin(preset);
    if (n_sin == 0)
        throw std::invalid_argument("Input 'preset' is not a known preset.");

    std::unordered_map<std::string, double> sp = scenpar;
    quadriga_lib::scenpar_validate(sp);
    const arma::uword n_gen = qd_gbsm_n_gen(sp, set_type, set_id);

    // An empty set accepts any empty cube (MATLAB passes zeros(n_sin, 0, 2) as 0x0x0)
    if (n_gen == 0 ? phase.n_elem != 0 : (phase.n_rows != n_sin || phase.n_cols != n_gen || phase.n_slices != 2))
        throw std::invalid_argument("Input 'sos_phase' must have size [" + std::to_string(n_sin) + ", " + std::to_string(n_gen) +
                                    ", 2] for preset '" + preset + (lsf ? "'." : "' and this set."));
    if (!phase.is_finite())
        throw std::invalid_argument("Input 'sos_phase' must be finite.");
    if (!floor_id.empty() && floor_id.n_elem != n_link)
        throw std::invalid_argument("Number of elements in 'floor_id' does not match number of columns in 'rx_pos'.");
    if (!floor_id.empty() && !horizontal)
        throw std::invalid_argument("Input 'floor_id' cannot be used with the flag '3d': in 3D mode the height separates the floors.");
    const bool ray = set_type == "ray", shared_ray = ray && set_id == -1;
    if (ray && center_freq.empty())
        throw std::invalid_argument("Input 'center_freq' is required for the 'ray' sets.");
    if (ray)
        qd_gbsm_check_fc(center_freq);
    if (ray && set_id >= (arma::sword)center_freq.n_elem)
        throw std::invalid_argument("Input 'i_freq' must be below the number of frequencies in 'center_freq' for the 'ray' sets.");
    if (!rotation.is_empty())
    {
        if (rotation.n_rows != 3 || rotation.n_cols != 3 || !rotation.is_finite())
            throw std::invalid_argument("Input 'sos_rotation' must be a finite 3x3 matrix or empty.");
        if (arma::abs(rotation.t() * rotation - arma::eye(3, 3)).max() > 1.0e-6)
            throw std::invalid_argument("Input 'sos_rotation' must be orthogonal (sos_rotation' * sos_rotation = I within 1e-6).");
    }

    arma::mat rnd;
    if (n_link == 0 || n_gen == 0)
    {
        rnd.set_size(n_link, n_gen);
        return rnd;
    }

    // Decorrelation distance of the ray delays (block 14 of the "ray" sets; TR 38.901 Table 7.5-6)
    // - lambda_tau = 1.6·c·cDS/cASA, limited to 0.1 m ... 10 km; cDS the cluster delay spread at frequency set_id
    //   (set k) or its mean over the frequencies (shared set), cASA the cluster ASA in rad; cDS = 0 gives 0.1 m,
    //   cASA = 0 < cDS gives 10 km; all other "ray" generators use SC_lambda (0 -> 0.1 m)
    // - Dual mobility: the Tx side uses the cluster ASD in place of the ASA (the rays at the Tx have the departure spread)
    double lambda_14 = 0.1, lambda_14_tx = 0.1;
    if (ray)
    {
        double cds = 0.0;
        if (shared_ray)
        {
            for (arma::uword k = 0; k < center_freq.n_elem; ++k)
                cds += qd_gbsm_cds(sp, center_freq.at(k));
            cds /= (double)center_freq.n_elem;
        }
        else
            cds = qd_gbsm_cds(sp, center_freq.at((arma::uword)set_id));
        auto lambda_tau = [cds](double cas_deg)
        {
            const double cas = cas_deg * 0.017453292519943295;
            if (cds <= 0.0)
                return 0.1;
            return (cas > 0.0) ? std::min(std::max(1.6 * qd_speed_of_light * cds / cas, 0.1), 1.0e4) : 1.0e4;
        };
        lambda_14 = lambda_tau(sp.at("PerClusterAS_A"));
        lambda_14_tx = lambda_tau(sp.at("PerClusterAS_D"));
    }

    const std::vector<qd_gbsm_gen> gen = lsf ? qd_gbsm_gen_lsf(sp)
                                             : (ray ? qd_gbsm_gen_ray(sp, lambda_14, lambda_14_tx) : qd_gbsm_gen_cluster(sp, set_id));

    std::vector<arma::mat> freq;
    std::vector<arma::uword> tab;
    qd_gbsm_freq(preset, gen, rotation, freq, tab);

    arma::mat R, T;
    qd_gbsm_positions(rx, tx, horizontal, R, T);

    qd_gbsm_eval(gen, freq, tab, phase, R, T, floor_id, dual, rnd);
    return rnd;
}
