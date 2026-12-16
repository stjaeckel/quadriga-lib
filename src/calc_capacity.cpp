// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "qd_helpers_shared.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
    using qd_cxd = std::complex<double>;
    constexpr double qd_cap_nan = std::numeric_limits<double>::quiet_NaN();

    // Precoder and receiver flags; a call takes at most one. The downlink-only and uplink-only ones
    const std::vector<std::string> qd_cap_schemes = {"dpc", "mrt", "zf", "rzf", "mrc", "mmse", "sic", "mac"};
    const std::vector<std::string> qd_cap_down_modes = {"dpc", "mrt", "rzf"};
    const std::vector<std::string> qd_cap_up_modes = {"mrc", "mmse", "sic", "mac"};

    // Cholesky factor of the Hermitian positive definite matrix A [n, n] in place (lower triangle, A = L L^H; the upper
    // triangle is left as it was). Returns log2 det A, or NaN if A is not positive definite or not finite.
    double qd_cap_chol(arma::cx_mat &A)
    {
        const arma::uword n = A.n_rows;
        double logdet = 0.0;
        for (arma::uword j = 0; j < n; ++j)
        {
            double d = A.at(j, j).real();
            for (arma::uword k = 0; k < j; ++k)
                d -= std::norm(A.at(j, k));
            if (!(d > 0.0) || d == arma::datum::inf) // Also NaN or Inf entries
                return qd_cap_nan;
            const double l = std::sqrt(d);
            A.at(j, j) = l;
            logdet += std::log(d);
            for (arma::uword i = j + 1; i < n; ++i)
            {
                qd_cxd s = A.at(i, j);
                for (arma::uword k = 0; k < j; ++k)
                    s -= A.at(i, k) * std::conj(A.at(j, k));
                A.at(i, j) = s / l;
            }
        }
        return logdet / std::log(2.0);
    }

    // X = L^-1 X with the lower triangular factor L [n, n] of qd_cap_chol, X [n, m]
    void qd_cap_solve(const arma::cx_mat &L, arma::cx_mat &X)
    {
        for (arma::uword c = 0; c < X.n_cols; ++c)
        {
            qd_cxd *x = X.colptr(c);
            for (arma::uword i = 0; i < X.n_rows; ++i)
            {
                qd_cxd s = x[i];
                for (arma::uword k = 0; k < i; ++k)
                    s -= L.at(i, k) * x[k];
                x[i] = s / L.at(i, i);
            }
        }
    }

    // The smaller Gram matrix of X [n_r, n_t]: X X^H if n_r <= n_t, else X^H X; [m, m] with m = min(n_r, n_t), exactly
    // Hermitian. Returns its trace.
    double qd_cap_gram(const arma::cx_mat &X, arma::cx_mat &A)
    {
        const bool rows = X.n_rows <= X.n_cols;
        const arma::uword m = rows ? X.n_rows : X.n_cols, len = rows ? X.n_cols : X.n_rows;
        A.set_size(m, m);
        double trace = 0.0;
        for (arma::uword q = 0; q < m; ++q)
        {
            for (arma::uword p = 0; p <= q; ++p)
            {
                qd_cxd s = 0.0;
                for (arma::uword i = 0; i < len; ++i)
                    s += rows ? X.at(p, i) * std::conj(X.at(q, i)) : std::conj(X.at(i, p)) * X.at(i, q);
                A.at(p, q) = s;
                A.at(q, p) = std::conj(s);
            }
            A.at(q, q) = A.at(q, q).real();
            trace += A.at(q, q).real();
        }
        return trace;
    }

    // Water-filling with the total power 1 over the stream gains lambda >= 0: p_i = (mu - 1 / lambda_i)^+ with
    // sum p_i = 1 (Telatar 1999, Sec. 3.1). Returns the powers [n].
    arma::vec qd_cap_waterfill(const arma::vec &lambda)
    {
        const arma::uvec order = arma::sort_index(lambda, "descend");
        arma::uword k = 0; // Streams with gain
        while (k < lambda.n_elem && lambda[order[k]] > 0.0)
            ++k;
        double mu = 0.0;
        for (; k > 0; --k)
        {
            double s = 1.0;
            for (arma::uword i = 0; i < k; ++i)
                s += 1.0 / lambda[order[i]];
            mu = s / double(k);
            if (mu > 1.0 / lambda[order[k - 1]]) // The weakest stream still gets power
                break;
        }
        arma::vec p(lambda.n_elem, arma::fill::zeros);
        for (arma::uword i = 0; i < k; ++i)
            p[order[i]] = mu - 1.0 / lambda[order[i]];
        return p;
    }

    // X = L^-H X with the lower triangular factor L [n, n] of qd_cap_chol, X [n, m]
    void qd_cap_solve_h(const arma::cx_mat &L, arma::cx_mat &X)
    {
        const arma::uword n = L.n_rows;
        for (arma::uword c = 0; c < X.n_cols; ++c)
        {
            qd_cxd *x = X.colptr(c);
            for (arma::uword i = n; i-- > 0;)
            {
                qd_cxd s = x[i];
                for (arma::uword k = i + 1; k < n; ++k)
                    s -= std::conj(L.at(k, i)) * x[k];
                x[i] = s / L.at(i, i);
            }
        }
    }

    // X = A^-1 X for a small square matrix A [n, n] by Gaussian elimination with partial pivoting; A is changed
    void qd_cap_lu_solve(arma::cx_mat &A, arma::cx_mat &X)
    {
        const arma::uword n = A.n_rows;
        for (arma::uword j = 0; j < n; ++j)
        {
            arma::uword piv = j;
            for (arma::uword i = j + 1; i < n; ++i)
                if (std::abs(A.at(i, j)) > std::abs(A.at(piv, j)))
                    piv = i;
            if (piv != j)
                A.swap_rows(j, piv), X.swap_rows(j, piv);
            for (arma::uword i = j + 1; i < n; ++i)
            {
                const qd_cxd f = A.at(i, j) / A.at(j, j);
                for (arma::uword k = j; k < n; ++k)
                    A.at(i, k) -= f * A.at(j, k);
                for (arma::uword k = 0; k < X.n_cols; ++k)
                    X.at(i, k) -= f * X.at(j, k);
            }
        }
        for (arma::uword j = n; j-- > 0;)
            for (arma::uword k = 0; k < X.n_cols; ++k)
            {
                qd_cxd s = X.at(j, k);
                for (arma::uword i = j + 1; i < n; ++i)
                    s -= A.at(j, i) * X.at(i, k);
                X.at(j, k) = s / A.at(j, j);
            }
    }

    // (A + A^H) / 2
    arma::cx_mat qd_cap_herm(const arma::cx_mat &A)
    {
        return 0.5 * (A + A.t());
    }

    // Eigenvalues of the Hermitian positive semidefinite matrix A [n, n] with finite entries, in the order of
    // qd_jacobi_eigenvalues; eigenvectors in V if given
    arma::vec qd_cap_eig(arma::cx_mat A, arma::cx_mat *V = nullptr)
    {
        double trace = 0.0;
        for (arma::uword i = 0; i < A.n_rows; ++i)
            trace += std::abs(A.at(i, i).real());
        qd_jacobi_eigenvalues(A, trace, V);
        return arma::real(A.diag());
    }

    // A^e of the Hermitian positive semidefinite matrix A, eigenvalues up to 'floor' taken as 0 (a pseudo-inverse root
    // for e < 0)
    arma::cx_mat qd_cap_pow(const arma::cx_mat &A, double e, double floor = 0.0)
    {
        arma::cx_mat V;
        const arma::vec d = qd_cap_eig(A, &V);
        for (arma::uword i = 0; i < d.n_elem; ++i)
            V.col(i) *= (d[i] > floor) ? std::sqrt(std::pow(d[i], e)) : 0.0;
        return V * V.t();
    }

    // Blocks X_u [n_u, m] stacked to Xc [N, m]: if N < m, replaces them by Y_u [n_u, N] with Y Y^H = Xc Xc^H (the rows
    // of U diag(sqrt(l)) from Xc Xc^H = U diag(l) U^H), so that what depends on Xc only through Xc Xc^H costs O(N^3)
    // per step instead of O(m^3); false if a value is not finite
    bool qd_cap_reduce(std::vector<arma::cx_mat> &X)
    {
        const arma::uword m = X[0].n_cols;
        arma::uword N = 0;
        for (const auto &x : X)
            N += x.n_rows;
        if (N >= m)
            return true;
        arma::cx_mat Xc(N, m), M, U;
        arma::uword i = 0;
        for (const auto &x : X)
            Xc.rows(i, i + x.n_rows - 1) = x, i += x.n_rows;
        const double trace = qd_cap_gram(Xc, M);
        if (!std::isfinite(trace))
            return false;
        qd_jacobi_eigenvalues(M, trace, &U);
        for (arma::uword k = 0; k < N; ++k)
            U.col(k) *= std::sqrt(std::max(M.at(k, k).real(), 0.0));
        i = 0;
        for (auto &x : X)
            x = U.rows(i, i + x.n_rows - 1), i += x.n_rows;
        return true;
    }

    // Rates by successive decoding (uplink, dual uplink of DPC), the last user first: C_u = log2 det(I + sum_{l <= u} G_l Q_l G_l^H) -
    // log2 det(I + sum_{l < u} G_l Q_l G_l^H) for the (whitened) channels G_u [n_r, n_t,u] and the covariances Q_u
    arma::vec qd_cap_chain(const std::vector<arma::cx_mat> &G, const std::vector<arma::cx_mat> &Q)
    {
        const arma::uword n = G[0].n_rows;
        arma::vec share(G.size());
        arma::cx_mat T(n, n, arma::fill::eye);
        double prev = 0.0;
        for (arma::uword u = 0; u < G.size(); ++u)
        {
            T += G[u] * Q[u] * G[u].t();
            arma::cx_mat L = qd_cap_herm(T);
            const double cur = qd_cap_chol(L);
            share[u] = cur - prev, prev = cur;
        }
        return share;
    }

    // Sum capacity of a group of users by dirty-paper coding (DPC), from the dual uplink (Vishwanath et al. 2003):
    // C = max log2 det(I + sum_u H_u^H Q_u H_u) over Q_u >= 0 with sum_u tr Q_u = 1, the channels H_u [n_r, n_t] with
    // the SNR included and, interference-aware, whitened. Sum-power iterative water-filling (Jindal et al. 2005,
    // Sec. V) from Q_u = 0, with an exact line search between the iterate and the water-filling result, until the
    // duality gap is at most 1e-5 C + 1e-9 bit or after 300 iterations. Sets Q [K] and returns the shares of the users
    // by the chain rule, user 0 encoded first; NaN if a value is not finite. Each user has at least one Rx antenna,
    // n_t > 0.
    arma::vec qd_cap_dpc(const std::vector<arma::cx_mat> &H_in, std::vector<arma::cx_mat> &Q)
    {
        const arma::uword K = H_in.size();
        arma::vec fail(K);
        fail.fill(qd_cap_nan);
        arma::uword N = 0;
        for (const auto &x : H_in)
        {
            if (!x.is_finite())
                return fail;
            N += x.n_rows;
        }
        Q.resize(K);
        for (arma::uword u = 0; u < K; ++u)
            Q[u].zeros(H_in[u].n_rows, H_in[u].n_rows);

        // With fewer Rx than Tx antennas, everything depends on the stacked channel Hc [N, n_t] only through
        // M = Hc Hc^H, so F = U diag(sqrt(l)) [N, N] from M = U diag(l) U^H replaces it: each iteration then costs
        // O(min(n_t, N)^3)
        std::vector<arma::cx_mat> H = H_in;
        if (!qd_cap_reduce(H))
            return fail;
        const arma::uword r = H[0].n_cols;
        auto cov = [&](const std::vector<arma::cx_mat> &Qx) // I + sum_u H_u^H Q_u H_u
        {
            arma::cx_mat S(r, r, arma::fill::eye);
            for (arma::uword u = 0; u < K; ++u)
                S += H[u].t() * Qx[u] * H[u];
            return S;
        };

        arma::cx_mat S(r, r, arma::fill::eye);
        std::vector<arma::cx_mat> X(K), V(K), Qn(K);
        for (int it = 0;; ++it)
        {
            arma::cx_mat L = S;
            const double C = qd_cap_chol(L);
            if (std::isnan(C))
                return fail;

            // Duality gap with G_u = H_u S^-1 H_u^H: (max_u lambda_max(G_u) - sum_u tr(G_u Q_u)) / ln 2
            double l_max = 0.0, lin = 0.0;
            for (arma::uword u = 0; u < K; ++u)
            {
                arma::cx_mat A = H[u].t();
                qd_cap_solve(L, A);
                X[u] = qd_cap_herm(A.t() * A);
                if (!X[u].is_finite())
                    return fail;
                l_max = std::max(l_max, qd_cap_eig(X[u]).max());
                lin += arma::trace(X[u] * Q[u]).real();
            }
            const double gap = (l_max - lin) / std::log(2.0);
            if ((it > 0 && !(gap > 1e-5 * C + 1e-9)) || it == 300) // Also stops on NaN; at least one step (low SNR)
                break;

            // Water-filling with the total power 1 over the eigenmodes of the effective channels of all users,
            // H_u S_-u^-1 H_u^H = (I - G_u Q_u)^-1 G_u with S_-u the covariance without user u
            arma::vec omega(N);
            arma::uword i = 0;
            for (arma::uword u = 0; u < K; ++u)
            {
                const arma::uword n = X[u].n_rows;
                arma::cx_mat A = arma::eye<arma::cx_mat>(n, n) - X[u] * Q[u], Y = X[u];
                qd_cap_lu_solve(A, Y);
                omega.subvec(i, i + n - 1) = qd_cap_eig(qd_cap_herm(Y), &V[u]);
                i += n;
            }
            const arma::vec p = qd_cap_waterfill(omega);
            i = 0;
            for (arma::uword u = 0; u < K; ++u)
            {
                const arma::uword n = X[u].n_rows;
                Qn[u] = V[u] * arma::diagmat(arma::conv_to<arma::cx_vec>::from(p.subvec(i, i + n - 1))) * V[u].t();
                i += n;
            }

            // Exact line search on Q + t (Qn - Q), t in [0, 1]: with the eigenvalues nu_i of L^-1 Sn L^-H,
            // log det(S + t (Sn - S)) = log det S + sum_i log(1 + t (nu_i - 1)), concave in t. The first step is t = 1.
            double t = 1.0;
            if (it > 0)
            {
                arma::cx_mat Z = cov(Qn);
                qd_cap_solve(L, Z);
                Z = Z.t();
                qd_cap_solve(L, Z);
                const arma::vec mu = qd_cap_eig(qd_cap_herm(Z)) - 1.0;
                auto slope = [&](double x)
                {
                    double d = 0.0;
                    for (const double m : mu)
                        d += m / (1.0 + x * m);
                    return d;
                };
                if (slope(1.0) < 0.0) // The maximum is inside: bisection on the decreasing slope
                {
                    double a = 0.0, b = 1.0;
                    for (int j = 0; j < 60; ++j)
                    {
                        const double m = 0.5 * (a + b);
                        if (slope(m) > 0.0)
                            a = m;
                        else
                            b = m;
                    }
                    t = 0.5 * (a + b);
                }
            }
            for (arma::uword u = 0; u < K; ++u)
                Q[u] += t * (Qn[u] - Q[u]);
            S = cov(Q);
        }

        // Shares by the chain rule of the dual uplink with the channels H_u^H
        std::vector<arma::cx_mat> Hh(K);
        for (arma::uword u = 0; u < K; ++u)
            Hh[u] = H[u].t();
        return qd_cap_chain(Hh, Q);
    }

    // Covariances P_u [n_t, n_t] of the broadcast channel H_u [n_r, n_t] that reach the rates of the dual uplink
    // covariances Q_u, user 0 encoded first (Vishwanath et al. 2003; Jindal et al. 2005, eqs. (34)-(35), with the users
    // in reverse order): for u = K-1 ... 0, B = I + sum_{l < u} H_l^H Q_l H_l, A = I + H_u sum_{l > u} P_l H_u^H and
    // P_u = T Q_u T^H with T = B^-1/2 F G^H A^1/2 from the SVD B^-1/2 H_u^H A^-1/2 = F D G^H, written without the
    // SVD as T = B^-1 H_u^H A^-1/2 W A^1/2, W = (A^-1/2 H_u B^-1 H_u^H A^-1/2)^-1/2 (pseudo-inverse root)
    std::vector<arma::cx_mat> qd_cap_bc(const std::vector<arma::cx_mat> &H, const std::vector<arma::cx_mat> &Q)
    {
        const arma::uword K = H.size(), n_t = H[0].n_cols;
        std::vector<arma::cx_mat> B(K), P(K);
        arma::cx_mat Bs(n_t, n_t, arma::fill::eye), Ps(n_t, n_t, arma::fill::zeros);
        for (arma::uword u = 0; u < K; ++u)
            B[u] = Bs, Bs += H[u].t() * Q[u] * H[u];
        for (arma::uword u = K; u-- > 0;)
        {
            const arma::uword n_r = H[u].n_rows;
            arma::cx_mat L = B[u], BiH = H[u].t();
            qd_cap_chol(L);
            qd_cap_solve(L, BiH);
            qd_cap_solve_h(L, BiH);
            const arma::cx_mat A = qd_cap_herm(arma::eye<arma::cx_mat>(n_r, n_r) + H[u] * Ps * H[u].t());
            const arma::cx_mat Am = qd_cap_pow(A, -0.5), M = qd_cap_herm(Am * H[u] * BiH * Am);
            const arma::cx_mat W = qd_cap_pow(M, -0.5, 1e-12 * std::abs(arma::trace(M).real()));
            const arma::cx_mat T = BiH * Am * W * qd_cap_pow(A, 0.5);
            P[u] = qd_cap_herm(T * Q[u] * T.t());
            Ps += P[u];
        }
        return P;
    }

    // Linear precoder of a group: the users' channels H_u [n_r,u, n_t] with the SNR included, stacked to H [S, n_t]
    // with S = sum n_r,u streams. MRT: W = H^H; ZF: W = H^H (H H^H)^-1; RZF: W = H^H (H H^H + S I)^-1 (Bjoernson et
    // al. 2017, eq. (4.9), with the SNR in H). The columns are scaled to the norm 1 / sqrt(S), the power 1/S per
    // stream; zero columns stay zero. ZF works on the rows of H scaled to unit norm, which leaves its scaled columns
    // as they are and makes the test independent of the path gains. Returns W [n_t, S]: NaN if H is not finite, the
    // solve fails or, with RZF, the largest Cholesky pivot of the regularized Gram matrix exceeds 1e9 times the
    // smallest. Their ratio is a lower bound of its condition number, so it exceeds 1e9 only where the SNR with the
    // array gain, the largest eigenvalue of H H^H over S, does too. A probe against an mpmath reference on groups with
    // nearly equal channels gave rates within 1.1e-5 relative below the ratio 1e9, off by up to 6e-4 up to 1e10 and by
    // 6 % and more above. Empty where ZF cannot zero-force (S > n_t or the smallest eigenvalue of H H^H at most 1e-12
    // times its trace). mode: 1 = MRT, 2 = ZF, 3 = RZF. With 'waterfill' (ZF only): the stream powers water-fill with
    // the total power 1 over the gains |h_k w_k|^2 / noise_k of the unit-norm columns w_k, noise_k [S] the noise and
    // interference power at the Rx antenna of stream k (empty: 1)
    arma::cx_mat qd_cap_precoder(const std::vector<arma::cx_mat> &H_in, int mode, bool waterfill = false,
                                 const arma::vec &noise = {})
    {
        arma::cx_mat H;
        for (const auto &x : H_in)
            H = arma::join_cols(H, x);
        const arma::cx_mat H0 = waterfill ? H : arma::cx_mat();
        const arma::uword S = H.n_rows, n_t = H.n_cols;
        if (!H.is_finite())
            return arma::cx_mat(n_t, S, arma::fill::value(qd_cxd(qd_cap_nan)));
        if (mode == 2 && S > n_t)
            return arma::cx_mat();
        if (mode == 2)
            for (arma::uword i = 0; i < S; ++i)
            {
                const double n = arma::norm(H.row(i));
                if (n > 0.0)
                    H.row(i) /= n;
            }
        arma::cx_mat W = H.t();
        if (mode != 1) // Solve with the smaller Gram matrix: H^H (H H^H + a I)^-1 = (H^H H + a I)^-1 H^H
        {
            arma::cx_mat A;
            const double trace = qd_cap_gram(H, A);
            if (mode == 2 && !(qd_cap_eig(A).min() > 1e-12 * trace))
                return arma::cx_mat();
            if (mode == 3)
                A.diag() += double(S);
            if (std::isnan(qd_cap_chol(A))) // Rounding
                return W.fill(qd_cap_nan);
            const arma::vec p = arma::square(arma::real(A.diag())); // Cholesky pivots
            if (mode == 3 && !(p.max() <= 1e9 * p.min()))
                return W.fill(qd_cap_nan);
            if (S <= n_t)
            {
                qd_cap_solve(A, H);
                qd_cap_solve_h(A, H);
                W = H.t();
            }
            else
            {
                qd_cap_solve(A, W);
                qd_cap_solve_h(A, W);
            }
        }
        arma::vec p(S, arma::fill::value(1.0 / double(S))), g(S);
        for (arma::uword j = 0; j < S; ++j)
        {
            const double n = arma::norm(W.col(j));
            W.col(j) *= (n > 0.0) ? 1.0 / n : 0.0;
            if (waterfill)
                g[j] = std::norm(arma::cdot(H0.row(j).t(), W.col(j))) / (noise.is_empty() ? 1.0 : noise[j]);
        }
        if (waterfill)
            p = qd_cap_waterfill(g);
        for (arma::uword j = 0; j < S; ++j)
            W.col(j) *= std::sqrt(p[j]);
        return W;
    }

    // Uplink sum capacity of the UTs of one BS with a power of 1 each (Yu et al. 2004): max log2 det(I + sum_u G_u Q_u
    // G_u^H) over Q_u >= 0 with tr Q_u = 1, the channels G_u [n_bs, n_t,u] with the SNR included and, interference-aware,
    // whitened. Iterative water-filling from Q_u = 0: each UT in turn water-fills against the noise and the others,
    // until the duality gap sum_u (lambda_max(A_u) - tr(A_u Q_u)) / ln 2 with A_u = G_u^H S^-1 G_u is at most
    // 1e-10 C + 1e-12 bit or after 300 sweeps. Sets Q [K]; false if a value is not finite. Each UT has an antenna.
    // The stop is tighter than that of DPC, as a sweep is cheap: at 1e-5, the shares of TR 38.901 UTs deviated by up
    // to 5 % from those at 1e-10, the sums by 2e-6, and 1e-10 took about 1.4 times the time
    bool qd_cap_iwf(const std::vector<arma::cx_mat> &G_in, std::vector<arma::cx_mat> &Q)
    {
        const arma::uword K = G_in.size();
        Q.resize(K);
        std::vector<arma::cx_mat> G(K); // Everything depends on the stacked channel only through Gc^H Gc
        for (arma::uword u = 0; u < K; ++u)
        {
            if (!G_in[u].is_finite())
                return false;
            Q[u].zeros(G_in[u].n_cols, G_in[u].n_cols);
            G[u] = G_in[u].t();
        }
        if (!qd_cap_reduce(G))
            return false;
        for (auto &x : G)
            x = arma::cx_mat(x.t());

        // A = G_u^H Sx^-1 G_u with the Cholesky factor L of Sx
        auto effective = [&](const arma::cx_mat &L, arma::uword u)
        {
            arma::cx_mat X = G[u];
            qd_cap_solve(L, X);
            return qd_cap_herm(X.t() * X);
        };
        const arma::uword r = G[0].n_rows;
        arma::cx_mat S(r, r, arma::fill::eye);
        for (int it = 0;; ++it)
        {
            arma::cx_mat L = S;
            const double C = qd_cap_chol(L);
            if (std::isnan(C))
                return false;
            double gap = 0.0;
            for (arma::uword u = 0; u < K; ++u)
            {
                const arma::cx_mat A = effective(L, u);
                if (!A.is_finite())
                    return false;
                gap += qd_cap_eig(A).max() - arma::trace(A * Q[u]).real();
            }
            gap /= std::log(2.0);
            if ((it > 0 && !(gap > 1e-10 * C + 1e-12)) || it == 300) // Also stops on NaN; at least one sweep (low SNR)
                break;
            for (arma::uword u = 0; u < K; ++u) // One sweep
            {
                const arma::cx_mat S_u = qd_cap_herm(S - G[u] * Q[u] * G[u].t());
                arma::cx_mat L_u = S_u;
                if (std::isnan(qd_cap_chol(L_u)))
                    return false;
                const arma::cx_mat A = effective(L_u, u);
                if (!A.is_finite())
                    return false;
                arma::cx_mat V;
                const arma::vec p = qd_cap_waterfill(qd_cap_eig(A, &V));
                Q[u] = qd_cap_herm(V * arma::diagmat(arma::conv_to<arma::cx_vec>::from(p)) * V.t());
                S = qd_cap_herm(S_u + G[u] * Q[u] * G[u].t());
            }
        }
        return true;
    }

    // Covariance V diag(p) V^H [n_t, n_t] of single-link water-filling with the power 1 over H^H H, H [n_r, n_t]
    arma::cx_mat qd_cap_wf_cov(const arma::cx_mat &H)
    {
        arma::cx_mat V;
        const arma::vec p = qd_cap_waterfill(qd_cap_eig(qd_cap_herm(H.t() * H), &V));
        return qd_cap_herm(V * arma::diagmat(arma::conv_to<arma::cx_vec>::from(p)) * V.t());
    }

    // Capacity of one served Rx node in [bit/s/Hz] alone with full power (single-link modes): H [n_r, n_t] is the
    // serving channel with the SNR of its Tx node included, R [n_r, n_r] the covariance of the noise and the
    // interference (empty: no interference, R = I). H is changed.
    double qd_cap_single(arma::cx_mat &H, const arma::cx_mat &R, bool waterfill, bool blind)
    {
        const bool whiten = !R.is_empty() && !(waterfill && blind);
        if (whiten) // H = L^-1 H with R = L L^H: then H^H H = H^H R^-1 H
        {
            arma::cx_mat L = R;
            if (std::isnan(qd_cap_chol(L)))
                return qd_cap_nan;
            qd_cap_solve(L, H);
        }
        arma::cx_mat A, V;
        const double trace = qd_cap_gram(H, A);
        if (!waterfill) // Equal power: log2 det(I + H H^H / n_t)
        {
            A /= double(H.n_cols);
            A.diag() += 1.0;
            return qd_cap_chol(A);
        }
        if (!std::isfinite(trace))
            return qd_cap_nan;

        const bool blind_r = !R.is_empty() && blind;
        qd_jacobi_eigenvalues(A, trace, blind_r ? &V : nullptr);
        const arma::vec lambda = arma::real(A.diag()); // Values <= 0 (rounding) get no power
        const arma::vec p = qd_cap_waterfill(lambda);
        if (!blind_r) // sum log2(1 + p_i lambda_i)
            return arma::accu(arma::log2(1.0 + p % lambda));

        // Blind: the covariance Q = V diag(p) V^H of the eigenvectors of H^H H, the rate with R:
        // log2 det(R + H Q H^H) - log2 det R. If n_r <= n_t, H H^H = U diag(lambda) U^H gives
        // H Q H^H = U diag(p lambda) U^H, else H Q H^H = K K^H with K = H V diag(sqrt(p))
        arma::cx_mat K;
        if (H.n_rows <= H.n_cols)
            K = V * arma::diagmat(arma::conv_to<arma::cx_vec>::from(arma::sqrt(p % lambda)));
        else
            K = H * V * arma::diagmat(arma::conv_to<arma::cx_vec>::from(arma::sqrt(p)));
        arma::cx_mat M = R + K * K.t(), L = R;
        return qd_cap_chol(M) - qd_cap_chol(L);
    }

    // Which channels serve and interfere, and the power of each Tx node
    struct qd_cap_plan
    {
        arma::uvec tx, n_rx, n_tx;                         // Per channel: Tx node, number of Rx and Tx antennas
        arma::uvec slice;                                  // Per channel: the slice of its Rx node at its frequency
        arma::uvec serving;                                // Per slice: its serving channel
        std::vector<std::vector<arma::uword>> interferers; // Per slice: the channels of other Tx nodes
        std::vector<std::vector<arma::uword>> groups;      // Per group (serving Tx node, frequency): its slices
        arma::uvec tx_group;                               // Per channel: group of its Tx node at its frequency or none
        arma::vec rho;                                     // Per channel: SNR of its Tx node, total Tx power over noise
        bool normalize = false, waterfill = false, dpc = false, blind = false, steered = false, sumpower = false;
        arma::vec pool;     // "sumpower", per group: the sum of the SNRs of its UTs
        double noise = 1.0; // Power unit of the power output: the noise power in [W] with tx_power_dBm, else 1
        int linear = 0; // Linear precoder: 0 = none, 1 = "mrt", 2 = "zf", 3 = "rzf"

        // Uplink: the UTs transmit; n_rx and n_tx above are those of the computed direction ("reverse" swaps them).
        // Receiver: 0 = none (single link), 1 = "mrc", 2 = "zf", 3 = "mmse", 4 = "sic", 5 = "mac"
        bool uplink = false, reverse = false;
        int receiver = 0;
        std::vector<std::vector<arma::uword>> ul_interf; // Uplink, per group: the channels of UTs of other BSs to its BS
        arma::vec ul_weight;                             // Uplink, per channel: 1 / number of UTs of the UT's own group
    };

    // Checks the inputs and builds the plan; n_rx and n_tx per channel
    qd_cap_plan qd_cap_make_plan(const arma::uvec &n_rx, const arma::uvec &n_tx, double bandwidth,
                                 const quadriga_lib::flag_list &flags, const arma::umat &chan_ind,
                                 const quadriga_lib::double_list &snr_dB_in,
                                 const quadriga_lib::double_list &tx_power_dBm_in,
                                 const quadriga_lib::double_list &noise_figure_dB_in)
    {
        flags.check({"waterfill", "dpc", "mrt", "zf", "rzf", "mrc", "mmse", "sic", "mac", "blind", "steered", "normalize",
                     "uplink", "reverse", "sumpower"});
        std::string scheme;
        for (const auto &m : qd_cap_schemes)
            if (flags.has(m))
            {
                if (!scheme.empty())
                    throw std::invalid_argument("Flags '" + scheme + "' and '" + m + "' cannot be combined.");
                scheme = m;
            }
        const bool uplink = flags.has("uplink"), reverse = flags.has("reverse");
        for (const auto &m : qd_cap_down_modes)
            if (uplink && flags.has(m))
                throw std::invalid_argument("Flag '" + m + "' cannot be used with 'uplink'.");
        for (const auto &m : qd_cap_up_modes)
            if (!uplink && flags.has(m))
                throw std::invalid_argument("Flag '" + m + "' needs 'uplink'.");
        if (flags.has("waterfill") && (scheme == "mrt" || scheme == "rzf")) // No optimal power split for these
            throw std::invalid_argument("Flag 'waterfill' cannot be used with '" + scheme + "'.");
        const bool linear_rx = scheme == "mrc" || scheme == "zf" || scheme == "mmse" || scheme == "sic";
        if (flags.has("waterfill") && uplink && linear_rx)
            throw std::invalid_argument("Flag 'waterfill' cannot be used with '" + scheme + "' in the uplink" +
                                        (scheme == "sic" ? "; 'mac' is SIC with water-filling." : "."));
        if (flags.has("sumpower") && !(uplink && scheme == "mac"))
            throw std::invalid_argument("Flag 'sumpower' needs 'uplink' and 'mac'.");
        const arma::vec &noise_figure = noise_figure_dB_in.vec();
        if (noise_figure.n_elem > 1)
            throw std::invalid_argument("Input 'noise_figure_dB' must have one value.");
        const double noise_figure_dB = noise_figure.is_empty() ? (uplink ? 5.0 : 9.0) : noise_figure[0];

        const arma::vec &snr_dB = snr_dB_in.vec(), &tx_power_dBm = tx_power_dBm_in.vec();
        if (!snr_dB.is_empty() && !tx_power_dBm.is_empty())
            throw std::invalid_argument("Inputs 'snr_dB' and 'tx_power_dBm' cannot be given together.");
        if (snr_dB.n_elem > 1)
            throw std::invalid_argument("Input 'snr_dB' must have one value.");
        if (snr_dB.n_elem == 1 && (std::isnan(snr_dB[0]) || snr_dB[0] == arma::datum::inf))
            throw std::invalid_argument("Input 'snr_dB' must not be NaN or +Inf.");
        for (double x : tx_power_dBm)
            if (std::isnan(x) || x == arma::datum::inf)
                throw std::invalid_argument("Input 'tx_power_dBm' must not hold NaN or +Inf.");
        if (!std::isfinite(noise_figure_dB))
            throw std::invalid_argument("Input 'noise_figure_dB' must be finite.");
        const bool fixed = tx_power_dBm.is_empty();
        if (!fixed && flags.has("normalize"))
            throw std::invalid_argument("Flag 'normalize' needs a fixed SNR; it cannot be used with 'tx_power_dBm'.");
        if (!fixed && !(bandwidth > 0.0 && std::isfinite(bandwidth)))
            throw std::invalid_argument("Input 'bandwidth' must be positive and finite with 'tx_power_dBm'.");

        const arma::uword n_channel = n_rx.n_elem;
        if (!chan_ind.is_empty() && (chan_ind.n_rows != 5 || chan_ind.n_cols != n_channel))
            throw std::invalid_argument("Input 'chan_ind' must have 5 rows and one column per channel.");
        const bool ind = !chan_ind.is_empty();
        auto entry = [](arma::uword c) { return "Entry " + std::to_string(c) + ": "; };

        qd_cap_plan pl;
        pl.normalize = flags.has("normalize"), pl.waterfill = flags.has("waterfill"), pl.dpc = flags.has("dpc");
        pl.blind = flags.has("blind"), pl.steered = flags.has("steered"), pl.sumpower = flags.has("sumpower");
        pl.uplink = uplink, pl.reverse = reverse;
        if (uplink)
            pl.receiver = flags.has("mrc") ? 1 : flags.has("zf") ? 2 : flags.has("mmse") ? 3 : flags.has("sic") ? 4 : flags.has("mac") ? 5 : 0;
        else
            pl.linear = flags.has("mrt") ? 1 : (flags.has("zf") ? 2 : (flags.has("rzf") ? 3 : 0));
        pl.n_rx = reverse ? n_tx : n_rx, pl.n_tx = reverse ? n_rx : n_tx;
        const arma::uvec &n_ut = uplink ? pl.n_tx : pl.n_rx, &n_bs = uplink ? pl.n_rx : pl.n_tx; // Antennas per channel
        const bool bs_ut = uplink || reverse; // Messages name the BS and the UT
        pl.tx = ind ? arma::uvec(chan_ind.row(0).t()) : arma::uvec(n_channel, arma::fill::zeros);
        auto rx = [&](arma::uword c) { return ind ? chan_ind(1, c) : c; };
        auto freq = [&](arma::uword c) { return ind ? chan_ind(2, c) : arma::uword(0); };
        auto serv = [&](arma::uword c) { return ind ? chan_ind(4, c) : arma::uword(0); };

        // Antenna counts per node, unique channels, one serving node per Rx node and frequency
        using key3 = std::tuple<arma::uword, arma::uword, arma::uword>;
        std::map<arma::uword, arma::uword> rx_ant, tx_ant;
        std::map<key3, arma::uword> channel_of;                                  // (Tx, Rx, frequency) -> channel
        std::map<std::pair<arma::uword, arma::uword>, arma::uword> first_of;     // (Rx, frequency) -> first column
        for (arma::uword c = 0; c < n_channel; ++c)
        {
            if (!rx_ant.emplace(rx(c), n_ut[c]).second && rx_ant[rx(c)] != n_ut[c])
                throw std::invalid_argument(entry(c) + (bs_ut ? "The channel has another number of UT antennas than an "
                                                                "earlier channel of its UT."
                                                              : "The channel has another number of Rx antennas than an "
                                                                "earlier channel of its Rx node."));
            if (!tx_ant.emplace(pl.tx[c], n_bs[c]).second && tx_ant[pl.tx[c]] != n_bs[c])
                throw std::invalid_argument(entry(c) + (bs_ut ? "The channel has another number of BS antennas than an "
                                                                "earlier channel of its BS."
                                                              : "The channel has another number of Tx antennas than an "
                                                                "earlier channel of its Tx node."));
            if (!channel_of.emplace(key3(pl.tx[c], rx(c), freq(c)), c).second)
                throw std::invalid_argument(entry(c) + "Input 'chan_ind' has another column with the same Tx node, Rx "
                                                       "node and frequency.");
            const auto it = first_of.emplace(std::make_pair(rx(c), freq(c)), c).first;
            if (serv(it->second) != serv(c))
                throw std::invalid_argument(entry(c) + "The serving Tx node of the Rx node of this column differs from "
                                                       "that of an earlier column at this frequency.");
        }
        for (const auto &f : first_of)
            if (channel_of.count(key3(serv(f.second), f.first.first, f.first.second)) == 0)
            {
                const std::string what = tx_ant.count(serv(f.second)) == 0 ? "is unknown or has no channels."
                                                                           : "has no channel to it at this frequency.";
                throw std::invalid_argument(entry(f.second) + "The serving Tx node of the Rx node of this column " +
                                            what);
            }

        // Slices: the serving channels in their order; groups by serving node and frequency
        std::map<std::pair<arma::uword, arma::uword>, arma::uword> slice_of, group_of;
        std::vector<arma::uword> serving;
        for (arma::uword c = 0; c < n_channel; ++c)
            if (pl.tx[c] == serv(c))
            {
                slice_of[std::make_pair(rx(c), freq(c))] = serving.size();
                const auto g = group_of.emplace(std::make_pair(serv(c), freq(c)), pl.groups.size());
                if (g.second)
                    pl.groups.emplace_back();
                pl.groups[g.first->second].push_back(serving.size());
                serving.push_back(c);
            }
        pl.serving = arma::uvec(serving);
        pl.interferers.resize(serving.size());
        pl.slice.set_size(n_channel);
        pl.tx_group.set_size(n_channel);
        pl.ul_interf.resize(uplink ? pl.groups.size() : 0);
        pl.ul_weight.zeros(n_channel);
        std::vector<arma::uword> group_of_slice(serving.size());
        for (arma::uword g = 0; g < pl.groups.size(); ++g)
            for (const arma::uword s : pl.groups[g])
                group_of_slice[s] = g;
        for (arma::uword c = 0; c < n_channel; ++c)
        {
            const auto g = group_of.find(std::make_pair(pl.tx[c], freq(c)));
            pl.tx_group[c] = (g == group_of.end()) ? pl.groups.size() : g->second;
            pl.slice[c] = slice_of.at(std::make_pair(rx(c), freq(c)));
            pl.ul_weight[c] = 1.0 / double(pl.groups[group_of_slice[pl.slice[c]]].size());
            if (pl.tx[c] != serv(c) && !uplink)
                pl.interferers[pl.slice[c]].push_back(c);
            if (pl.tx[c] != serv(c) && uplink && g != group_of.end()) // A UT of another BS reaches a BS that serves UTs
                pl.ul_interf[g->second].push_back(c);
        }

        // SNR of the Tx node of each channel: fixed, or the Tx power over the thermal noise in the bandwidth with the
        // noise figure
        // The Tx node is the BS (row 0 of the index) in the downlink, the UT (row 1) in the uplink
        arma::uvec node(n_channel);
        for (arma::uword c = 0; c < n_channel; ++c)
            node[c] = uplink ? rx(c) : pl.tx[c];
        if (!fixed && tx_power_dBm.n_elem != 1 && n_channel != 0 && node.max() >= tx_power_dBm.n_elem)
            throw std::invalid_argument(uplink ? "Input 'tx_power_dBm' must have one value or at least one per UT."
                                               : "Input 'tx_power_dBm' must have one value or at least one per Tx node.");
        pl.rho.set_size(n_channel);
        const double noise_dBm = -174.0 + 10.0 * std::log10(bandwidth) + noise_figure_dB;
        for (arma::uword c = 0; c < n_channel; ++c)
            pl.rho[c] = fixed ? std::pow(10.0, (snr_dB.is_empty() ? 10.0 : snr_dB[0]) / 10.0)
                              : std::pow(10.0, (tx_power_dBm[tx_power_dBm.n_elem == 1 ? 0 : node[c]] - noise_dBm) / 10.0);
        pl.noise = fixed ? 1.0 : std::pow(10.0, (noise_dBm - 30.0) / 10.0);
        pl.pool.zeros(pl.groups.size());
        for (arma::uword g = 0; g < pl.groups.size() && pl.sumpower; ++g)
            for (const arma::uword s : pl.groups[g])
                pl.pool[g] += pl.rho[pl.serving[s]];
        return pl;
    }

    // Amplitude factor of each channel at one snapshot: sqrt(rho) of its Tx node and, with "normalize", 1 / sqrt(beta)
    // of its Rx node, beta the mean power of the serving channel (per slice: the sum of |h|^2 over n_sum values)
    arma::vec qd_cap_amplitudes(const qd_cap_plan &pl, const arma::vec &power_sum, const arma::vec &n_sum)
    {
        arma::vec amp(pl.tx.n_elem);
        for (arma::uword c = 0; c < amp.n_elem; ++c)
        {
            double a = std::sqrt(pl.rho[c]);
            if (pl.normalize)
            {
                const double n = n_sum[pl.slice[c]], beta = (n == 0.0) ? 0.0 : power_sum[pl.slice[c]] / n;
                a = (beta == 0.0) ? 0.0 : (std::isfinite(beta) ? a / std::sqrt(beta) : qd_cap_nan);
            }
            amp[c] = a;
        }
        return amp;
    }

    // Bytes per carrier of the covariances that "steered" keeps for each group in the multi-user modes
    double qd_cap_steer_bytes(const qd_cap_plan &pl)
    {
        double bytes = 0.0;
        if ((pl.dpc || pl.linear != 0) && pl.steered)
            for (const auto &g : pl.groups)
                bytes += std::pow(double(pl.n_tx[pl.serving[g[0]]]), 2.0) * double(sizeof(qd_cxd));
        if (pl.uplink && pl.steered && (pl.waterfill || pl.receiver == 5)) // One covariance per UT
            for (const arma::uword c : pl.serving)
                bytes += std::pow(double(pl.n_tx[c]), 2.0) * double(sizeof(qd_cxd));
        return bytes;
    }

    // Rates of all slices at the carriers k = 0 ... n_k - 1 of a block, written to rate(k_out + k, i_snap, slice).
    // h[c] points to the frequency response of channel c at the first carrier of the block, [n_rx, n_tx] per carrier.
    template <typename dtype>
    void qd_cap_block(const qd_cap_plan &pl, const std::vector<const std::complex<dtype> *> &h, arma::uword n_k,
                      const arma::vec &amp, arma::cube &rate, arma::uword k_out, arma::uword i_snap, arma::cube *power)
    {
        // Tx power of the served node of slice s in the unit of rho (power output only)
        auto put = [&](arma::uword k, arma::uword s, double p)
        {
            if (power)
                power->at(k_out + k, i_snap, s) = p;
        };
        // Matrix [n_rx, n_tx] of channel c at carrier k, scaled by its amplitude
        auto get = [&](arma::uword c, arma::uword k)
        {
            const arma::uword n_r = pl.n_rx[c], n_t = pl.n_tx[c];
            const std::complex<dtype> *p = h[c] + k * n_r * n_t;
            arma::cx_mat H(n_r, n_t, arma::fill::none);
            if (pl.reverse) // The given channels [n_t, n_r] transposed
                for (arma::uword r = 0; r < n_r; ++r)
                    for (arma::uword t = 0; t < n_t; ++t)
                        H.at(r, t) = amp[c] * qd_cxd((double)p[t + r * n_t].real(), (double)p[t + r * n_t].imag());
            else
                for (arma::uword i = 0; i < n_r * n_t; ++i)
                    H[i] = amp[c] * qd_cxd((double)p[i].real(), (double)p[i].imag());
            return H;
        };

        // With "steered" in the multi-user modes: the covariance of the signal of each group at each carrier of the
        // block, [n_t, n_t] with the trace 1 or less (the SNR is in the channels); empty: the Tx node interferes
        // isotropically
        const arma::uword n_group = pl.groups.size();
        std::vector<arma::cx_mat> steer(((pl.dpc || pl.linear != 0) && pl.steered) ? n_group * n_k : 0);

        // Covariance of the noise and the interference at slice s and carrier k, R = I + sum G P G^H with P = I / n_t
        // (isotropic) or the covariance of the interferer's group; empty if no interferer transmits
        auto interference = [&](arma::uword s, arma::uword k)
        {
            arma::cx_mat R;
            for (const arma::uword c_i : pl.interferers[s])
            {
                if (amp[c_i] == 0.0 || pl.n_tx[c_i] == 0) // Tx node off or without antennas
                    continue;
                const arma::cx_mat G = get(c_i, k);
                if (R.is_empty())
                    R.eye(G.n_rows, G.n_rows);
                const arma::uword g = pl.tx_group[c_i];
                if (!steer.empty() && g < n_group && !steer[g * n_k + k].is_empty())
                    R += G * steer[g * n_k + k] * G.t();
                else
                    R += G * G.t() / double(G.n_cols);
            }
            return R;
        };

        // Served users of group g with a non-zero amplitude, antennas and a non-zero channel at carrier k: their slices
        // and channels; the rate of the others is 0
        auto users = [&](arma::uword g, arma::uword k, std::vector<arma::uword> &slices, std::vector<arma::cx_mat> &H)
        {
            for (const arma::uword s : pl.groups[g])
            {
                // Tx node off, rho = 0, zero channel with fixed SNR, no antennas, zero channel at this carrier
                arma::cx_mat x;
                if (amp[pl.serving[s]] != 0.0 && pl.n_rx[pl.serving[s]] != 0 && pl.n_tx[pl.serving[s]] != 0)
                    x = get(pl.serving[s], k);
                if (x.is_empty() || x.is_zero())
                    rate(k_out + k, i_snap, s) = 0.0;
                else
                    slices.push_back(s), H.push_back(x);
            }
        };

        // DPC without knowledge of the interference: the BC covariances; false if a value is not finite
        auto dpc_bc = [&](const std::vector<arma::cx_mat> &H, std::vector<arma::cx_mat> &P)
        {
            std::vector<arma::cx_mat> Q;
            if (qd_cap_dpc(H, Q).has_nan())
                return false;
            P = qd_cap_bc(H, Q);
            return true;
        };

        // Pass 1 of "steered": the covariance of group g at carrier k, BC (DPC) or W W^H (linear precoders)
        auto run_steer = [&](arma::uword g, arma::uword k)
        {
            std::vector<arma::uword> slices;
            std::vector<arma::cx_mat> H, P;
            users(g, k, slices, H);
            if (H.empty())
                return;
            const arma::uword n_t = H[0].n_cols;
            arma::cx_mat P_sum(n_t, n_t, arma::fill::zeros);
            if (pl.linear != 0)
            {
                const arma::cx_mat W = qd_cap_precoder(H, pl.linear, pl.waterfill);
                if (W.is_empty()) // ZF cannot zero-force: the node interferes with equal power
                    return;
                P_sum = W * W.t();
            }
            else if (dpc_bc(H, P))
                for (const auto &x : P)
                    P_sum += x;
            else
                P_sum.fill(qd_cap_nan);
            if (arma::trace(P_sum).real() != 0.0) // All channels zero: the node interferes isotropically
                steer[g * n_k + k] = P_sum;
        };

        // DPC rates of group g at carrier k
        auto run_dpc = [&](arma::uword g, arma::uword k)
        {
            std::vector<arma::uword> slices;
            std::vector<arma::cx_mat> H, R;
            users(g, k, slices, H);
            const arma::uword K = slices.size();
            bool any = false;
            for (const arma::uword s : slices)
                R.push_back(interference(s, k)), any = any || !R.back().is_empty();
            arma::vec r(K);
            const double rho = K == 0 ? 0.0 : pl.rho[pl.serving[slices[0]]];
            if (pl.blind && any) // The BC covariances without interference, the rates with it
            {
                std::vector<arma::cx_mat> P;
                const bool ok = dpc_bc(H, P);
                r.fill(qd_cap_nan);
                for (arma::uword u = 0; u < K; ++u)
                    put(k, slices[u], ok ? rho * arma::trace(P[u]).real() : qd_cap_nan);
                arma::cx_mat P_after(H[0].n_cols, H[0].n_cols, arma::fill::zeros);
                for (arma::uword u = K; ok && u-- > 0;)
                {
                    const arma::uword n_r = H[u].n_rows;
                    arma::cx_mat Z = R[u].is_empty() ? arma::eye<arma::cx_mat>(n_r, n_r) : R[u];
                    Z += H[u] * P_after * H[u].t();
                    P_after += P[u];
                    arma::cx_mat Z2 = Z + H[u] * P[u] * H[u].t();
                    r[u] = qd_cap_chol(Z2) - qd_cap_chol(Z);
                }
            }
            else // Whitened channels L^-1 H with R = L L^H, then the shares of the sum capacity
            {
                bool ok = true;
                for (arma::uword u = 0; u < K && ok; ++u)
                    if (!R[u].is_empty())
                    {
                        arma::cx_mat L = R[u];
                        ok = !std::isnan(qd_cap_chol(L));
                        qd_cap_solve(L, H[u]);
                    }
                std::vector<arma::cx_mat> Q;
                if (ok && K != 0)
                    r = qd_cap_dpc(H, Q);
                else
                    r.fill(qd_cap_nan);
                if (power && K != 0) // The BC covariances of the whitened channels: the Rx side does not change them
                {
                    const bool fin = !r.has_nan();
                    const std::vector<arma::cx_mat> P = fin ? qd_cap_bc(H, Q) : std::vector<arma::cx_mat>();
                    for (arma::uword u = 0; u < K; ++u)
                        put(k, slices[u], fin ? rho * arma::trace(P[u]).real() : qd_cap_nan);
                }
            }
            for (arma::uword u = 0; u < K; ++u)
                rate(k_out + k, i_snap, slices[u]) = r[u];
        };

        // Linear precoder rates of group g at carrier k: user u receives B = H_u W and decodes its own streams jointly,
        // log2 det(Z + B_own B_own^H) - log2 det Z with Z = R_u + B_other B_other^H
        auto run_linear = [&](arma::uword g, arma::uword k)
        {
            std::vector<arma::uword> slices;
            std::vector<arma::cx_mat> H;
            users(g, k, slices, H);
            if (H.empty())
                return;
            // Noise and interference of each user; with water-filling, its power at the Rx antenna of each stream
            std::vector<arma::cx_mat> R(H.size());
            arma::vec wf;
            for (arma::uword u = 0; u < H.size(); ++u)
            {
                R[u] = interference(slices[u], k);
                if (R[u].is_empty())
                    R[u].eye(H[u].n_rows, H[u].n_rows);
                wf = arma::join_cols(wf, arma::vec(arma::real(R[u].diag())));
            }
            const arma::cx_mat W = qd_cap_precoder(H, pl.linear, pl.waterfill, pl.blind ? arma::vec() : wf);
            const double rho = pl.rho[pl.serving[slices[0]]];
            arma::uword i = 0; // First stream of user u
            for (arma::uword u = 0; u < H.size(); ++u)
            {
                const arma::uword n_r = H[u].n_rows;
                double r = qd_cap_nan; // ZF cannot zero-force
                const double p = W.is_empty() ? qd_cap_nan : arma::accu(arma::square(arma::abs(W.cols(i, i + n_r - 1))));
                put(k, slices[u], rho * p);
                if (!W.is_empty())
                {
                    arma::cx_mat B = H[u] * W, Z = R[u];
                    const arma::cx_mat own = B.cols(i, i + n_r - 1);
                    B.cols(i, i + n_r - 1).zeros();
                    Z += B * B.t();
                    arma::cx_mat Z2 = Z + own * own.t();
                    r = qd_cap_chol(Z2) - qd_cap_chol(Z);
                }
                rate(k_out + k, i_snap, slices[u]) = r;
                i += n_r;
            }
        };


        // ---- Uplink: the UTs of a group send to its BS ----

        // With "steered" and water-filling UTs: the covariance of each UT (slice) at each carrier of the block,
        // [n_t, n_t] in the unit of its own SNR (trace 1, with "sumpower" its share of the pool), computed without
        // interference; empty: the UT interferes isotropically
        const arma::uword n_slice = pl.serving.n_elem;
        const bool ul_steered = pl.uplink && pl.steered && (pl.waterfill || pl.receiver == 5);
        std::vector<arma::cx_mat> ul_steer(ul_steered ? n_slice * n_k : 0);

        // Covariance of the noise and the interference at the BS of group g at carrier k: R = I + sum w G Q G^H over
        // the UTs of other BSs, Q = I / n_t or the steered covariance; w = 1 or, with each UT alone ("single"), 1 / K
        // with K the UTs of the interferer's own group, which take turns. Empty if no interferer transmits.
        auto ul_interference = [&](arma::uword g, arma::uword k, bool single)
        {
            arma::cx_mat R;
            for (const arma::uword c_i : pl.ul_interf[g])
            {
                if (amp[c_i] == 0.0 || pl.n_tx[c_i] == 0 || pl.n_rx[c_i] == 0) // UT off or without antennas
                    continue;
                const arma::cx_mat G = get(c_i, k);
                if (R.is_empty())
                    R.eye(G.n_rows, G.n_rows);
                const double w = single ? pl.ul_weight[c_i] : 1.0;
                const arma::uword s_i = pl.slice[c_i];
                if (!ul_steer.empty() && !ul_steer[s_i * n_k + k].is_empty())
                    R += w * G * ul_steer[s_i * n_k + k] * G.t();
                else
                    R += (w / double(G.n_cols)) * G * G.t();
            }
            return R;
        };

        // "sumpower": the covariances Q_u of the UTs of group g that share its pool, the sum capacity of the MAC with
        // one power constraint, which is that of the dual uplink of DPC (Vishwanath et al. 2003). Q_u is in the unit of
        // the UT's own SNR, as G_u, so that G_u Q_u G_u^H is its signal; false if a value is not finite
        auto pool_cov = [&](arma::uword g, const std::vector<arma::uword> &slices, const std::vector<arma::cx_mat> &G,
                            std::vector<arma::cx_mat> &Q)
        {
            const arma::uword K = G.size();
            std::vector<arma::cx_mat> X(K);
            arma::vec f(K);
            for (arma::uword u = 0; u < K; ++u)
            {
                f[u] = pl.pool[g] / pl.rho[pl.serving[slices[u]]]; // The channel with the pool instead of rho_u
                X[u] = std::sqrt(f[u]) * G[u].t();
            }
            if (qd_cap_dpc(X, Q).has_nan())
                return false;
            for (arma::uword u = 0; u < K; ++u)
                Q[u] *= f[u];
            return true;
        };

        // MAC covariances of the UTs of group g: own powers (iterative water-filling) or the pool
        auto mac_cov = [&](arma::uword g, const std::vector<arma::uword> &slices, const std::vector<arma::cx_mat> &G,
                           std::vector<arma::cx_mat> &Q)
        {
            return pl.sumpower ? pool_cov(g, slices, G, Q) : qd_cap_iwf(G, Q);
        };

        // Pass 1 of "steered" in the uplink: the covariances of the UTs of group g at carrier k without interference
        auto run_ul_steer = [&](arma::uword g, arma::uword k)
        {
            std::vector<arma::uword> slices;
            std::vector<arma::cx_mat> H, Q;
            for (const arma::uword s : pl.groups[g]) // A UT left out (zero channel) gets no power, so it is silent
            {
                const arma::uword n_t = pl.n_tx[pl.serving[s]];
                ul_steer[s * n_k + k].zeros(n_t, n_t);
            }
            users(g, k, slices, H);
            if (H.empty())
                return;
            if (pl.receiver == 5 && !mac_cov(g, slices, H, Q))
                for (arma::uword u = 0; u < H.size(); ++u)
                    Q[u].set_size(H[u].n_cols, H[u].n_cols), Q[u].fill(qd_cap_nan);
            for (arma::uword u = 0; u < H.size(); ++u)
                ul_steer[slices[u] * n_k + k] = (pl.receiver == 5) ? Q[u] : qd_cap_wf_cov(H[u]);
        };

        // Uplink rates of group g at carrier k
        auto run_ul = [&](arma::uword g, arma::uword k)
        {
            if (pl.receiver == 0) // Each UT alone; the other cells send one UT at a time
            {
                const arma::cx_mat R = ul_interference(g, k, true);
                for (const arma::uword s : pl.groups[g])
                {
                    const arma::uword c = pl.serving[s];
                    if (amp[c] == 0.0) // UT off, rho = 0 or a zero serving channel with a fixed SNR
                    {
                        rate(k_out + k, i_snap, s) = 0.0;
                        continue;
                    }
                    arma::cx_mat H = get(c, k);
                    put(k, s, H.is_zero() ? 0.0 : pl.rho[c]);
                    rate(k_out + k, i_snap, s) = qd_cap_single(H, R, pl.waterfill, pl.blind);
                }
                return;
            }
            std::vector<arma::uword> slices;
            std::vector<arma::cx_mat> H;
            users(g, k, slices, H);
            const arma::uword K = slices.size();
            if (K == 0)
                return;
            const arma::uword n_bs = H[0].n_rows;
            arma::vec r(K);
            r.fill(qd_cap_nan);
            arma::vec pw(K, arma::fill::value(qd_cap_nan)); // Tx power of each UT, rho_u tr Q_u
            auto done = [&]()
            {
                for (arma::uword u = 0; u < K; ++u)
                    rate(k_out + k, i_snap, slices[u]) = r[u], put(k, slices[u], pw[u]);
            };

            // Whitened channels L^-1 G_u with R = L L^H; equal power Q_u = I / n_t,u
            const arma::cx_mat R = ul_interference(g, k, false);
            std::vector<arma::cx_mat> Gw = H, Q(K);
            if (!R.is_empty())
            {
                arma::cx_mat L = R;
                if (std::isnan(qd_cap_chol(L)))
                    return done();
                for (auto &x : Gw)
                    qd_cap_solve(L, x);
            }
            for (arma::uword u = 0; u < K; ++u)
                Q[u] = arma::eye<arma::cx_mat>(H[u].n_cols, H[u].n_cols) / double(H[u].n_cols);
            for (arma::uword u = 0; u < K; ++u)
                pw[u] = pl.rho[pl.serving[slices[u]]];

            if (pl.receiver == 4) // SIC
                r = qd_cap_chain(Gw, Q);
            else if (pl.receiver == 5) // MAC capacity: water-filling with ("blind") or without the interference
            {
                if (mac_cov(g, slices, pl.blind ? H : Gw, Q))
                {
                    r = qd_cap_chain(Gw, Q);
                    for (arma::uword u = 0; u < K; ++u)
                        pw[u] = pl.rho[pl.serving[slices[u]]] * arma::trace(Q[u]).real();
                }
                else
                    pw.fill(qd_cap_nan);
            }
            else if (pl.receiver == 3) // MMSE: log2 det(T) - log2 det(T - G_u Q_u G_u^H), T = I + sum G Q G^H
            {
                arma::cx_mat T(n_bs, n_bs, arma::fill::eye);
                for (arma::uword u = 0; u < K; ++u)
                    T += Gw[u] * Gw[u].t() / double(H[u].n_cols);
                arma::cx_mat L = qd_cap_herm(T);
                const double C = qd_cap_chol(L);
                for (arma::uword u = 0; u < K; ++u)
                {
                    arma::cx_mat M = qd_cap_herm(T - Gw[u] * Gw[u].t() / double(H[u].n_cols));
                    r[u] = C - qd_cap_chol(M);
                }
            }
            else // MRC, ZF: the BS filters the streams of UT u with the rows F_u and decodes them jointly
            {
                std::vector<arma::cx_mat> F(K);
                arma::cx_mat Z = R.is_empty() ? arma::eye<arma::cx_mat>(n_bs, n_bs) : R;
                for (arma::uword u = 0; u < K; ++u)
                    Z += H[u] * H[u].t() / double(H[u].n_cols);
                if (pl.receiver == 1) // MRC: the range of G_u, F_u = U_r^H with G_u = U_r S V_r^H
                    for (arma::uword u = 0; u < K; ++u)
                    {
                        arma::cx_mat V;
                        const arma::vec l = qd_cap_eig(qd_cap_herm(H[u].t() * H[u]), &V);
                        const arma::uvec keep = arma::find(l > 1e-12 * arma::accu(arma::abs(l)));
                        arma::cx_mat U = H[u] * V.cols(keep);
                        for (arma::uword i = 0; i < keep.n_elem; ++i)
                            U.col(i) /= std::sqrt(l[keep[i]]);
                        F[u] = U.t();
                    }
                else // ZF: the rows of (Gn^H Gn)^-1 Gn^H, Gn the stacked channels with columns of unit norm
                {
                    arma::cx_mat Gn;
                    for (const auto &x : H)
                        Gn = arma::join_rows(Gn, x);
                    const arma::uword n_s = Gn.n_cols;
                    if (n_s > n_bs || !Gn.is_finite())
                        return done();
                    for (arma::uword i = 0; i < n_s; ++i)
                    {
                        const double n = arma::norm(Gn.col(i));
                        if (n > 0.0)
                            Gn.col(i) /= n;
                    }
                    arma::cx_mat A = qd_cap_herm(Gn.t() * Gn), P = Gn.t();
                    if (!(qd_cap_eig(A).min() > 1e-12 * double(n_s)) || std::isnan(qd_cap_chol(A)))
                        return done();
                    qd_cap_solve(A, P);
                    qd_cap_solve_h(A, P);
                    arma::uword i = 0;
                    for (arma::uword u = 0; u < K; ++u)
                        F[u] = P.rows(i, i + H[u].n_cols - 1), i += H[u].n_cols;
                }
                for (arma::uword u = 0; u < K; ++u)
                {
                    if (F[u].is_empty()) // Zero channel within rounding, or NaN
                    {
                        r[u] = H[u].is_finite() ? 0.0 : qd_cap_nan;
                        continue;
                    }
                    arma::cx_mat A = qd_cap_herm(F[u] * Z * F[u].t());
                    arma::cx_mat B = qd_cap_herm(F[u] * (Z - H[u] * H[u].t() / double(H[u].n_cols)) * F[u].t());
                    r[u] = qd_cap_chol(A) - qd_cap_chol(B);
                }
            }
            done();
        };

        // Rate of one group at one carrier; each served Rx node alone in the single-link modes
        auto run = [&](arma::uword g, arma::uword k)
        {
            if (pl.uplink)
                return run_ul(g, k);
            if (pl.dpc)
                return run_dpc(g, k);
            if (pl.linear != 0)
                return run_linear(g, k);
            for (const arma::uword s : pl.groups[g])
            {
                const arma::uword c = pl.serving[s];
                if (amp[c] == 0.0) // Tx node off, rho = 0 or a zero serving channel with a fixed SNR
                {
                    rate(k_out + k, i_snap, s) = 0.0;
                    continue;
                }
                arma::cx_mat H = get(c, k);
                put(k, s, H.is_zero() ? 0.0 : pl.rho[c]);
                rate(k_out + k, i_snap, s) = qd_cap_single(H, interference(s, k), pl.waterfill, pl.blind);
            }
        };

        // Parallel over carriers and groups above about 1e4 complex multiply-adds. Measured with 32 threads on 16
        // cores, not idle (load 1 to 2 from other work): parallel runs break even at 10 to 20 us of serial work, which
        // this count puts between 4e2 (single antennas, linear precoders, DPC) and 2e5 (equal power, 4 x 64 antennas),
        // as it leaves out the cost per matrix and of the mode; under the load, small parallel runs often stalled for
        // milliseconds
        double ops = 0.0;
        for (arma::uword c = 0; c < pl.tx.n_elem; ++c)
            ops += double(pl.n_rx[c] * pl.n_tx[c] * (pl.n_rx[c] + pl.n_tx[c]));
        ops *= double(n_k);
        const long long n_task = (long long)(n_k * pl.groups.size());
        bool error = false;
        std::string msg;
        if (!steer.empty() || !ul_steer.empty()) // Pass 1 of "steered": all groups, before any interference is evaluated
        {
#pragma omp parallel for schedule(dynamic) if (ops > 1.0e4 && n_task > 1) num_threads(qd_omp_threads())
            for (long long t = 0; t < n_task; ++t)
            {
                const arma::uword g = (arma::uword)t / n_k, k = (arma::uword)t % n_k;
                OMP_SAFE_CALL(error, msg, pl.uplink ? run_ul_steer(g, k) : run_steer(g, k));
            }
            if (error)
                throw std::runtime_error(msg);
        }
#pragma omp parallel for schedule(dynamic) if (ops > 1.0e4 && n_task > 1) num_threads(qd_omp_threads())
        for (long long t = 0; t < n_task; ++t)
        {
            OMP_SAFE_CALL(error, msg, run((arma::uword)t / n_k, (arma::uword)t % n_k));
        }
        if (error)
            throw std::runtime_error(msg);
    }
} // namespace

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# calc_capacity
Calculate the capacity or rate of each served UT in the downlink or uplink per carrier and snapshot

- Achievable spectral efficiency in bit/s/Hz of each served link of a multi-cell MIMO system, per carrier and
  snapshot, in the downlink (broadcast channel) or the uplink (multiple-access channel).
- Single-user schemes evaluate each link alone, with equal power on the transmit antennas or water-filling over the
  eigenmodes of the channel (Telatar 1999).
- Multi-user schemes serve the users of a cell jointly: in the downlink by dirty-paper coding (the sum capacity) or by
  linear precoding (MRT, ZF, RZF), in the uplink by linear receivers (MRC, ZF, MMSE), MMSE with successive
  interference cancellation, or at the sum capacity of the multiple-access channel.
- Co-channel interference from the other cells is treated as Gaussian noise; the transmitters and receivers can take
  its spatial structure into account.
- The mean over the carriers and snapshots is the ergodic capacity; a percentile is an outage capacity.

## Declarations:
```
arma::Cube<dtype> quadriga_lib::calc_capacity(
    const std::vector<channel<dtype>> &chan,
    const double_list &pilot_grid,
    double bandwidth,
    const flag_list &flags = {},
    const arma::umat &chan_ind = {},
    const double_list &snr_dB = {},
    const double_list &tx_power_dBm = {},
    const double_list &noise_figure_dB = {},
    arma::Cube<dtype> *power = nullptr);

arma::Cube<dtype> quadriga_lib::calc_capacity(
    const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &hmat,
    double bandwidth,
    const flag_list &flags = {},
    const arma::umat &chan_ind = {},
    const double_list &snr_dB = {},
    const double_list &tx_power_dBm = {},
    const double_list &noise_figure_dB = {},
    arma::Cube<dtype> *power = nullptr);
```

## Inputs:
- **`chan`** — Channels, see [[channel]], `[n_channel]`: downlink channels (Rx = UT) as all channel functions return
  them or, with `"uplink"`, uplink channels (Rx = BS) as they return them with `"uplink"`; with `"reverse"`, those of
  the other direction. The channels of one BS have the same number of BS antennas, those of one UT the same number of
  UT antennas, all the same number of snapshots
- **`hmat`** — Frequency responses instead of `chan`, e.g. from [[freq_response]]; `[n_channel][n_snap]` cubes
  `[n_rx, n_tx, n_carrier]`, sizes as for `chan`, all with the same `n_carrier`
- **`pilot_grid`** — Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier + `bandwidth`,
  as in [[freq_response]]; `[n_carrier]`, at least one
- **`bandwidth`** — Bandwidth in [Hz]: the span of `pilot_grid` (as in [[freq_response]]) and, with `tx_power_dBm`,
  the noise bandwidth, which must then be > 0. In the `hmat` form, only the noise bandwidth, so it is used only with
  `tx_power_dBm`.
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)), in any combination, except
  that at most one precoder or receiver (`"dpc"` to `"mac"` below) can be given; omitted: the downlink, each UT
  served alone with equal power on the BS antennas:
  - `"uplink"`: the uplink, the UTs transmit to their BS (Notes); without other flags, each UT alone with equal
    power on its antennas. Not with the downlink-only schemes `"dpc"`, `"mrt"` and `"rzf"`
  - `"reverse"`: transposes each channel before use (reciprocity), so that downlink channels give the uplink and
    uplink channels the downlink; with all flags
  - `"normalize"`: fixed SNR per snapshot (Notes), so that only the spatial structure counts, e.g. to compare antenna
    setups (Wallace et al. 2003); with all flags, not with `tx_power_dBm`
  - `"waterfill"`: both directions; each UT alone, with water-filling over the eigenmodes of its channel or, with
    `"zf"` in the downlink, over the ZF streams; no effect with `"dpc"` and `"mac"`, not with the other precoders and
    receivers; `"blind"` applies, `"steered"` in the uplink and with `"zf"`
  - `"dpc"`: downlink only; dirty-paper coding (DPC), the sum capacity of each group, shared by its UTs; `"blind"` and
    `"steered"` apply
  - `"mrt"`, `"rzf"`: downlink only; linear precoding of each group by maximum ratio transmission or regularized zero
    forcing, each UT gets the rate of its own streams; `"steered"` applies
  - `"zf"`: both directions; zero-forcing precoder (downlink) or receiver (uplink) of each group; NaN where the group
    cannot be zero-forced (Notes); `"steered"` applies in the downlink
  - `"mrc"`, `"mmse"`: uplink only; linear receiver of each group by maximum ratio combining or minimum mean square
    error, equal power on the UT antennas
  - `"sic"`: uplink only; MMSE receiver with successive interference cancellation, equal power on the UT antennas
  - `"mac"`: uplink only; sum capacity of the multiple-access channel (MAC), SIC with the optimal UT covariances;
    `"blind"` and `"steered"` apply
  - `"sumpower"`: with `"mac"`; the UTs of a group share one power budget, the sum of their powers (Notes)
  - `"blind"`: the transmitters do not know the interference; they water-fill or run DPC as without it, and the rate
    counts the interference as noise. Effect with `"waterfill"`, `"dpc"` and `"mac"`, none with the other schemes
  - `"steered"`: interferers transmit with the covariance of their own scheme instead of equal power on all antennas
    (Notes). Effect with `"dpc"`, `"mrt"`, `"zf"` and `"rzf"` in the downlink and with `"waterfill"` and `"mac"` in
    the uplink, none with the others
- **`chan_ind`** *(optional)* — Index of each channel, 0-based, `[5, n_channel]`, as [[get_channels_tr38901]],
  [[get_channels_from_rays]] and [[get_channels_layout]] return it: Tx node, Rx node, frequency, link (unused),
  serving Tx node of the Rx node; the Tx node is the BS and the Rx node the UT, also with `"uplink"`. The serving Tx
  node of an Rx node needs a channel to it at each of its frequencies. Omitted: one Tx node serves all channels, each
  channel to an Rx node of its own, without interference; in the multi-user schemes they form one group
- **`snr_dB`** *(optional)* — Fixed SNR in dB, one value for all transmitters: the total Tx power over the noise power
  per Rx antenna, before the channel. The channel coefficients scale it, so it is the SNR at the receiver only for
  channels with unit mean power (Notes). Not NaN or +Inf; -Inf gives the rate 0; omitted: 10 dB, unless `tx_power_dBm`
  is given
- **`tx_power_dBm`** *(optional)* — Total Tx power in dBm for the actual SNR, of each BS or, with `"uplink"`, of each
  UT: one value for all, or one value per node, indexed by its number in `chan_ind` (row 0 for the BSs, row 1 for the
  UTs), so at least the largest number + 1 values; not NaN or +Inf; -Inf switches a node off; omitted: fixed SNR
- **`noise_figure_dB`** *(optional)* — Noise figure of all Rx in dB, one value, finite; used with `tx_power_dBm`;
  omitted: 9 dB (UT) or, with `"uplink"`, 5 dB (BS), the FR1 values of TR 38.901 Table 7.9.6.1-1

## Outputs:
- **`power`** *(optional)* — Tx power spent on each served UT, like the rate: with `"dpc"` the trace of its BC
  covariance (another split than `"sumpower"` on the dual uplink; only the sums agree), with the linear precoders its
  streams, in the uplink its own; in the single-user schemes the full power of its Tx node; 0 for a UT with a zero
  channel, NaN where the rate is NaN. In [W] with `tx_power_dBm`, else over the noise power, in the unit of $\rho$
  (Notes)

## Returns:
- Rate in bit/s/Hz, `[n_carrier, n_snap, n_serving]`: one slice per serving channel (the columns of `chan_ind` with
  the Tx node equal to the serving Tx node), in the order of the channels; in the multi-user schemes the rate of the Rx
  node in its group; with `"dpc"`, without `"blind"`, its share of the group's sum capacity, 0 for an Rx node that
  gets no power at the optimum, often a weak one; with `"sic"` and `"mac"`, its share of the sum rate of its group
  (Notes)

## Notes:
- **SNR:** $\rho$ is the total Tx power over the noise power per Rx antenna; the channel coefficients add the gain of
  the link.
  - Fixed SNR (`snr_dB`): $\rho = 10^{\mathrm{SNR}/10}$ for all transmitters, multiplied with the channel coefficients
    as they are. It is the SNR per Rx antenna for channels with $\mathrm{E}\{\lvert h \rvert^2\} = 1$, e.g. TDL
    channels or normalized matrices; the antenna gains of CDL and `"nolinkgain"` channels add to it. Channels with
    link gain give rates near 0 here; use `tx_power_dBm` or `"normalize"` for them
  - With `"normalize"`, all channels of a UT at one frequency are divided by $\sqrt{\beta}$, with $\beta$ the mean
    $\lvert h \rvert^2$ of its serving channel over its antenna pairs and carriers, per snapshot; $\beta = 0$ gives
    the rate 0. In the uplink, this is power control to a fixed SNR at the BS
  - Actual SNR (`tx_power_dBm`): $\rho_b = 10^{(P_b - N)/10}$ for the transmitter $b$ with the power $P_b$ in dBm and
    the noise $N = -174 + 10 \log_{10} B + \mathrm{NF}$ in dBm, $B$ the bandwidth. The channels keep their link gain,
    so channels generated with `"nolinkgain"` give wrong rates here
- **Downlink interference:** the other BSs $b'$ at the frequency of UT $u$ transmit with equal power on their
  $n_{t,b'}$ antennas. With their channels $\mathbf{G}_{b'}$ to UT $u$, the noise and the interference there have the
  covariance

  $$\mathbf{R}_u = \mathbf{I} + \sum_{b'} \frac{\rho_{b'}}{n_{t,b'}} \mathbf{G}_{b'} \mathbf{G}_{b'}^H$$

  - With `"steered"`, a BS $b'$ that serves UTs at that frequency contributes
    $\mathbf{G}_{b'} \mathbf{P}_{b'} \mathbf{G}_{b'}^H$ instead, with the covariance $\mathbf{P}_{b'}$ of its group's
    signal: the sum of the BC covariances $\mathbf{P}_u$ of its UTs (DPC, computed without the interference) or
    $\frac{\rho_{b'}}{S_{b'}} \mathbf{W}_{b'} \mathbf{W}_{b'}^H$ (linear precoders); with equal power where all its
    UTs have zero channels or its ZF cannot zero-force

- **Equal power** (no precoder, receiver or `"waterfill"`), for the serving channel $\mathbf{H}$ with $n_t$ Tx
  antennas and the SNR $\rho$ of its transmitter:

  $$C = \log_2 \operatorname{det} \left( \mathbf{I} + \frac{\rho}{n_t} \mathbf{R}_u^{-1} \mathbf{H} \mathbf{H}^H
  \right)$$

- **Water-filling:** $C = \sum_i \log_2 (1 + p_i \lambda_i)$ over the eigenvalues $\lambda_i$ of
  $\mathbf{H}^H \mathbf{R}_u^{-1} \mathbf{H}$, with the stream powers $p_i = \max(\mu - 1/\lambda_i, 0)$ and
  $\sum_i p_i = \rho$. With `"blind"`, the powers and the eigenvectors $\mathbf{V}$ come from
  $\mathbf{H}^H \mathbf{H}$, and the rate is

  $$C = \log_2 \operatorname{det} \left( \mathbf{I} + \mathbf{R}_u^{-1} \mathbf{H} \mathbf{Q} \mathbf{H}^H \right),
  \quad \mathbf{Q} = \mathbf{V} \mathrm{diag}(p_i) \mathbf{V}^H$$

- **DPC** (downlink): the UTs $u = 1 \ldots K$ of a group, numbered in the order of their channels.
  - Sum capacity of the dual uplink (Vishwanath et al. 2003) on the whitened channels
    $\tilde{\mathbf{H}}_u = \mathbf{L}_u^{-1} \mathbf{H}_u$, $\mathbf{R}_u = \mathbf{L}_u \mathbf{L}_u^H$, over
    positive semidefinite $\mathbf{Q}_u$ with $\sum_u \operatorname{tr} \mathbf{Q}_u = \rho$:

    $$C = \max \log_2 \operatorname{det} \left( \mathbf{I} + \sum_u \tilde{\mathbf{H}}_u^H \mathbf{Q}_u
    \tilde{\mathbf{H}}_u \right)$$

  - Shares: UT $u$ gets its rate when the first UT is encoded first; the shares add up to $C$:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l \le u} \tilde{\mathbf{H}}_l^H \mathbf{Q}_l
    \tilde{\mathbf{H}}_l \right) -
    \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l < u} \tilde{\mathbf{H}}_l^H \mathbf{Q}_l
    \tilde{\mathbf{H}}_l \right)$$

  - Iteration: sum-power iterative water-filling (Jindal et al. 2005) until the duality gap, a bound on how far $C$ is
    below the maximum, is at most $10^{-5} C + 10^{-9}$, or 300 iterations, after which the gap can be larger. The gap
    bounds $C$ only: the shares, the powers and, with `"blind"` or `"steered"`, the rates can deviate more, most at high
    SNR and in groups with nearly parallel channels
  - With `"blind"`, the iteration runs on $\mathbf{H}_u$; the BS sends the BC covariances $\mathbf{P}_u$ that give
    these shares without interference, and UT $u$ gets

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \left( \mathbf{R}_u + \sum_{l > u} \mathbf{H}_u \mathbf{P}_l
    \mathbf{H}_u^H \right)^{-1}
    \mathbf{H}_u \mathbf{P}_u \mathbf{H}_u^H \right)$$

- **Linear precoders** (downlink): the $S = \sum_u n_{r,u}$ Rx antennas of a group are its streams. With the channels
  $\mathbf{H}_u$ of its UTs stacked to $\mathbf{H}$ `[S, n_t]` and the SNR $\rho$ of its BS, the precoders are

  $$\mathbf{W}_\mathrm{MRT} = \mathbf{H}^H, \quad \mathbf{W}_\mathrm{ZF} = \mathbf{H}^H \left( \mathbf{H} \mathbf{H}^H
  \right)^{-1}, \quad
  \mathbf{W}_\mathrm{RZF} = \mathbf{H}^H \left( \mathbf{H} \mathbf{H}^H + \frac{S}{\rho} \mathbf{I} \right)^{-1}$$

  - Each column of $\mathbf{W}$ is scaled to unit norm and gets the power $\rho/S$ (with MRT and RZF, a zero column
    from an Rx antenna with a zero channel gets none). With ZF and `"waterfill"`, stream $k$ gets
    $p_k = \max(\mu - 1/g_k, 0)$ with $\sum_k p_k = \rho$ over the gains
    $g_k = \lvert \mathbf{h}_k \mathbf{w}_k \rvert^2 / [\mathbf{R}_u]_{kk}$ at its Rx antenna
    ($[\mathbf{R}_u]_{kk} = 1$ with `"blind"`), optimal for UTs with one antenna; $p_k$ then replaces $\rho/S$ below.
    UT $u$ decodes its streams $\mathbf{W}_u$ jointly, with the streams $\mathbf{W}_{\bar u}$ of the other UTs as
    interference:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \frac{\rho}{S} \left( \mathbf{R}_u + \frac{\rho}{S}
    \mathbf{H}_u \mathbf{W}_{\bar u}
    \mathbf{W}_{\bar u}^H \mathbf{H}_u^H \right)^{-1} \mathbf{H}_u \mathbf{W}_u \mathbf{W}_u^H \mathbf{H}_u^H
    \right)$$

  - ZF needs $S \le n_t$ and linearly independent rows of $\mathbf{H}$ (with the rows scaled to unit norm, the
    smallest eigenvalue of $\mathbf{H} \mathbf{H}^H$ above $10^{-12} S$); otherwise the slices of the group are NaN at
    that carrier, also where an Rx antenna has a zero channel. RZF is NaN where nearly parallel channels at an SNR
    above about 90 dB, with the array gain, make the matrix it inverts too ill-conditioned
  - RZF also suppresses the interference between the streams of one UT, which decodes them jointly anyway; with
    several Rx antennas per UT, MRT can therefore give more at a low SNR
  - A UT whose serving channel is zero at a carrier is left out there and gets the rate 0

- **Uplink** (`"uplink"`): UT $u$ sends with the SNR $\rho_u$ over its channel $\mathbf{G}_u$ `[n_bs, n_t,u]` to its
  BS.
  - The UTs $u'$ of the other BSs at that frequency interfere at the BS with equal power on their antennas:

    $$\mathbf{R} = \mathbf{I} + \sum_{u'} w_{u'} \frac{\rho_{u'}}{n_{t,u'}} \mathbf{G}_{u'} \mathbf{G}_{u'}^H$$

    with $w_{u'} = 1$ in the multi-user schemes, where all UTs send at once, and $w_{u'} = 1/K$ in the single-user
    schemes, where the $K$ UTs of each BS take turns: the mean interference, which gives slightly lower rates than the
    mean over the turns. With `"steered"`, water-filling UTs send their own covariance instead, computed without
    interference: with `"waterfill"` that of their own link, with `"mac"` that of their group
  - Equal power and water-filling: as in the downlink with $\mathbf{H} = \mathbf{G}_u$ and $\mathbf{R}_u = \mathbf{R}$
  - Multi-user schemes: the UTs of a group send at once with $\mathbf{Q}_u = \frac{\rho_u}{n_{t,u}} \mathbf{I}$ or,
    with `"mac"`, the water-filled $\mathbf{Q}_u$. With
    $\mathbf{Z}_u = \mathbf{R} + \sum_{l \ne u} \mathbf{G}_l \mathbf{Q}_l \mathbf{G}_l^H$, MMSE gives

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \mathbf{Z}_u^{-1} \mathbf{G}_u \mathbf{Q}_u \mathbf{G}_u^H
    \right)$$

    MRC and ZF filter with the rows $\mathbf{F}_u$ (MRC: a basis of the range of $\mathbf{G}_u$; ZF: the rows of UT
    $u$ in $(\mathbf{G}^H \mathbf{G})^{-1} \mathbf{G}^H$, $\mathbf{G}$ the stacked channels), and the BS decodes the
    streams of UT $u$ jointly:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{F}_u (\mathbf{Z}_u + \mathbf{G}_u \mathbf{Q}_u \mathbf{G}_u^H)
    \mathbf{F}_u^H \right) -
    \log_2 \operatorname{det} \left( \mathbf{F}_u \mathbf{Z}_u \mathbf{F}_u^H \right)$$

    ZF needs $\sum_u n_{t,u} \le n_{bs}$ and linearly independent columns of $\mathbf{G}$; otherwise NaN, as in the
    downlink
  - SIC and MAC decode the UTs of a group in the reverse order of their columns in `chan_ind`, the last one first.
    With the whitened channels $\tilde{\mathbf{G}}_u = \mathbf{L}^{-1} \mathbf{G}_u$,
    $\mathbf{R} = \mathbf{L} \mathbf{L}^H$, the shares add up to the sum rate, as those of DPC:

    $$C_u = \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l \le u} \tilde{\mathbf{G}}_l \mathbf{Q}_l
    \tilde{\mathbf{G}}_l^H \right) -
    \log_2 \operatorname{det} \left( \mathbf{I} + \sum_{l < u} \tilde{\mathbf{G}}_l \mathbf{Q}_l
    \tilde{\mathbf{G}}_l^H \right)$$

  - MAC: the sum capacity over positive semidefinite $\mathbf{Q}_u$ with $\operatorname{tr} \mathbf{Q}_u = \rho_u$ by
    iterative water-filling (Yu et al. 2004), each UT in turn, until the duality gap is at most
    $10^{-10} C + 10^{-12}$, or 300 sweeps; with `"blind"`, the UTs water-fill on $\mathbf{G}_u$ without the
    interference
  - `"sumpower"`: one constraint $\sum_u \operatorname{tr} \mathbf{Q}_u = \sum_u \rho_u$ instead, by the iteration of
    DPC. Without interference from other cells, the sum rate equals that of DPC on the reversed channels with the BS
    power $\sum_u \rho_u$ (duality): with a fixed SNR, `snr_dB` $- 10 \log_{10} K$ for the uplink; with
    `tx_power_dBm`, the same `noise_figure_dB` in both directions
- **`"reverse"`:** each channel matrix is transposed before use, the reciprocal channel of [[channel_reverse]]
- **Non-finite values** in the channels are not checked; they give NaN in every rate that depends on them: in the
  multi-user schemes usually in all slices of the group, with `"steered"` also in those of the UTs that its BS
  interferes
- **Precision:** computed in double precision; [[freq_response]] computes the frequency responses of `chan` in single
  precision

## See also:
- [[freq_response]] (frequency response)
- [[channel_reverse]] (reciprocal channel)
- [[calc_eigenvalues]] (eigenvalues of the channel covariance)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios with their index)
MD!*/

template <typename dtype>
arma::Cube<dtype> quadriga_lib::calc_capacity(const std::vector<channel<dtype>> &chan,
                                              const double_list &pilot_grid_in,
                                              double bandwidth,
                                              const flag_list &flags,
                                              const arma::umat &chan_ind,
                                              const double_list &snr_dB,
                                              const double_list &tx_power_dBm,
                                              const double_list &noise_figure_dB,
                                              arma::Cube<dtype> *power)
{
    if (chan.empty())
        throw std::invalid_argument("Input 'chan' cannot be empty.");
    const arma::uword n_channel = (arma::uword)chan.size(), n_snap = (arma::uword)chan[0].coeff.size();
    arma::uvec n_rx(n_channel), n_tx(n_channel);
    for (arma::uword c = 0; c < n_channel; ++c)
    {
        const auto &coeff = chan[c].coeff;
        const std::string entry = "Entry " + std::to_string(c) + ": ";
        if (coeff.empty())
            throw std::invalid_argument(entry + "The channel has no snapshots.");
        if (coeff.size() != n_snap)
            throw std::invalid_argument(entry + "The channel has another number of snapshots than the first one.");
        if (chan[c].delay.size() != n_snap)
            throw std::invalid_argument(entry + "The channel must have one delay cube per snapshot.");
        n_rx[c] = coeff[0].n_rows, n_tx[c] = coeff[0].n_cols;
        for (const auto &x : coeff)
            if (x.n_rows != n_rx[c] || x.n_cols != n_tx[c])
                throw std::invalid_argument(entry + "The snapshots of the channel have different sizes.");
    }
    const arma::vec &pilot_grid = pilot_grid_in.vec();
    if (pilot_grid.is_empty())
        throw std::invalid_argument("Input 'pilot_grid' must have at least one element.");
    if (!pilot_grid.is_finite())
        throw std::invalid_argument("Input 'pilot_grid' must contain finite values only.");
    if (!(bandwidth >= 0.0) || !std::isfinite(bandwidth))
        throw std::invalid_argument("Input 'bandwidth' must be finite and non-negative.");
    const qd_cap_plan pl = qd_cap_make_plan(n_rx, n_tx, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, noise_figure_dB);
    const arma::uword n_slice = pl.serving.n_elem, n_carrier = pilot_grid.n_elem;

    // Carrier blocks: at most 4096 carriers (all OFDM grids of 5G NR in one block) and at most about 256 MiB for the
    // frequency responses of all channels and the covariances of "steered"
    const double bytes = std::max(1.0, double(arma::accu(n_rx % n_tx))) * double(sizeof(std::complex<dtype>)) +
                         qd_cap_steer_bytes(pl);
    const arma::uword n_max = std::min(arma::uword(4096), arma::uword(268435456.0 / bytes));
    const arma::uword n_blk = std::max(arma::uword(1), std::min(n_carrier, n_max));
    const arma::uword n_block = (n_carrier + n_blk - 1) / n_blk;

    // Frequency responses of the channels 'list' at the carriers of block b, in parallel over the channels above about
    // 1e5 multiply-adds over all paths, antenna pairs and carriers. Measured as for the rates: the best runs break even
    // at about 2e4, the median runs under the load were often slower up to 1e6
    std::vector<arma::Cube<std::complex<dtype>>> buf(n_channel);
    std::vector<const std::complex<dtype> *> h(n_channel, nullptr);
    arma::uvec all = arma::regspace<arma::uvec>(0, n_channel - 1);
    auto fill = [&](arma::uword i_snap, arma::uword b, const arma::uvec &list)
    {
        const arma::uword k0 = b * n_blk, n_k = std::min(n_blk, n_carrier - k0);
        const arma::vec grid = pilot_grid.subvec(k0, k0 + n_k - 1);
        double work = 0.0;
        for (const arma::uword c : list)
            work += double(n_rx[c] * n_tx[c] * chan[c].coeff[i_snap].n_slices * n_k);
        qd_batch_loop(list.n_elem, work > 1.0e5 && list.n_elem > 1, "Entry", [&](size_t i)
                      {
                          const arma::uword c = list[i];
                          quadriga_lib::freq_response(chan[c].coeff[i_snap], chan[c].delay[i_snap], grid, bandwidth, buf[c]);
                          h[c] = buf[c].memptr(); }, &list);
        return n_k;
    };
    // Sum of |h|^2 of the serving channels over the first n_k carriers of the buffers
    arma::vec power_sum(n_slice), n_sum(n_slice);
    for (arma::uword s = 0; s < n_slice; ++s)
        n_sum[s] = double(n_rx[pl.serving[s]] * n_tx[pl.serving[s]] * n_carrier);
    auto add_power = [&](arma::uword n_k)
    {
        for (arma::uword s = 0; s < n_slice; ++s)
        {
            const std::complex<dtype> *p = h[pl.serving[s]];
            for (arma::uword i = 0; i < n_rx[pl.serving[s]] * n_tx[pl.serving[s]] * n_k; ++i)
                power_sum[s] += std::norm(std::complex<double>((double)p[i].real(), (double)p[i].imag()));
        }
    };

    arma::cube rate(n_carrier, n_snap, n_slice, arma::fill::zeros), pw;
    if (power)
        pw.zeros(n_carrier, n_snap, n_slice);
    for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
    {
        // "normalize" needs the power of the serving channels over all carriers first
        power_sum.zeros();
        if (pl.normalize && n_block > 1)
            for (arma::uword b = 0; b < n_block; ++b)
                add_power(fill(i_snap, b, pl.serving));
        arma::vec amp;
        for (arma::uword b = 0; b < n_block; ++b)
        {
            const arma::uword n_k = fill(i_snap, b, all);
            if (pl.normalize && n_block == 1)
                add_power(n_k);
            if (b == 0)
                amp = qd_cap_amplitudes(pl, power_sum, n_sum);
            qd_cap_block(pl, h, n_k, amp, rate, b * n_blk, i_snap, power ? &pw : nullptr);
        }
    }
    if (power) // NaN wherever the rate is NaN
    {
        pw.elem(arma::find_nonfinite(rate)).fill(qd_cap_nan);
        *power = arma::conv_to<arma::Cube<dtype>>::from(pw * pl.noise);
    }
    return arma::conv_to<arma::Cube<dtype>>::from(rate);
}

template <typename dtype>
arma::Cube<dtype> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &hmat,
                                              double bandwidth,
                                              const flag_list &flags,
                                              const arma::umat &chan_ind,
                                              const double_list &snr_dB,
                                              const double_list &tx_power_dBm,
                                              const double_list &noise_figure_dB,
                                              arma::Cube<dtype> *power)
{
    if (hmat.empty())
        throw std::invalid_argument("Input 'hmat' cannot be empty.");
    const arma::uword n_channel = (arma::uword)hmat.size(), n_snap = (arma::uword)hmat[0].size();
    const arma::uword n_carrier = n_snap == 0 ? 0 : hmat[0][0].n_slices;
    arma::uvec n_rx(n_channel), n_tx(n_channel);
    for (arma::uword c = 0; c < n_channel; ++c)
    {
        const std::string entry = "Entry " + std::to_string(c) + ": ";
        if (hmat[c].empty())
            throw std::invalid_argument(entry + "The channel has no snapshots.");
        if (hmat[c].size() != n_snap)
            throw std::invalid_argument(entry + "The channel has another number of snapshots than the first one.");
        n_rx[c] = hmat[c][0].n_rows, n_tx[c] = hmat[c][0].n_cols;
        for (const auto &x : hmat[c])
            if (arma::size(x) != arma::size(hmat[c][0]))
                throw std::invalid_argument(entry + "The snapshots of the channel have different sizes.");
        if (hmat[c][0].n_slices != n_carrier)
            throw std::invalid_argument(entry + "The frequency responses have another number of carriers than those of the first channel.");
    }
    const qd_cap_plan pl = qd_cap_make_plan(n_rx, n_tx, bandwidth, flags, chan_ind, snr_dB, tx_power_dBm, noise_figure_dB);
    const arma::uword n_slice = pl.serving.n_elem;

    // Carrier blocks of at most about 256 MiB for the covariances of "steered"
    const double bytes = std::max(1.0, qd_cap_steer_bytes(pl));
    const arma::uword n_blk = std::max(arma::uword(1), std::min(n_carrier, arma::uword(268435456.0 / bytes)));

    arma::cube rate(n_carrier, n_snap, n_slice, arma::fill::zeros), pw;
    if (power)
        pw.zeros(n_carrier, n_snap, n_slice);
    std::vector<const std::complex<dtype> *> h(n_channel), hb(n_channel);
    arma::vec power_sum(n_slice), n_sum(n_slice);
    for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
    {
        for (arma::uword c = 0; c < n_channel; ++c)
            h[c] = hmat[c][i_snap].memptr();
        for (arma::uword s = 0; s < n_slice && pl.normalize; ++s)
        {
            const arma::Cube<std::complex<dtype>> &x = hmat[pl.serving[s]][i_snap];
            double sum = 0.0;
            for (const auto &v : x)
                sum += std::norm(std::complex<double>((double)v.real(), (double)v.imag()));
            power_sum[s] = sum, n_sum[s] = double(x.n_elem);
        }
        const arma::vec amp = qd_cap_amplitudes(pl, power_sum, n_sum);
        for (arma::uword k0 = 0; k0 < n_carrier; k0 += n_blk)
        {
            for (arma::uword c = 0; c < n_channel; ++c)
                hb[c] = h[c] + k0 * n_rx[c] * n_tx[c];
            qd_cap_block(pl, hb, std::min(n_blk, n_carrier - k0), amp, rate, k0, i_snap, power ? &pw : nullptr);
        }
    }
    if (power) // NaN wherever the rate is NaN
    {
        pw.elem(arma::find_nonfinite(rate)).fill(qd_cap_nan);
        *power = arma::conv_to<arma::Cube<dtype>>::from(pw * pl.noise);
    }
    return arma::conv_to<arma::Cube<dtype>>::from(rate);
}

template arma::Cube<float> quadriga_lib::calc_capacity(const std::vector<channel<float>> &chan, const double_list &pilot_grid,
                                                       double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                       const double_list &snr_dB, const double_list &tx_power_dBm,
                                                       const double_list &noise_figure_dB, arma::Cube<float> *power);

template arma::Cube<double> quadriga_lib::calc_capacity(const std::vector<channel<double>> &chan, const double_list &pilot_grid,
                                                        double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                        const double_list &snr_dB, const double_list &tx_power_dBm,
                                                        const double_list &noise_figure_dB, arma::Cube<double> *power);

template arma::Cube<float> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<float>>>> &hmat,
                                                       double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                       const double_list &snr_dB, const double_list &tx_power_dBm,
                                                       const double_list &noise_figure_dB, arma::Cube<float> *power);

template arma::Cube<double> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<double>>>> &hmat,
                                                        double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                        const double_list &snr_dB, const double_list &tx_power_dBm,
                                                        const double_list &noise_figure_dB, arma::Cube<double> *power);
