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

    // Mode flags; a call takes at most one
    const std::vector<std::string> qd_cap_modes = {"waterfill", "dpc", "mrt", "zf", "rzf"};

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

    // Sum capacity of a group of users by dirty-paper coding (DPC), from the dual uplink (Vishwanath et al. 2003):
    // C = max log2 det(I + sum_u H_u^H Q_u H_u) over Q_u >= 0 with sum_u tr Q_u = 1, the channels H_u [n_r, n_t] with
    // the SNR included and, interference-aware, whitened. Sum-power iterative water-filling (Jindal et al. 2005,
    // Sec. V) from Q_u = 0, with an exact line search between the iterate and the water-filling result, until the
    // duality gap is at most 1e-5 C + 1e-9 bit or after 300 iterations. Sets Q [K] and returns the shares of the users
    // by the chain rule, user 0 encoded first; NaN if a value is not finite. Each user has at least one Rx antenna,
    // n_t > 0.
    arma::vec qd_cap_dpc(const std::vector<arma::cx_mat> &H_in, std::vector<arma::cx_mat> &Q)
    {
        const arma::uword K = H_in.size(), n_t = H_in[0].n_cols;
        arma::vec share(K, arma::fill::zeros), fail(K);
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
        if (N < n_t)
        {
            arma::cx_mat Hc(N, n_t), M, U;
            arma::uword i = 0;
            for (const auto &x : H_in)
                Hc.rows(i, i + x.n_rows - 1) = x, i += x.n_rows;
            const double trace = qd_cap_gram(Hc, M);
            if (!std::isfinite(trace))
                return fail;
            qd_jacobi_eigenvalues(M, trace, &U);
            for (arma::uword k = 0; k < N; ++k)
                U.col(k) *= std::sqrt(std::max(M.at(k, k).real(), 0.0));
            i = 0;
            for (auto &x : H)
                x = U.rows(i, i + x.n_rows - 1), i += x.n_rows;
        }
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
            if (!(gap > 1e-5 * C + 1e-9) || it == 300) // Also stops on NaN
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

        // Shares by the chain rule: log2 det(I + sum_{l <= u} ...) - log2 det(I + sum_{l < u} ...)
        arma::cx_mat T(r, r, arma::fill::eye);
        double prev = 0.0;
        for (arma::uword u = 0; u < K; ++u)
        {
            T += H[u].t() * Q[u] * H[u];
            arma::cx_mat L = T;
            const double cur = qd_cap_chol(L);
            share[u] = cur - prev, prev = cur;
        }
        return share;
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
    // times its trace). mode: 1 = MRT, 2 = ZF, 3 = RZF
    arma::cx_mat qd_cap_precoder(const std::vector<arma::cx_mat> &H_in, int mode)
    {
        arma::cx_mat H;
        for (const auto &x : H_in)
            H = arma::join_cols(H, x);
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
        for (arma::uword j = 0; j < S; ++j)
        {
            const double n = arma::norm(W.col(j));
            W.col(j) *= (n > 0.0) ? 1.0 / (n * std::sqrt(double(S))) : 0.0;
        }
        return W;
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
        bool normalize = false, waterfill = false, dpc = false, blind = false, steered = false;
        int linear = 0; // Linear precoder: 0 = none, 1 = "mrt", 2 = "zf", 3 = "rzf"
    };

    // Checks the inputs and builds the plan; n_rx and n_tx per channel
    qd_cap_plan qd_cap_make_plan(const arma::uvec &n_rx, const arma::uvec &n_tx, double bandwidth,
                                 const quadriga_lib::flag_list &flags, const arma::umat &chan_ind,
                                 const quadriga_lib::double_list &snr_dB_in,
                                 const quadriga_lib::double_list &tx_power_dBm_in, double noise_figure_dB)
    {
        flags.check({"waterfill", "dpc", "mrt", "zf", "rzf", "blind", "steered", "normalize"});
        int n_mode = 0;
        for (const auto &m : qd_cap_modes)
            n_mode += flags.has(m) ? 1 : 0;
        if (n_mode > 1)
            throw std::invalid_argument("Input 'flags' can hold only one mode flag.");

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
        pl.blind = flags.has("blind"), pl.steered = flags.has("steered");
        pl.linear = flags.has("mrt") ? 1 : (flags.has("zf") ? 2 : (flags.has("rzf") ? 3 : 0));
        pl.n_rx = n_rx, pl.n_tx = n_tx;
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
            if (!rx_ant.emplace(rx(c), n_rx[c]).second && rx_ant[rx(c)] != n_rx[c])
                throw std::invalid_argument(entry(c) + "The channel has another number of Rx antennas than an earlier "
                                                       "channel of its Rx node.");
            if (!tx_ant.emplace(pl.tx[c], n_tx[c]).second && tx_ant[pl.tx[c]] != n_tx[c])
                throw std::invalid_argument(entry(c) + "The channel has another number of Tx antennas than an earlier "
                                                       "channel of its Tx node.");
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
        for (arma::uword c = 0; c < n_channel; ++c)
        {
            const auto g = group_of.find(std::make_pair(pl.tx[c], freq(c)));
            pl.tx_group[c] = (g == group_of.end()) ? pl.groups.size() : g->second;
            pl.slice[c] = slice_of.at(std::make_pair(rx(c), freq(c)));
            if (pl.tx[c] != serv(c))
                pl.interferers[pl.slice[c]].push_back(c);
        }

        // SNR of the Tx node of each channel: fixed, or the Tx power over the thermal noise in the bandwidth with the
        // noise figure
        if (!fixed && tx_power_dBm.n_elem != 1 && n_channel != 0 && pl.tx.max() >= tx_power_dBm.n_elem)
            throw std::invalid_argument("Input 'tx_power_dBm' must have one value or at least one per Tx node.");
        pl.rho.set_size(n_channel);
        const double noise_dBm = -174.0 + 10.0 * std::log10(bandwidth) + noise_figure_dB;
        for (arma::uword c = 0; c < n_channel; ++c)
            pl.rho[c] = fixed ? std::pow(10.0, (snr_dB.is_empty() ? 10.0 : snr_dB[0]) / 10.0)
                              : std::pow(10.0, (tx_power_dBm[tx_power_dBm.n_elem == 1 ? 0 : pl.tx[c]] - noise_dBm) / 10.0);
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
        return bytes;
    }

    // Rates of all slices at the carriers k = 0 ... n_k - 1 of a block, written to rate(k_out + k, i_snap, slice).
    // h[c] points to the frequency response of channel c at the first carrier of the block, [n_rx, n_tx] per carrier.
    template <typename dtype>
    void qd_cap_block(const qd_cap_plan &pl, const std::vector<const std::complex<dtype> *> &h, arma::uword n_k,
                      const arma::vec &amp, arma::cube &rate, arma::uword k_out, arma::uword i_snap)
    {
        // Matrix [n_rx, n_tx] of channel c at carrier k, scaled by its amplitude
        auto get = [&](arma::uword c, arma::uword k)
        {
            const arma::uword n_r = pl.n_rx[c], n_t = pl.n_tx[c];
            const std::complex<dtype> *p = h[c] + k * n_r * n_t;
            arma::cx_mat H(n_r, n_t, arma::fill::none);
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
                const arma::cx_mat W = qd_cap_precoder(H, pl.linear);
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
            if (pl.blind && any) // The BC covariances without interference, the rates with it
            {
                std::vector<arma::cx_mat> P;
                const bool ok = dpc_bc(H, P);
                r.fill(qd_cap_nan);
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
            const arma::cx_mat W = qd_cap_precoder(H, pl.linear);
            arma::uword i = 0; // First stream of user u
            for (arma::uword u = 0; u < H.size(); ++u)
            {
                const arma::uword n_r = H[u].n_rows;
                double r = qd_cap_nan; // ZF cannot zero-force
                if (!W.is_empty())
                {
                    arma::cx_mat B = H[u] * W, Z = interference(slices[u], k);
                    if (Z.is_empty())
                        Z.eye(n_r, n_r);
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

        // Rate of one group at one carrier; each served Rx node alone in the single-link modes
        auto run = [&](arma::uword g, arma::uword k)
        {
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
        if (!steer.empty()) // Pass 1 of "steered": all groups, before any interference is evaluated
        {
#pragma omp parallel for schedule(dynamic) if (ops > 1.0e4 && n_task > 1)
            for (long long t = 0; t < n_task; ++t)
            {
                OMP_SAFE_CALL(error, msg, run_steer((arma::uword)t / n_k, (arma::uword)t % n_k));
            }
            if (error)
                throw std::runtime_error(msg);
        }
#pragma omp parallel for schedule(dynamic) if (ops > 1.0e4 && n_task > 1)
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
Calculate the capacity or rate of each served Rx node of a downlink per carrier and snapshot

- For each Rx node (a UT) that a Tx node serves, the function computes how many bit/s/Hz the MIMO downlink can carry
  at each carrier and snapshot.
- It takes downlink channels with their index, as the channel functions return them, or frequency responses, e.g.
  measured ones.
- The index names the serving Tx node of each Rx node. The channels of the other Tx nodes to that Rx node at the same
  frequency are interference.
- The single-link modes (equal power, water-filling) give each Rx node the capacity of its own link. The multi-user
  modes (DPC, linear precoders) serve the Rx nodes of one Tx node at one frequency together, as a group.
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
    double noise_figure_dB = 9.0);

arma::Cube<dtype> quadriga_lib::calc_capacity(
    const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &hmat,
    double bandwidth,
    const flag_list &flags = {},
    const arma::umat &chan_ind = {},
    const double_list &snr_dB = {},
    const double_list &tx_power_dBm = {},
    double noise_figure_dB = 9.0);
```

## Inputs:
- **`chan`** — Downlink channels (Rx = UT), see [[channel]], as all channel functions return them without `"uplink"`;
  the channels of one Tx node have the same number of Tx antennas, those of one Rx node the same number of Rx
  antennas, all the same number of snapshots. Uplink channels give wrong rates; reverse them with [[channel_reverse]]
  first; `[n_channel]`
- **`hmat`** — Frequency responses instead of `chan`, e.g. from [[freq_response]]; `[n_channel][n_snap]` cubes
  `[n_rx, n_tx, n_carrier]`, sizes as for `chan`, all with the same `n_carrier`
- **`pilot_grid`** — Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier + `bandwidth`,
  as in [[freq_response]]; `[n_carrier]`, at least one
- **`bandwidth`** — Bandwidth in [Hz]: the span of `pilot_grid` (as in [[freq_response]]) and, with `tx_power_dBm`,
  the noise bandwidth, which must then be > 0. In the `hmat` form, only the noise bandwidth, so it is used only with
  `tx_power_dBm`.
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); at most one mode flag;
  default: none (equal power):
  - `"waterfill"`: water-filling over the eigenmodes of the channel
  - `"dpc"`: dirty-paper coding (DPC), the sum capacity of each group of Rx nodes, shared by them
  - `"mrt"`: linear precoding of each group by maximum ratio transmission; each Rx node gets the rate of its own
    streams
  - `"zf"`: linear precoding of each group by zero forcing; NaN where the group cannot be zero-forced (Notes)
  - `"rzf"`: linear precoding of each group by regularized zero forcing
  - `"blind"`: the Tx node does not know the interference and water-fills or runs DPC as without it; the rate counts
    the interference as noise. No effect with equal power and the linear precoders
  - `"steered"`: in the multi-user modes, interfering Tx nodes transmit with the covariance of their own group (DPC
    computed without interference, or the precoder) instead of equal power on all antennas; no effect in the other
    modes
  - `"normalize"`: fixed SNR per snapshot (Notes), so that only the spatial structure counts, e.g. to compare
    antenna setups (Wallace et al. 2003); not with `tx_power_dBm`
- **`chan_ind`** *(optional)* — Index of each channel, 0-based, `[5, n_channel]`, as [[get_channels_tr38901]],
  [[get_channels_from_rays]] and [[get_channels_layout]] return it: Tx node, Rx node, frequency, link (unused),
  serving Tx node of the Rx node. The serving Tx node of an Rx node needs a channel to it at each of its frequencies.
  Omitted: one Tx node serves all channels, each channel to an Rx node of its own, without interference; in the
  multi-user modes they form one group
- **`snr_dB`** *(optional)* — Fixed SNR per Rx antenna in dB, one value, not NaN or +Inf, on the channels as given
  (Notes); -Inf gives the rate 0; omitted: 10 dB, unless `tx_power_dBm` is given
- **`tx_power_dBm`** *(optional)* — Total Tx power in dBm for the actual SNR, one value for all Tx nodes or one per Tx
  node (at least the largest Tx node in `chan_ind` + 1 values), not NaN or +Inf; -Inf switches a node off; omitted:
  fixed SNR
- **`noise_figure_dB`** *(optional)* — Noise figure of all Rx in dB, finite; used with `tx_power_dBm`

## Returns:
- Rate in bit/s/Hz, `[n_carrier, n_snap, n_serving]`: one slice per serving channel (the columns of `chan_ind` with
  the Tx node equal to the serving Tx node), in the order of the channels; in the multi-user modes the rate of the Rx
  node in its group; with `"dpc"`, without `"blind"`, its share of the group's sum capacity, 0 for an Rx node that
  gets no power at the optimum, often a weak one

## Notes:
- **SNR:** $\rho$ is the total Tx power over the noise power per Rx antenna.
  - Fixed SNR: $\rho = 10^{\mathrm{SNR}/10}$ with $\mathrm{SNR}$ = `snr_dB` for all Tx nodes, on the channels as
    given; it is the SNR per Rx antenna for channels with $\mathrm{E}\{\lvert h \rvert^2\} = 1$, e.g. TDL channels or
    normalized matrices; the antenna gains of CDL and `"nolinkgain"` channels add to it. Channels with link gain give
    rates near 0 here; use `tx_power_dBm` or `"normalize"` for them
  - With `"normalize"`, all channels of an Rx node at one frequency are divided by $\sqrt{\beta}$, with $\beta$ the
    mean $\lvert h \rvert^2$ of its serving channel over its antenna pairs and carriers, per snapshot; $\beta = 0$
    gives the rate 0
  - Actual SNR: $\rho_b = 10^{(P_b - N)/10}$ for Tx node $b$ with the power $P_b$ in dBm and the noise
    $N = -174 + 10 \log_{10} B + \mathrm{NF}$ in dBm, $B$ the bandwidth. The channels keep their link gain, so
    channels generated with `"nolinkgain"` give wrong rates here
- **Interference:** the other Tx nodes $b'$ transmit with equal power on their $n_{t,b'}$ antennas. With their
  channels $G_{b'}$ to Rx node $u$, the noise and the interference there have the covariance

  $$R_u = I + \sum_{b'} \frac{\rho_{b'}}{n_{t,b'}} G_{b'} G_{b'}^H$$

  - With `"steered"`, a Tx node $b'$ that serves Rx nodes at that frequency contributes $G_{b'} P_{b'} G_{b'}^H$
    instead, with the covariance $P_{b'}$ of its group's signal: the sum of the BC covariances $P_u$ of its users
    (DPC, computed without the interference) or $\frac{\rho_{b'}}{S_{b'}} W_{b'} W_{b'}^H$ (linear precoders); with
    equal power where all its Rx nodes have zero channels or its ZF cannot zero-force

- **Equal power** (no mode flag), for the serving channel $H$ with $n_t$ Tx antennas and the SNR $\rho$ of the serving
  Tx node:

  $$C = \log_2 \operatorname{det} \left( I + \frac{\rho}{n_t} R_u^{-1} H H^H \right)$$

- **Water-filling:** $C = \sum_i \log_2 (1 + p_i \lambda_i)$ over the eigenvalues $\lambda_i$ of $H^H R_u^{-1} H$,
  with the stream powers $p_i = \max(\mu - 1/\lambda_i, 0)$ and $\sum_i p_i = \rho$. With `"blind"`, the powers and
  the eigenvectors $V$ come from $H^H H$, and the rate is

  $$C = \log_2 \operatorname{det}(I + R_u^{-1} H Q H^H), \quad Q = V \mathrm{diag}(p) V^H$$

- **DPC:** the users $u = 1 \ldots K$ of a group, numbered in the order of their channels.
  - Sum capacity of the dual uplink (Vishwanath et al. 2003) on the whitened channels $\tilde H_u = L_u^{-1} H_u$,
    $R_u = L_u L_u^H$, over positive semidefinite $Q_u$ with $\sum_u \operatorname{tr} Q_u = \rho$:

    $$C = \max \log_2 \operatorname{det} \left( I + \sum_u \tilde H_u^H Q_u \tilde H_u \right)$$

  - Shares: user $u$ gets its rate when the first user is encoded first; the shares add up to $C$:

    $$C_u = \log_2 \operatorname{det} \left( I + \sum_{l \le u} \tilde H_l^H Q_l \tilde H_l \right) -
    \log_2 \operatorname{det} \left( I + \sum_{l < u} \tilde H_l^H Q_l \tilde H_l \right)$$

  - Iteration: sum-power iterative water-filling (Jindal et al. 2005) until the duality gap, a bound on how far $C$ is
    below the maximum, is at most $10^{-5} C + 10^{-9}$, or 300 iterations, after which the gap can be larger. The gap
    bounds $C$ only: the shares and, with `"blind"` or `"steered"`, the rates can deviate more, most at high SNR and
    in groups with nearly parallel channels
  - With `"blind"`, the iteration runs on $H_u$; the Tx node sends the BC covariances $P_u$ that give these shares
    without interference, and user $u$ gets

    $$C_u = \log_2 \operatorname{det} \left( I + \left( R_u + \sum_{l > u} H_u P_l H_u^H \right)^{-1}
    H_u P_u H_u^H \right)$$

- **Linear precoders:** the $S = \sum_u n_{r,u}$ Rx antennas of a group are its streams. With the channels $H_u$ of
  its users stacked to $H$ `[S, n_t]` and the SNR $\rho$ of its Tx node, the precoders are

  $$W_\mathrm{MRT} = H^H, \quad W_\mathrm{ZF} = H^H \left( H H^H \right)^{-1}, \quad
  W_\mathrm{RZF} = H^H \left( H H^H + \frac{S}{\rho} I \right)^{-1}$$

  - Each column of $W$ is scaled to unit norm and gets the power $\rho/S$ (with MRT and RZF, a zero column from an Rx
    antenna with a zero channel gets none). User $u$ decodes its streams $W_u$ jointly, with the streams $W_{\bar u}$
    of the other users as interference:

    $$C_u = \log_2 \operatorname{det} \left( I + \frac{\rho}{S} \left( R_u + \frac{\rho}{S} H_u W_{\bar u}
    W_{\bar u}^H H_u^H \right)^{-1} H_u W_u W_u^H H_u^H \right)$$

  - ZF needs $S \le n_t$ and linearly independent rows of $H$ (with the rows scaled to unit norm, the smallest
    eigenvalue of $H H^H$ above $10^{-12} S$); otherwise the slices of the group are NaN at that carrier, also where
    an Rx antenna has a zero channel. RZF is NaN where nearly parallel channels at an SNR above about 90 dB, with the
    array gain, make the matrix it inverts too ill-conditioned
  - RZF also suppresses the interference between the streams of one Rx node, which decodes them jointly anyway; with
    several Rx antennas per node, MRT can therefore give more at a low SNR
  - An Rx node whose serving channel is zero at a carrier is left out there and gets the rate 0

- **Non-finite values** in the channels are not checked; they give NaN in every rate that depends on them: in the
  multi-user modes usually in all slices of the group, with `"steered"` also in those of the Rx nodes that its Tx node
  interferes
- **Precision:** computed in double precision; [[freq_response]] computes the frequency responses of `chan` in single
  precision

## See also:
- [[freq_response]] (frequency response)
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
                                              double noise_figure_dB)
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

    arma::cube rate(n_carrier, n_snap, n_slice, arma::fill::zeros);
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
            qd_cap_block(pl, h, n_k, amp, rate, b * n_blk, i_snap);
        }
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
                                              double noise_figure_dB)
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

    arma::cube rate(n_carrier, n_snap, n_slice, arma::fill::zeros);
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
            qd_cap_block(pl, hb, std::min(n_blk, n_carrier - k0), amp, rate, k0, i_snap);
        }
    }
    return arma::conv_to<arma::Cube<dtype>>::from(rate);
}

template arma::Cube<float> quadriga_lib::calc_capacity(const std::vector<channel<float>> &chan, const double_list &pilot_grid,
                                                       double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                       const double_list &snr_dB, const double_list &tx_power_dBm,
                                                       double noise_figure_dB);

template arma::Cube<double> quadriga_lib::calc_capacity(const std::vector<channel<double>> &chan, const double_list &pilot_grid,
                                                        double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                        const double_list &snr_dB, const double_list &tx_power_dBm,
                                                        double noise_figure_dB);

template arma::Cube<float> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<float>>>> &hmat,
                                                       double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                       const double_list &snr_dB, const double_list &tx_power_dBm,
                                                       double noise_figure_dB);

template arma::Cube<double> quadriga_lib::calc_capacity(const std::vector<std::vector<arma::Cube<std::complex<double>>>> &hmat,
                                                        double bandwidth, const flag_list &flags, const arma::umat &chan_ind,
                                                        const double_list &snr_dB, const double_list &tx_power_dBm,
                                                        double noise_figure_dB);
