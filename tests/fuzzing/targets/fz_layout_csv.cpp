// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Layout CSV files: layout_csv_read with the fuzz input as the Tx file, as the Rx file and as both, alone and together
// with a valid file of the other side (so that the pairing, the shared antenna list and the band rules of two files are
// reached), without and with a given frequency list. A layout that reads must be valid; it is written (compact and with
// every cell) and read again, and the members that the files hold must come back within the digits of the files, the
// antenna cells as the writer rewrites them.
// The antennas are not evaluated: arbitrary panel sizes would make single runs slow or exhaust the memory. Every node of a
// layout that reads is also sampled with sample_track, with a fixed list of times and without times (offsets, sizes and the
// row times of tracks of any shape), and UTs are dropped into the cells of its Tx side with drop_terminals (sites, sectors,
// wrap vectors and scenarios of any shape); the result must be valid.

#include "fuzz_target.hpp"
#include "quadriga_layout.hpp"
#include "../../catch2_tests/qd_test_layout.hpp" // qd_layout_diff: the members that the files hold
#include "../../catch2_tests/qd_test_flags.hpp"
#include "qd_helpers_layout.hpp"                  // the column table and the antenna lines

#include <cstdlib>
#include <string>

static const char *valid_tx = "name,sector,x,y,z,heading,tilt,center_freq,antenna,panel,seed,layout_seed,wrap,d_clutter\n"
                              "BS1,0,0,0,25,30,10,3.5e9,3gpp,\"4,4,1,2\",5,7,\"100,0;0,200\",3\n"
                              "BS1,0,,,,,,28e9,3gpp,\"8,8,1,4\"\n"
                              "BS1,1,,,,150\n"
                              "BS2,0,500,0,25,90,0,3.5e9,dipole\n"
                              "BS2,,,,,,,28e9\n";
static const char *valid_rx = "name,x,y,z,heading,speed,direction_az,scenario,antenna,pairing\n"
                              "UT1,10,20,1.5,45,0.8,120,UMa,omni,\"BS1,BS2\"\n"
                              "UT2,0,0,1.5,0,,,,,BS2\n"
                              "UT2,1,0,1.5,90,,,UMa_NLOS\n";

void fuzz_seeds(const fz::seeds &s)
{
    s.text("valid_tx.csv", valid_tx);
    s.text("valid_rx.csv", valid_rx);
    s.text("pairing.csv", "name,x,y,z,pairing,relative,seed\n\"a,b\",0,0,0,,,9007199254740993\nU,1,1,1,\"a,b\",1,\nV,0,0,0,,,\n");
    s.text("qdant.csv", "name,x,y,z,antenna,qdant_file,qdant_id\nBS,0,0,25,qdant,../ants.qdant,2\nBS2,1,0,25,qdant,ants.qdant,\n");
    s.text("time.csv", "name,x,y,z,time,indoor,d2d_in,floor,relative,scenpar.DS_VS\nA,0,0,0,0,1,12,2,1,0.2\nA,1,0,0,2.5,0,NaN,1,,\nB,5,5,5,,,,,,\n");
    s.text("small.csv", "name,x,y,z,speed,d2d_in,d_clutter,scenpar.DS_VS\nA,0,0,0,0.1000000049,1.23456789e-6,1.23456789e-6,0.2000000049\nA,1,0,0,0.1000000149\nB,1,0,0,,,,1.23456789e-7\nC,2,0,0,,,,Inf\n");
    s.text("antenna_digits.csv", "name,x,y,z,antenna,element\nB,0,0,25,3gpp,\"65.00000000001,65,30,30,8\"\n");
    s.text("antenna_cells.csv", "name,x,y,z,antenna,element,steer\nB,0,0,25,3gpp,\"65.0,65,30,30,8.00000000001\",\"6,0;1.00000000001,2\"\n");
    s.text("antenna_merge.csv", "name,x,y,z,antenna,spacing\nB,0,0,25,3gpp,\"0.5,0.5,2,2.5\"\nC,9,0,25,3gpp,\"0.50000000001,0.5,2,2.5\"\n");
    s.text("misc.csv", "\xEF\xBB\xBFname,sector,x,y,z,foo\r\n# c\r\n\"A, \"\"1\"\"\",0,1,2,3,x\r\n\"A, \"\"1\"\"\",1,,,,\r\nB,0,1,1,1\r\n");
}

static void sample_all(const quadriga_lib::layout_nodes &N)
{
    const arma::vec times = {-1.0, 0.0, 0.5, 2.0, 1.0e3};
    for (arma::uword i = 0; i < N.n_node(); ++i)
        for (const arma::vec &t : {arma::vec(), times})
        {
            arma::mat pos, ori;
            arma::uvec row;
            bool ok = false;
            fz::clean([&]
                      {
                quadriga_lib::sample_track(N, i, t, pos, ori, &row);
                ok = true; });
            if (!ok)
                continue; // A track without time and speed cannot be sampled at times
            const arma::uword n = t.is_empty() ? N.n_row(i) : t.n_elem;
            if (pos.n_cols != n || ori.n_cols != n || row.n_elem != n || pos.n_rows != 3 || ori.n_rows != 3)
                std::abort(); // Wrong output size
            for (arma::uword k = 0; k < n; ++k)
                if (row[k] < N.offset[i] || row[k] >= N.offset[i] + N.n_row(i))
                    std::abort(); // The row is not a row of the node
        }
}

// Drops two UTs per cell and three in total into the bounds around the Tx sites (up to 50 nodes)
static void drop_all(const quadriga_lib::layout &L)
{
    if (L.tx.n_node() == 0 || L.tx.n_node() > 50)
        return;
    const arma::mat xy = L.tx.pos.rows(0, 1);
    const arma::vec bounds = {xy.row(0).min() - 50.0, xy.row(0).max() + 50.0, xy.row(1).min() - 50.0, xy.row(1).max() + 50.0};
    for (bool per_cell : {true, false})
    {
        quadriga_lib::layout M = L;
        bool ok = false;
        fz::clean([&]
                  {
            quadriga_lib::drop_terminals(M, per_cell ? 2 : 3, bounds, {}, {}, {}, qdt_flags({{"global", !per_cell}}), {}, 1);
            ok = true; });
        if (!ok)
            continue; // E.g. no room in a cell, or wrap vectors that are not valid
        if (M.rx.n_node() != (per_cell ? 2 * L.tx.n_node() : 3) || !M.is_valid().empty())
            std::abort(); // Wrong number of UTs, or a layout that is not valid
    }
}

// An antenna line as the writer rewrites it: in the cells of number, list and matrix columns, each number that changes
// when written in single precision is written so; text, integer and flag cells stay exact. This mirrors
// set_antenna_cells and qd_fmt_text in src/layout_csv.cpp; it is a copy because these are internal to that file, and so
// that a fault in the writer's rewrite does not also change the expected text
static std::string fmt_line(const std::string &line, const std::vector<std::string> &cols)
{
    using namespace qd_layout;
    antenna_cells a = parse_antenna_line(line, cols);
    for (int k = 0; k < n_antenna_col; ++k)
    {
        const col_kind kind = column_of(c_center_freq + k).kind;
        if (kind != col_kind::number && kind != col_kind::list && kind != col_kind::matrix)
            continue;
        const std::string cell = a[(size_t)k];
        std::string &out = a[(size_t)k];
        out.clear();
        for (size_t pos = 0;;)
        {
            const size_t end = std::min(cell.find_first_of(",;", pos), cell.size());
            const std::string t = cell.substr(pos, end - pos);
            double v = 0.0, w = 0.0;
            const std::string f = qd_csv::parse_number(t, v) == qd_csv::number_status::ok ? qd_num::format(v) : t;
            out += f != t && qd_csv::parse_number(f, w) == qd_csv::number_status::ok && w != v ? f : t;
            if (end == cell.size())
                break;
            out += cell[end];
            pos = end + 1;
        }
    }
    return join_antenna_line(a, cols);
}

// The antennas of the read-back M against the layout L that was written: each node's antenna through its description,
// the lines of L after the rewrite of the writer (descriptions that the rewrite makes equal are one entry of M)
static bool same_antennas(const quadriga_lib::layout &L, const quadriga_lib::layout &M)
{
    if (L.antenna_cols != M.antenna_cols)
        return false;
    for (bool tx : {true, false})
    {
        const arma::u32_vec &a = tx ? L.tx.i_antenna : L.rx.i_antenna, &b = tx ? M.tx.i_antenna : M.rx.i_antenna;
        if (a.n_elem != b.n_elem)
            return false;
        for (arma::uword i = 0; i < a.n_elem; ++i)
        {
            if ((a[i] == 0) != (b[i] == 0))
                return false;
            if (a[i] == 0)
                continue;
            std::vector<std::string> lines = L.antenna_args.at(a[i] - 1);
            for (std::string &line : lines)
                line = line.empty() ? line : fmt_line(line, L.antenna_cols);
            if (lines != M.antenna_args.at(b[i] - 1))
                return false;
        }
    }
    return true;
}

static void check(const std::string &fn_tx, const std::string &fn_rx, const arma::vec &freq)
{
    quadriga_lib::layout L;
    bool read = false;
    fz::clean([&]
              {
        std::vector<std::string> extra_tx, extra_rx;
        L = quadriga_lib::layout_csv_read(fn_tx, fn_rx, "", freq, "noeval", &extra_tx, &extra_rx);
        read = true; });
    if (!read)
        return;
    if (!L.is_valid().empty())
        std::abort(); // The reader returned a layout that is not valid
    sample_all(L.tx);
    sample_all(L.rx);
    drop_all(L);

    const std::string tx = fz::work_dir().string() + "/out_tx.csv", rx = fz::work_dir().string() + "/out_rx.csv";
    for (bool compact : {true, false})
    {
        bool written = false;
        fz::clean([&]
                  {
            quadriga_lib::layout_csv_write(L, tx, rx, "", qdt_flags({{"full", !compact}}));
            written = true; });
        if (!written)
            continue; // Some layouts that read cannot be written (e.g. a scenario that returns to none)
        quadriga_lib::layout M;
        try
        {
            M = quadriga_lib::layout_csv_read(tx, rx, "", {}, "noeval");
        }
        catch (const std::exception &)
        {
            std::abort(); // A written layout must read
        }
        // Everything the files hold must come back in single precision (docs_builder/content/formats/layout_csv.md,
        // section Writing): every value, angle, position and time within a relative 2^-23 (one float unit in the last
        // place: the nearest float, then the shortest text in its rounding interval), here with a margin of 1e-6 of it for reading the number and converting degree to radian (a few
        // 1e-16), and an absolute floor of half the subnormal float spacing. The antennas are compared by same_antennas,
        // the other members exactly
        quadriga_lib::layout X = L;
        X.antenna_args = M.antenna_args, X.tx.i_antenna = M.tx.i_antenna, X.rx.i_antenna = M.rx.i_antenna;
        if (!same_antennas(L, M) || !qd_layout_diff(X, M, 0x1p-23 * (1.0 + 1.0e-6), 0.0, 0.0, true).empty())
            std::abort();
    }
}

void fuzz_one(const uint8_t *data, size_t size)
{
    const std::string fuzz = fz::write_file("fuzz.csv", data, size), fuzz2 = fz::write_file("fuzz2.csv", data, size);
    const std::string ok_tx = fz::write_file("ok_tx.csv", std::string(valid_tx)), ok_rx = fz::write_file("ok_rx.csv", std::string(valid_rx));
    const arma::vec freq = {3.5e9, 28e9};

    check(fuzz, "", {});
    check("", fuzz, {});
    check(fuzz, ok_rx, {});
    check(ok_tx, fuzz, {});
    check(fuzz, fuzz2, {});
    check(fuzz, ok_rx, freq);
    check(ok_tx, fuzz, freq);
}
