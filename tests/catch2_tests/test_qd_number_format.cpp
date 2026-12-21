// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// The private number text unit qd_number_format.hpp: the shortest text that reads back as the same float (doubles
// rounded to the nearest float), fixed or engineering notation, integers, fixed decimals, short message values, and
// the decimal text to binary conversion, all in the range of a float.
// Oracles: std::to_chars (test only, not usable in the library) gives the shortest float digits; strtof / strtod of the
// C library the correctly rounded values (the conversion of the library may be one unit in the last place off for
// texts it did not write); hand-written texts for the notation.

#include <catch2/catch_test_macros.hpp>
#include "qd_number_format.hpp"

#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
template <typename T>
std::string num(T v) { return qd_num::format(v); }

template <typename T, typename B>
B bits_of(T v)
{
    B b;
    std::memcpy(&b, &v, sizeof(T));
    return b;
}

// Distance in units of the last place between two finite values of the same sign
template <typename T, typename B>
B ulps(T a, T b)
{
    const B x = bits_of<T, B>(std::fabs(a)), y = bits_of<T, B>(std::fabs(b));
    return x > y ? x - y : y - x;
}

// Significant digits and decimal exponent of a number text in fixed or exponent notation: "0.0125" and "12.5e-3"
// both give {"125", -2}
std::pair<std::string, int> digits_of(const std::string &t)
{
    const size_t e = t.find('e');
    const std::string m = t.substr(0, e);
    int point = (int)m.size(), exp = e == std::string::npos ? 0 : std::stoi(t.substr(e + 1));
    std::string d;
    for (size_t i = 0; i < m.size(); ++i)
        if (m[i] == '.')
            point = (int)d.size();
        else if (m[i] >= '0' && m[i] <= '9')
            d += m[i];
    if (m.find('.') == std::string::npos)
        point = (int)d.size();
    while (d.size() > 1 && d.front() == '0')
        d.erase(0, 1), --point;
    while (d.size() > 1 && d.back() == '0')
        d.pop_back();
    return {d, point + exp - 1};
}
} // namespace

TEST_CASE("qd_num - Text of floats and doubles")
{
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    CHECK(num(0.1) == "0.1");
    CHECK(num(-2.5) == "-2.5");
    CHECK(num(100.0) == "100");
    CHECK(num(1000.0) == "1e3"); // engineering notation when shorter, fixed on a tie
    CHECK(num(25000.0) == "25e3");
    CHECK(num(100000.0) == "100e3");
    CHECK(num(123456.0) == "123456");
    CHECK(num(3.5e9) == "3.5e9");
    CHECK(num(28e9) == "28e9");
    CHECK(num(1e15) == "1e15");
    CHECK(num(0.01) == "0.01");
    CHECK(num(0.001) == "1e-3");
    CHECK(num(0.0001) == "0.0001"); // 6 characters either way
    CHECK(num(1e-5) == "10e-6");
    CHECK(num(0.00025) == "250e-6");
    CHECK(num(0.0125) == "0.0125");
    CHECK(num(-1.5e-7) == "-150e-9");
    CHECK(num(0.65131) == "0.65131");
    CHECK(num(9.82e-6) == "9.82e-6");
    CHECK(num(-179.875) == "-179.875");
    CHECK(num(0.0) == "0");
    CHECK(num(-0.0) == "0");
    CHECK(num(nan) == "NaN");
    CHECK(num(-nan) == "NaN");
    CHECK(num(inf) == "Inf");
    CHECK(num(-inf) == "-Inf");

    // A double is written as the nearest float
    CHECK(num(1.0 / 3.0) == "0.33333334");
    CHECK(num(0.1 + 0.2) == "0.3");
    CHECK(num(299792458.0) == "299792450"); // the nearest float is 299792448
    CHECK(num(3.4028235e38) == "340.28235e36");
    CHECK(num(1e-40) == "100e-42"); // a subnormal float

    // Floats
    CHECK(num(0.1f) == "0.1");
    CHECK(num(-2.5e-7f) == "-250e-9");
    CHECK(num(16777216.0f) == "16777216");
    CHECK(num(9e9f) == "9e9");
    CHECK(num(134669000.0f) == "134669000"); // a tie of two floats, 9 characters either way
    CHECK(num(1.0f / 3.0f) == "0.33333334");
    CHECK(num(1e-45f) == "1e-45");
    CHECK(num(std::numeric_limits<float>::max()) == "340.28235e36");
    CHECK(num(-0.0f) == "0");
    CHECK(num(std::nanf("")) == "NaN");
    CHECK(num(-std::numeric_limits<float>::infinity()) == "-Inf");

    // Beyond the range of a float
    for (double v : {1e39, -1e39, 1e-46, -1e-50, 5e-324, std::numeric_limits<double>::max()})
        CHECK_THROWS_AS(num(v), std::invalid_argument);

    std::string s = "x=";
    qd_num::append(s, 0.5), s += ',', qd_num::append(s, 0.25f);
    CHECK(s == "x=0.5,0.25");
}

TEST_CASE("qd_num - Shortest text and read-back")
{
    // A float: the digits of std::to_chars, read back as the same float. A double: the text of the nearest float, read
    // back within one unit in the last place of a float.
    auto check_float = [](float v)
    {
        const std::string t = num(v);
        float w = 0.0f;
        REQUIRE(qd_num::parse(t, w));
        if (v == 0.0f)
            REQUIRE((w == 0.0f && !std::signbit(w)));
        else
            REQUIRE(bits_of<float, std::uint32_t>(w) == bits_of<float, std::uint32_t>(v));
        char buf[64];
        const auto r = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
        INFO(t << " / " << std::string(buf, r.ptr));
        REQUIRE(digits_of(t) == digits_of(std::string(buf, r.ptr)));
    };
    auto check_double = [](double v)
    {
        const std::string t = num(v);
        REQUIRE(t == num((float)v));
        double w = 0.0;
        REQUIRE(qd_num::parse(t, w));
        INFO(t);
        REQUIRE(std::fabs(w - v) <= std::max(std::ldexp(std::fabs(v), -23), std::ldexp(1.0, -149)));
    };

    std::mt19937_64 rng(131);
    for (int i = 0; i < 300000; ++i) // random bit patterns of floats, and doubles in the range of a float
    {
        const std::uint32_t bf = (std::uint32_t)rng();
        float f;
        std::memcpy(&f, &bf, sizeof(f));
        if (std::isfinite(f) && f != 0.0f)
            check_float(f);
        const double d = std::ldexp((rng() % 2 ? -1.0 : 1.0) * (1.0 + (double)(rng() >> 12) * 0x1p-52), (int)(rng() % 252) - 125);
        check_double(d);
    }
    for (int i = 0; i < 100000; ++i) // typed decimals, also the large integers that are ties between two floats
    {
        long long m = 1;
        for (int n = (int)(rng() % 7); n > 0; --n)
            m *= 10;
        const long long mant = m + (long long)(rng() % (std::uint64_t)(9 * m));
        const double v = std::strtod((std::to_string(mant) + "e" + std::to_string((int)(rng() % 22) - 9)).c_str(), nullptr);
        check_double(v), check_float((float)v);
    }
    for (int j = -149; j <= 127; ++j) // powers of two and small multiples (dyadic values: Ryu's trailing-zero paths)
        for (int k = 1; k <= 15; k += 2)
            if (std::isfinite(std::ldexp((float)k, j)))
                check_float(std::ldexp((float)k, j));
    for (int k = -45; k <= 38; ++k)
    {
        const float p = std::strtof(("1e" + std::to_string(k)).c_str(), nullptr);
        check_float(p), check_float(std::nextafter(p, 0.0f)), check_float(std::nextafter(p, 1e38f));
        if (k >= -37)
            CHECK(digits_of(num(p)) == std::pair<std::string, int>("1", k));
    }
    for (float v : {1e-45f, 1.1754942e-38f, 1.17549435e-38f, 3.4028235e38f})
        check_float(v);
}

TEST_CASE("qd_num - Integers, fixed decimals and rounding")
{
    std::string s;
    qd_num::append_int(s, 0), s += ' ', qd_num::append_int(s, -1), s += ' ', qd_num::append_int(s, 1198ULL), s += ' ';
    qd_num::append_int(s, std::numeric_limits<long long>::min()), s += ' ';
    qd_num::append_int(s, std::numeric_limits<unsigned long long>::max()), s += ' ', qd_num::append_int(s, (unsigned)42);
    CHECK(s == "0 -1 1198 -9223372036854775808 18446744073709551615 42");
    s.clear(), qd_num::append_int(s, 7, 2), s += ' ', qd_num::append_int(s, 1234, 2), s += ' ', qd_num::append_int(s, -5, 3);
    CHECK(s == "07 1234 -005");

    auto fixed = [](double v, int decimals, bool trim)
    {
        std::string t;
        qd_num::append_fixed(t, v, decimals, trim);
        return t;
    };
    CHECK(fixed(0.25, 6, false) == "0.250000");
    CHECK(fixed(0.25, 6, true) == "0.25");
    CHECK(fixed(-87.5, 3, true) == "-87.5");
    CHECK(fixed(2.5, 0, true) == "2"); // ties to even
    CHECK(fixed(3.5, 0, true) == "4");
    CHECK(fixed(1.0005, 3, true) == "1");   // 1.0005 is 1.000499999... as a double
    CHECK(fixed(0.025, 2, true) == "0.03"); // the product is the double 2.5, the exact value is above
    CHECK(fixed(0.35, 1, true) == "0.3");   // the product is the double 3.5, the exact value is below
    CHECK(fixed(0.125, 2, false) == "0.12");
    CHECK(fixed(1234.5, 0, false) == "1234");
    CHECK(fixed(-1e-7, 6, true) == "0");
    CHECK(fixed(0.0, 6, false) == "0.000000");
    CHECK(fixed(std::numeric_limits<double>::quiet_NaN(), 3, true) == "NaN");
    CHECK(fixed(-std::numeric_limits<double>::infinity(), 3, true) == "-Inf");
    CHECK(fixed(1e20, 3, true) == "100e18"); // beyond 4e15 after scaling: the shortest text
    std::string t;
    CHECK(!qd_num::append_fixed(t, -1e-9, 6, true));
    CHECK(qd_num::append_fixed(t, 1e-6, 6, true));
    CHECK(t == "00.000001");

    CHECK(num(qd_num::round_digits(1.0 / 3.0, 6)) == "0.333333");
    CHECK(num(qd_num::round_digits(35.799967306886565, 6)) == "35.8");
    CHECK(num(qd_num::round_digits(28e9 + 1.5, 6)) == "28e9");
    CHECK(num(qd_num::round_digits(999999.6, 6)) == "1e6");
    CHECK(num(qd_num::round_digits(-0.0456, 2)) == "-0.046");
    CHECK(std::isnan(qd_num::round_digits(std::numeric_limits<double>::quiet_NaN(), 6)));

    // Messages never throw: values beyond the range of a float are written with their decimal exponent
    CHECK(qd_num::format_message(35.799967306886565, 6) == "35.8");
    CHECK(qd_num::format_message(0.1) == "0.1");
    CHECK(qd_num::format_message(-1e-60) == "-1e-60");
    CHECK(qd_num::format_message(2.5e300) == "2.5e300");
    CHECK(qd_num::format_message(1.23456789e-320, 3) == "1.23e-320");
    CHECK(qd_num::format_message(std::numeric_limits<double>::infinity()) == "Inf");
    double big = 1e39;
    CHECK_THROWS_AS(qd_num::check_range(&big, 1, "x"), std::invalid_argument);
    float bigf = 3e38f;
    CHECK_NOTHROW(qd_num::check_range(&bigf, 1, "x"));

    // append_fixed against the C library (C locale of the test program): "%.*f" rounds the exact binary value
    std::mt19937_64 rng(4711);
    std::uniform_real_distribution<double> mant(1.0, 10.0);
    for (int i = 0; i < 20000; ++i)
    {
        const double v = (rng() % 2 ? -1.0 : 1.0) * mant(rng) * std::pow(10.0, (double)((int)(rng() % 15) - 6)); // 1e-6 .. 1e9
        const int d = (int)(rng() % 7);
        char ref[64];
        std::snprintf(ref, sizeof(ref), "%.*f", d, v);
        INFO(v << " " << d << " " << ref);
        if (std::strtod(ref, nullptr) != 0.0) // printf writes "-0.00" where the text of append_fixed has no sign
            CHECK(fixed(v, d, false) == ref);
    }
}

TEST_CASE("qd_num - Decimal text to binary")
{
    // Oracle: strtod and strtof of the C library (correctly rounded), in the C locale of the test program. The library
    // is exact on the fast path (up to 15 digits and exponents to 22 for a double, 7 digits and 10 for a float) and
    // otherwise at most one unit in the last place off
    auto near_d = [](const std::string &t, bool exact)
    {
        double a = 0.0;
        const double b = std::strtod(t.c_str(), nullptr);
        INFO(t);
        REQUIRE(qd_num::parse(t, a));
        if (exact)
            REQUIRE(bits_of<double, std::uint64_t>(a) == bits_of<double, std::uint64_t>(b));
        else
            REQUIRE(ulps<double, std::uint64_t>(a, b) <= 1);
    };
    auto near_f = [](const std::string &t)
    {
        float a = 0.0f;
        const float b = std::strtof(t.c_str(), nullptr);
        INFO(t);
        REQUIRE(qd_num::parse(t, a));
        REQUIRE(ulps<float, std::uint32_t>(a, b) <= 1);
    };
    for (const char *t : {"0.1", "-2.5", "1e22", "123456789012345", "-6.28", "3.5e9", "1e-22", "00012.5000",
                          ".5", "5.", "1E5", "1e+05"})
        near_d(t, true), near_f(t);
    for (const char *t : {"0.30000000000000004", "9007199254740993", "123456789012345678901234567890", "1.17549435e-38", "3.4028235e38", "1.4e-45",
                          "7.1e-46", "1e-45", "7.038531e-26", "2.2250738585072014e-30", "12345678.901234567"})
        near_d(t, false), near_f(t);
    CHECK(bits_of<float, std::uint32_t>([] { float f; qd_num::parse("7.038531e-26", f); return f; }()) == 0x15ae43fdU);

    // Zero, and the range of a float, also for a double
    double d = 1.0;
    float f = 1.0f;
    CHECK((qd_num::parse("0", d) && d == 0.0 && !std::signbit(d)));
    CHECK((qd_num::parse("-0.000", d) && d == 0.0 && std::signbit(d)));
    for (const char *t : {"1e39", "-3.4028236e38", "7e-46", "1e-46", "-1e-50", "1e300", "5e-324", "1e400", "1e-400"})
    {
        INFO(t);
        CHECK(!qd_num::parse(t, d));
        CHECK(!qd_num::parse(t, f));
    }

    std::mt19937_64 rng(1310);
    auto digits = [&rng](int n)
    {
        std::string s;
        for (int k = 0; k < n; ++k)
            s += char('0' + (int)(rng() % 10));
        return s;
    };
    for (int i = 0; i < 200000; ++i) // random texts: 1 to 25 digits, a point anywhere, exponents in the range of a float
    {
        const int n = 1 + (int)(rng() % 25);
        std::string t = digits(n);
        t.insert((size_t)(rng() % (unsigned)(n + 1)), ".");
        t = (rng() % 2 ? "-" : "") + t + "e" + std::to_string((int)(rng() % 60) - 30);
        const float ref = std::strtof(t.c_str(), nullptr);
        if (ref == 0.0f || std::isinf(ref)) // beyond the range of a float: covered above
            continue;
        near_d(t, false), near_f(t);
    }
    for (int i = 0; i < 20000; ++i) // typed decimals with up to 15 digits: exact, as strtod (the fast path)
    {
        const int n = 1 + (int)(rng() % 15);
        std::string t = digits(n);
        t.insert((size_t)(rng() % (unsigned)(n + 1)), ".");
        t += "e" + std::to_string((int)(rng() % 30) - 15);
        const double ref = std::strtod(t.c_str(), nullptr);
        if (ref != 0.0 && std::fabs(ref) < 1e22 && std::fabs(ref) > 1e-22 && !std::isinf((float)ref) && (float)ref != 0.0f)
        {
            const std::string m = t.substr(0, t.find('e')); // fast path: the digits as an integer below 2^53, |q| <= 22
            std::string dg;
            for (char ch : m)
                if (ch != '.')
                    dg += ch;
            const size_t a = dg.find_first_not_of('0');
            const int dexp = std::stoi(t.substr(t.find('e') + 1)) - (int)(m.size() - (m.find('.') + 1));
            if (a != std::string::npos && std::abs(dexp) <= 22)
                near_d(t, true);
        }
    }
    for (int i = 0; i < 100; ++i) // long texts
        near_d("0." + digits(1000) + "e" + std::to_string((int)(rng() % 60) - 30), false), near_f("9" + digits(1200) + "e-1190");
}

TEST_CASE("qd_num - Text does not depend on the C locale")
{
    const std::string old_locale = std::setlocale(LC_NUMERIC, nullptr);
    const char *comma_locale = nullptr;
    for (const char *l : {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR.utf8"})
        if (std::setlocale(LC_NUMERIC, l) != nullptr && std::string(std::localeconv()->decimal_point) == ",")
        {
            comma_locale = l;
            break;
        }
    std::string s;
    qd_num::append(s, 0.5), s += ' ', qd_num::append(s, 2.5e-7f), s += ' ', qd_num::append_fixed(s, 0.25, 6, false);
    s += ' ', qd_num::append_int(s, 1234567);
    double r1 = 0.0;
    float r2 = 0.0f;
    qd_num::parse("-6.28", r1), qd_num::parse("0.1", r2);
    std::setlocale(LC_NUMERIC, old_locale.c_str());
    if (comma_locale == nullptr)
        SKIP("No locale with a decimal comma installed.");
    INFO("locale " << comma_locale);
    CHECK(s == "0.5 250e-9 0.250000 1234567");
    CHECK(r1 == -6.28);
    CHECK(r2 == 0.1f);
}
