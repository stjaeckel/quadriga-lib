// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Number text of the file writers, readers and messages (private, header-only), independent of the C and C++ locale.
// Numbers are written and read in single precision: a float comes back exactly, a double within single precision.
//
// - append / format: the shortest text that reads back as the same float (a double is rounded to the nearest float
//   first), '.' as decimal point; fixed or engineering notation (exponent a multiple of 3), whichever is shorter (fixed
//   on a tie), the exponent without '+' and leading zeros: "0.01", "1e3", "25e3", "3.5e9", "28e9", "250e-6",
//   "123456"; -0 is written as "0"; NaN, Inf and -Inf. A finite value beyond the range of a float (magnitude above
//   3.4e38, or not zero and below 1.4e-45) throws std::invalid_argument; writers call 'check_range' on their inputs
//   first, so that the error names the input and no file is half written.
// - format_message: the same text for messages, optionally rounded to a few significant digits; never throws
// - append_int: plain digits, no grouping, optionally with leading zeros
// - append_fixed: a fixed number of decimals of the double, as "%.*f", optionally without trailing zeros
// - round_digits: a value rounded to a few significant digits
// - parse: the value of a decimal text, false beyond the range of a float
//
// The digits come from Ryu (U. Adams, "Ryu: fast float-to-string conversion", PLDI 2018) for float: exact integer
// arithmetic with 64-bit powers of five, so the text is the shortest, and of the shortest the closest to the value, as
// std::to_chars writes it. std::to_chars and std::from_chars are not used: they need GLIBCXX_3.4.29, which the
// libstdc++ shipped with MATLAB R2024a does not have.

#ifndef qd_number_format_hpp
#define qd_number_format_hpp

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace qd_num
{
namespace detail
{
// Powers of five with 61 significant bits: pow5_inv[q] = floor(2^(bit length of 5^q - 1 + 61) / 5^q) + 1 and pow5[i]
// = 5^i, truncated (exact up to 5^26); made exactly with Python:
//   for q in range(66): p = 5**q; print((1 << (p.bit_length() - 1 + 61)) // p + 1)
//   for i in range(48): p = 5**i; j = p.bit_length() - 61; print(p >> j if j >= 0 else p << -j)
inline constexpr std::uint64_t pow5_inv[66] = {
    2305843009213693953ULL, 1844674407370955162ULL, 1475739525896764130ULL, 1180591620717411304ULL,
    1888946593147858086ULL, 1511157274518286469ULL, 1208925819614629175ULL, 1934281311383406680ULL,
    1547425049106725344ULL, 1237940039285380275ULL, 1980704062856608440ULL, 1584563250285286752ULL,
    1267650600228229402ULL, 2028240960365167043ULL, 1622592768292133634ULL, 1298074214633706908ULL,
    2076918743413931052ULL, 1661534994731144842ULL, 1329227995784915873ULL, 2126764793255865397ULL,
    1701411834604692318ULL, 1361129467683753854ULL, 2177807148294006167ULL, 1742245718635204933ULL,
    1393796574908163947ULL, 2230074519853062315ULL, 1784059615882449852ULL, 1427247692705959882ULL,
    2283596308329535810ULL, 1826877046663628648ULL, 1461501637330902919ULL, 1169201309864722335ULL,
    1870722095783555736ULL, 1496577676626844589ULL, 1197262141301475671ULL, 1915619426082361073ULL,
    1532495540865888859ULL, 1225996432692711087ULL, 1961594292308337739ULL, 1569275433846670191ULL,
    1255420347077336153ULL, 2008672555323737845ULL, 1606938044258990276ULL, 1285550435407192221ULL,
    2056880696651507553ULL, 1645504557321206043ULL, 1316403645856964834ULL, 2106245833371143734ULL,
    1684996666696914988ULL, 1347997333357531990ULL, 2156795733372051184ULL, 1725436586697640947ULL,
    1380349269358112758ULL, 2208558830972980412ULL, 1766847064778384330ULL, 1413477651822707464ULL,
    2261564242916331942ULL, 1809251394333065554ULL, 1447401115466452443ULL, 1157920892373161955ULL,
    1852673427797059127ULL, 1482138742237647302ULL, 1185710993790117842ULL, 1897137590064188546ULL,
    1517710072051350837ULL, 1214168057641080670ULL,
};
inline constexpr std::uint64_t pow5[48] = {
    1152921504606846976ULL, 1441151880758558720ULL, 1801439850948198400ULL, 2251799813685248000ULL,
    1407374883553280000ULL, 1759218604441600000ULL, 2199023255552000000ULL, 1374389534720000000ULL,
    1717986918400000000ULL, 2147483648000000000ULL, 1342177280000000000ULL, 1677721600000000000ULL,
    2097152000000000000ULL, 1310720000000000000ULL, 1638400000000000000ULL, 2048000000000000000ULL,
    1280000000000000000ULL, 1600000000000000000ULL, 2000000000000000000ULL, 1250000000000000000ULL,
    1562500000000000000ULL, 1953125000000000000ULL, 1220703125000000000ULL, 1525878906250000000ULL,
    1907348632812500000ULL, 1192092895507812500ULL, 1490116119384765625ULL, 1862645149230957031ULL,
    1164153218269348144ULL, 1455191522836685180ULL, 1818989403545856475ULL, 2273736754432320594ULL,
    1421085471520200371ULL, 1776356839400250464ULL, 2220446049250313080ULL, 1387778780781445675ULL,
    1734723475976807094ULL, 2168404344971008868ULL, 1355252715606880542ULL, 1694065894508600678ULL,
    2117582368135750847ULL, 1323488980084844279ULL, 1654361225106055349ULL, 2067951531382569187ULL,
    1292469707114105741ULL, 1615587133892632177ULL, 2019483917365790221ULL, 1262177448353618888ULL,
};

inline int pow5bits(int e) { return (int)(((std::uint32_t)e * 1217359U) >> 19) + 1; } // ceil(log2(5^e)), e <= 3528
inline int log10_pow2(int e) { return (int)(((std::uint32_t)e * 78913U) >> 18); }     // floor(log10(2^e)), e <= 1650
inline int log10_pow5(int e) { return (int)(((std::uint32_t)e * 732923U) >> 20); }    // floor(log10(5^e)), e <= 2620

// (m * factor) >> shift for a 32-bit m and a 64-bit factor, 32 <= shift < 96
inline std::uint32_t mul_shift32(std::uint32_t m, std::uint64_t factor, int shift)
{
    const std::uint64_t lo = (std::uint64_t)m * (std::uint32_t)factor;
    const std::uint64_t hi = (std::uint64_t)m * (std::uint32_t)(factor >> 32);
    return (std::uint32_t)(((lo >> 32) + hi) >> (shift - 32));
}

inline bool multiple_of_pow5(std::uint32_t v, int p) // v > 0
{
    int n = 0;
    while (v % 5 == 0)
        v /= 5, ++n;
    return n >= p;
}

inline bool multiple_of_pow2(std::uint32_t v, int p) { return (v & ((1U << p) - 1)) == 0; } // p < 32

// Shortest digits of a finite positive float by Ryu (function f2d): 'output' * 10^exp10 is the decimal with the fewest
// digits in the rounding interval of the float (its bounds included for an even significand, as round-half-even
// readers do), the closest to the value among those
inline void ryu(float value, std::uint32_t &output, int &exp10)
{
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t mant = bits & 0x7FFFFFU;
    const int E = (int)(bits >> 23);
    const int e2 = (E == 0 ? 1 : E) - 127 - 23 - 2;
    const std::uint32_t m2 = E == 0 ? mant : (mant | 0x800000U);
    const bool accept_bounds = (m2 & 1) == 0;
    const std::uint32_t mm_shift = (mant != 0 || E <= 1) ? 1 : 0; // 0: the lower neighbour is closer
    const std::uint32_t mv = 4 * m2, mp = 4 * m2 + 2, mm = 4 * m2 - 1 - mm_shift;

    std::uint32_t vr, vp, vm;
    int e10;
    bool vm_trailing_zeros = false, vr_trailing_zeros = false;
    unsigned last_removed = 0;
    if (e2 >= 0)
    {
        const int q = log10_pow2(e2);
        e10 = q;
        const int i = -e2 + q + 61 + pow5bits(q) - 1;
        vr = mul_shift32(mv, pow5_inv[q], i), vp = mul_shift32(mp, pow5_inv[q], i), vm = mul_shift32(mm, pow5_inv[q], i);
        if (q != 0 && (vp - 1) / 10 <= vm / 10) // one removed digit is needed even if no digit is removed below
            last_removed = mul_shift32(mv, pow5_inv[q - 1], -e2 + q - 1 + 61 + pow5bits(q - 1) - 1) % 10;
        if (q <= 9) // only one of mp, mv and mm can be a multiple of 5
        {
            if (mv % 5 == 0)
                vr_trailing_zeros = multiple_of_pow5(mv, q);
            else if (accept_bounds)
                vm_trailing_zeros = multiple_of_pow5(mm, q);
            else
                vp -= multiple_of_pow5(mp, q) ? 1 : 0;
        }
    }
    else
    {
        const int q = log10_pow5(-e2);
        e10 = q + e2;
        const int i = -e2 - q, j = q - (pow5bits(i) - 61);
        vr = mul_shift32(mv, pow5[i], j), vp = mul_shift32(mp, pow5[i], j), vm = mul_shift32(mm, pow5[i], j);
        if (q != 0 && (vp - 1) / 10 <= vm / 10)
            last_removed = mul_shift32(mv, pow5[i + 1], q - 1 - (pow5bits(i + 1) - 61)) % 10;
        if (q <= 1) // mv has at least two trailing zero bits, mp one, mm one if mm_shift
        {
            vr_trailing_zeros = true;
            if (accept_bounds)
                vm_trailing_zeros = mm_shift == 1;
            else
                --vp;
        }
        else if (q < 31)
            vr_trailing_zeros = multiple_of_pow2(mv, q - 1);
    }

    // Remove digits while the interval still holds a shorter decimal
    int removed = 0;
    if (vm_trailing_zeros || vr_trailing_zeros) // rare: exact ties and bounds need the removed digits
    {
        while (vp / 10 > vm / 10)
        {
            vm_trailing_zeros &= vm % 10 == 0;
            vr_trailing_zeros &= last_removed == 0;
            last_removed = vr % 10;
            vr /= 10, vp /= 10, vm /= 10, ++removed;
        }
        if (vm_trailing_zeros)
            while (vm % 10 == 0)
            {
                vr_trailing_zeros &= last_removed == 0;
                last_removed = vr % 10;
                vr /= 10, vp /= 10, vm /= 10, ++removed;
            }
        if (vr_trailing_zeros && last_removed == 5 && vr % 2 == 0)
            last_removed = 4; // the exact value ends in 5000...: round to even
        output = vr + (((vr == vm && (!accept_bounds || !vm_trailing_zeros)) || last_removed >= 5) ? 1 : 0);
    }
    else
    {
        while (vp / 10 > vm / 10)
        {
            last_removed = vr % 10;
            vr /= 10, vp /= 10, vm /= 10, ++removed;
        }
        output = vr + ((vr == vm || last_removed >= 5) ? 1 : 0);
    }
    exp10 = e10 + removed;
}

// Shortest digits of a finite positive float: value ~ digits * 10^dexp, no trailing zeros; 'buf' holds 12 characters
inline void shortest(float value, char *buf, int &len, int &dexp)
{
    std::uint32_t out = 0;
    ryu(value, out, dexp);
    while (out % 10 == 0)
        out /= 10, ++dexp;
    char tmp[12];
    int n = 0;
    for (; out != 0; out /= 10)
        tmp[n++] = char('0' + (int)(out % 10));
    for (len = 0; len < n; ++len)
        buf[len] = tmp[n - 1 - len];
}

// Digits d[0..n) times 10^dexp in fixed or engineering notation (exponent a multiple of 3, 1 to 3 digits before the
// point), whichever is shorter (fixed on a tie)
inline void append_digits(std::string &s, const char *d, int n, int dexp)
{
    const int E = n + dexp - 1;                         // decimal exponent of the first digit
    const int k = E - ((E % 3) + 3) % 3, ak = k < 0 ? -k : k; // E rounded down to a multiple of 3
    const int m_int = E - k + 1;                        // digits before the point in engineering notation
    const int len_fix = dexp >= 0 ? n + dexp : (n + dexp > 0 ? n + 1 : n + 2 - (n + dexp));
    const int len_eng = (n <= m_int ? m_int : n + 1) + 1 + (k < 0 ? 1 : 0) + (ak >= 100 ? 3 : (ak >= 10 ? 2 : 1));
    if (len_fix <= len_eng)
    {
        if (dexp >= 0)
            s.append(d, (size_t)n), s.append((size_t)dexp, '0');
        else if (n + dexp > 0)
            s.append(d, (size_t)(n + dexp)), s += '.', s.append(d + n + dexp, (size_t)(-dexp));
        else
            s += "0.", s.append((size_t)(-(n + dexp)), '0'), s.append(d, (size_t)n);
        return;
    }
    if (n <= m_int)
        s.append(d, (size_t)n), s.append((size_t)(m_int - n), '0');
    else
        s.append(d, (size_t)m_int), s += '.', s.append(d + m_int, (size_t)(n - m_int));
    s += 'e';
    if (k < 0)
        s += '-';
    if (ak >= 100)
        s += char('0' + ak / 100);
    if (ak >= 10)
        s += char('0' + ak / 10 % 10);
    s += char('0' + ak % 10);
}

inline void append_real(std::string &s, float v)
{
    if (std::isnan(v))
    {
        s += "NaN";
        return;
    }
    if (v == 0.0f)
    {
        s += '0';
        return;
    }
    if (v < 0.0f)
        s += '-', v = -v;
    if (std::isinf(v))
    {
        s += "Inf";
        return;
    }
    char buf[12];
    int len = 0, dexp = 0;
    shortest(v, buf, len, dexp);
    append_digits(s, buf, len, dexp);
}

// A double as the nearest float; throws for a finite value beyond the range of a float
inline float to_float(double v)
{
    const float f = (float)v;
    if (std::isfinite(v) && v != 0.0 && (std::isinf(f) || f == 0.0f))
        throw std::invalid_argument("A number beyond the range of single precision (magnitude 1.4e-45 to 3.4e38) cannot "
                                    "be written as text.");
    return f;
}

// Powers of ten that are exact in a double (and up to 1e10 in a float)
inline constexpr double pow10_exact[23] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                                           1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// The integer n nearest to v * 10^decimals, ties to even by the exact value; false if 'decimals' is outside -22 to 22
// (10^22 is the largest exact power of ten), v is not finite or |n| would reach 4e15 (where p - nearbyint(p) is exact)
inline bool round_scaled(double v, int decimals, double &n)
{
    if (decimals < -22 || decimals > 22 || !std::isfinite(v))
        return false;
    const double s = pow10_exact[decimals < 0 ? -decimals : decimals];
    double p, e; // p is the rounded v * 10^decimals; e has the sign of the exact value minus p
    if (decimals >= 0)
        p = v * s, e = std::fma(v, s, -p);
    else
        p = v / s, e = std::fma(-p, s, v);
    if (!(std::fabs(p) < 4.0e15))
        return false;
    n = std::nearbyint(p);
    if (p - n == 0.5 && e > 0.0)
        n += 1.0;
    else if (p - n == -0.5 && e < 0.0)
        n -= 1.0;
    return true;
}

// The double nearest to v rounded to 'decimals' decimals (negative: to tens, hundreds, ...), ties to even; v itself
// where the rounding is out of range (see round_scaled)
inline double round_decimals(double v, int decimals)
{
    double n = 0.0;
    if (!round_scaled(v, decimals, n))
        return v;
    const double s = pow10_exact[decimals < 0 ? -decimals : decimals];
    return decimals >= 0 ? n / s : n * s;
}

inline int clz64(std::uint64_t x) // x > 0
{
    int n = 0;
    while ((x >> 56) == 0)
        x <<= 8, n += 8;
    while ((x >> 63) == 0)
        x <<= 1, ++n;
    return n;
}

// Full 128-bit product, from four 32-bit products, so that no compiler extension is needed
inline std::uint64_t umul128(std::uint64_t a, std::uint64_t b, std::uint64_t &hi)
{
    const std::uint64_t m32 = 0xFFFFFFFFULL;
    const std::uint64_t a0 = a & m32, a1 = a >> 32, b0 = b & m32, b1 = b >> 32;
    const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const std::uint64_t mid = (p00 >> 32) + (p01 & m32) + (p10 & m32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return (mid << 32) | (p00 & m32);
}

// Value of a decimal text [+-] digits [. digits] [e|E [+-] digits] (the caller checks the grammar) as T; false if it
// is beyond the range of a float (also for a double)
// - Up to 19 significant digits w and the decimal exponent q: value = w * 10^q
// - Exact fast path (W. D. Clinger, PLDI 1990): w and 10^|q| exact in T, one rounded multiplication or division
// - Otherwise w * 5^q from the 61-bit table of the writer, one 64 x 64-bit product, rounded on its top 64 bits: a float
//   text written by 'append' reads back as the same float; another text can be one unit in the last place off
template <typename T>
inline bool parse_decimal(std::string_view s, T &v)
{
    constexpr int mbits = std::numeric_limits<T>::digits - 1; // 52 or 23
    constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
    using bits_t = typename std::conditional<sizeof(T) == 8, std::uint64_t, std::uint32_t>::type;

    size_t i = 0;
    const bool negative = !s.empty() && s[0] == '-';
    if (!s.empty() && (s[0] == '+' || s[0] == '-'))
        ++i;
    std::uint64_t w = 0;
    int n_digits = 0;
    long long q = 0;
    bool point = false;
    for (; i < s.size() && s[i] != 'e' && s[i] != 'E'; ++i)
    {
        if (s[i] == '.')
        {
            point = true;
            continue;
        }
        const unsigned dgt = (unsigned)(s[i] - '0');
        if (n_digits == 0 && dgt == 0)
            q -= point ? 1 : 0;
        else if (n_digits < 19)
            w = w * 10 + dgt, ++n_digits, q -= point ? 1 : 0;
        else // digits beyond 19 only move the decimal point; they cannot change a float (or a double beyond 1 ulp)
            q += point ? 0 : 1;
    }
    if (i < s.size())
    {
        ++i;
        bool neg = false;
        if (i < s.size() && (s[i] == '+' || s[i] == '-'))
            neg = s[i++] == '-';
        long long x = 0;
        for (; i < s.size(); ++i)
            x = std::min(x * 10 + (s[i] - '0'), 1000000000LL);
        q += neg ? -x : x;
    }
    if (w == 0)
    {
        v = negative ? -T(0) : T(0);
        return true;
    }
    if (n_digits + q >= 40 || n_digits + q <= -46) // at least 1e39, or below 1e-46 (half the smallest float is 7e-46)
        return false;

    T r;
    constexpr int max_exact_pow10 = sizeof(T) == 8 ? 22 : 10;
    if (w <= (1ULL << (mbits + 1)) && q >= -max_exact_pow10 && q <= max_exact_pow10) // inside the float range
    {
        const T p = T(pow10_exact[q >= 0 ? q : -q]);
        r = q >= 0 ? T(w) * p : T(w) / p;
    }
    else
    {
        // hi * 2^E ~ w * 10^q, hi with the top bit set
        const int lz = clz64(w);
        const std::uint64_t wn = w << lz, t = q >= 0 ? pow5[q] : pow5_inv[-q];
        std::uint64_t top = 0;
        const std::uint64_t low = umul128(wn, t, top);
        const int s_top = clz64(top); // 3 or 4
        const std::uint64_t hi = (top << s_top) | (low >> (64 - s_top));
        const int k5 = q >= 0 ? pow5bits((int)q) - 61 : -(pow5bits((int)-q) + 60);
        const int E = 64 - s_top + k5 + (int)q - lz;

        // Significand bits kept: all for normal values, fewer for subnormal ones
        int biased = E + 63 + bias, shift = 64 - (mbits + 1);
        if (biased < 1)
            shift += 1 - biased, biased = 0;
        if (shift > 64) // below half the smallest subnormal value
            return false;
        std::uint64_t mant = shift == 64 ? 0 : hi >> shift;
        const std::uint64_t rem = shift == 64 ? hi : hi & ((1ULL << shift) - 1), half = 1ULL << (shift - 1);
        mant += (rem > half || (rem == half && (mant & 1) != 0)) ? 1 : 0;
        if (biased != 0 && mant == (1ULL << (mbits + 1)))
            mant >>= 1, ++biased;
        if (biased >= 2 * bias + 1)
            return false;
        const bits_t bits = biased == 0 ? (bits_t)mant : (bits_t)(((std::uint64_t)biased << mbits) | (mant & ((1ULL << mbits) - 1)));
        std::memcpy(&r, &bits, sizeof(T));
    }
    const float f = (float)r; // the range of a float, also for a double
    if (std::isinf(f) || f == 0.0f)
        return false;
    v = negative ? -r : r;
    return true;
}
} // namespace detail

// Shortest text that reads back as the same float (see the header comment); a double is rounded to the nearest float
inline void append(std::string &s, float v) { detail::append_real(s, v); }
inline void append(std::string &s, double v) { detail::append_real(s, detail::to_float(v)); }
inline std::string format(float v)
{
    std::string s;
    detail::append_real(s, v);
    return s;
}
inline std::string format(double v)
{
    std::string s;
    detail::append_real(s, detail::to_float(v));
    return s;
}

// An integer as plain digits, with leading zeros to at least 'min_digits' digits (up to 20)
template <typename T>
inline void append_int(std::string &s, T v, int min_digits = 1)
{
    static_assert(std::is_integral<T>::value, "append_int needs an integer type");
    using U = typename std::make_unsigned<T>::type;
    U u = (U)v;
    if constexpr (std::is_signed<T>::value)
        if (v < 0)
            s += '-', u = U(U(0) - u);
    char buf[24];
    int i = 24;
    do
        buf[--i] = char('0' + (int)(u % 10U)), u = U(u / 10U);
    while (u != 0);
    while (24 - i < min_digits && i > 4)
        buf[--i] = '0';
    s.append(buf + i, (size_t)(24 - i));
}

// A value with 'decimals' (0 to 22) decimals, rounded half to even, as "%.*f"; with 'trim_zeros' without trailing
// zeros (and point). A result that rounds to zero is "0" (or "0.000..."), without sign. A value whose scaled
// magnitude reaches 4e15 is written as by 'append'. Returns false if the text is zero
inline bool append_fixed(std::string &s, double v, int decimals, bool trim_zeros = true)
{
    double n = 0.0;
    if (decimals < 0 || !detail::round_scaled(v, decimals, n))
    {
        append(s, v);
        return !(v == 0.0);
    }
    if (n == 0.0)
    {
        s += '0';
        if (!trim_zeros && decimals > 0)
            s += '.', s.append((size_t)decimals, '0');
        return false;
    }
    std::uint64_t m = (std::uint64_t)std::fabs(n);
    char d[24];
    int nd = 0;
    for (; m != 0 || nd <= decimals; m /= 10)
        d[nd++] = char('0' + (int)(m % 10));
    int first = 0; // lowest decimal written
    if (trim_zeros)
        while (first < decimals && d[first] == '0')
            ++first;
    if (n < 0.0)
        s += '-';
    for (int i = nd - 1; i >= decimals; --i)
        s += d[i];
    if (first < decimals)
    {
        s += '.';
        for (int i = decimals - 1; i >= first; --i)
            s += d[i];
    }
    return true;
}

// The double nearest to v rounded to 'digits' significant digits (1 to 9, for messages); v itself if it is not finite,
// zero or beyond the range of a float
inline double round_digits(double v, int digits)
{
    const float f = (float)std::fabs(v);
    if (!std::isfinite(v) || v == 0.0 || std::isinf(f) || f == 0.0f)
        return v;
    char buf[12];
    int len = 0, dexp = 0;
    detail::shortest(f, buf, len, dexp);
    if (len <= digits)
        return v;
    return detail::round_decimals(v, digits - (len + dexp)); // len + dexp - 1 is the decimal exponent
}

// Number text for messages: as 'format', rounded to 'digits' significant digits if digits > 0 (1 to 9); never throws:
// a value beyond the range of a float is written with its decimal exponent ("1e-60")
inline std::string format_message(double v, int digits = 0)
{
    const float f = (float)v;
    if (!std::isfinite(v) || v == 0.0 || (!std::isinf(f) && f != 0.0f))
        return format(digits > 0 ? round_digits(v, digits) : v);
    const int k = (int)std::floor(std::log10(std::fabs(v)));
    double m = v; // v / 10^k in steps, so that no power of ten overflows
    int kk = -k;
    for (; kk > 300; kk -= 300)
        m *= 1e300;
    for (; kk < -300; kk += 300)
        m /= 1e300;
    m *= std::pow(10.0, (double)kk);
    std::string s = format(round_digits(m, digits > 0 ? digits : 7));
    s += 'e';
    append_int(s, k);
    return s;
}

// Throws std::invalid_argument if a finite value of a double input is beyond the range of a float, the precision of
// the files: "Input '<name>' has a value (1e-60) beyond the range of single precision ...". Writers call it on their
// inputs before they open a file; float inputs are always in range
template <typename T>
inline void check_range(const T *v, size_t n, const std::string &name)
{
    if constexpr (std::is_same<T, double>::value)
        for (size_t i = 0; i < n; ++i)
        {
            const double x = v[i];
            const float f = (float)x;
            if (std::isfinite(x) && x != 0.0 && (std::isinf(f) || f == 0.0f))
                throw std::invalid_argument("Input '" + name + "' has a value (" + format_message(x) +
                                            ") beyond the range of single precision (magnitude 1.4e-45 to 3.4e38), "
                                            "which the file cannot hold.");
        }
}

// The number of a decimal text [+-] digits [. digits] [e|E [+-] digits] (the caller checks the grammar), independent
// of the locale: a float text written by 'append' reads back as the same float, other texts within one unit in the
// last place; false if the value is beyond the range of a float (also for a double)
inline bool parse(std::string_view s, double &v) { return detail::parse_decimal(s, v); }
inline bool parse(std::string_view s, float &v) { return detail::parse_decimal(s, v); }
} // namespace qd_num

#endif
