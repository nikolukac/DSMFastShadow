// Sun positions of a time window (moved from main.cpp, unchanged).
#include <cmath>

#include "fastshadow.h"

std::vector<double> window_hours(int day0, int day1, int hour0, int hour1, double tz)
{
    constexpr int kHoursInYear = 365 * 24;
    std::vector<double> hours;
    for (int d = day0; d <= day1; ++d)
        for (int h = hour0; h <= hour1; ++h)
            hours.push_back(std::fmod((d - 1) * 24.0 + h - tz + kHoursInYear, (double)kHoursInYear));
    return hours;
}

// PSA algorithm (Blanco-Muriel et al., Solar Energy 70(5), 431-441, 2001).
std::vector<std::pair<float, float>> sun_positions(double lon, double lat, int year, const std::vector<double>& hours)
{
    const double pi = 3.14159265358979323846, rad = pi / 180.0;
    const long a = (1 - 14) / 12; // Julian day number of 1 January
    const long jdn = (1461 * (year + 4800 + a)) / 4 + (367 * (1 - 2 - 12 * a)) / 12 - (3 * ((year + 4900 + a) / 100)) / 4 + 1 - 32075;
    const double phi = lat * rad;

    std::vector<std::pair<float, float>> sun;
    for (const double h : hours) {
        const double n = jdn - 0.5 + h / 24.0 - 2451545.0; // days since J2000.0
        const double omega = 2.1429 - 0.0010394594 * n;
        const double L = 4.8950630 + 0.017202791698 * n;
        const double g = 6.2400600 + 0.0172019699 * n;
        const double lambda = L + 0.03341607 * sin(g) + 0.00034894 * sin(2 * g) - 0.0001134 - 0.0000203 * sin(omega);
        const double eps = 0.4090928 - 6.2140e-9 * n + 0.0000396 * cos(omega);
        double ra = atan2(cos(eps) * sin(lambda), cos(lambda));
        if (ra < 0) ra += 2 * pi;
        const double dec = asin(sin(eps) * sin(lambda));
        const double gmst = 6.6974243242 + 0.0657098283 * n + std::fmod(h, 24.0);
        const double ha = (gmst * 15 + lon) * rad - ra;
        double zen = acos(cos(phi) * cos(ha) * cos(dec) + sin(dec) * sin(phi));
        double az = atan2(-sin(ha), tan(dec) * cos(phi) - sin(phi) * cos(ha));
        if (az < 0) az += 2 * pi;
        zen += 6371.01 / 149597890.0 * sin(zen); // parallax
        sun.emplace_back((float)(az / rad), (float)(90.0 - zen / rad));
    }
    return sun;
}
