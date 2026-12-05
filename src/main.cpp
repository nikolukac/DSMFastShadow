// FastShadowGPU: annual sunlit fraction of a DSM tile, computed on the GPU with
// the other tiles in the folder as shadow-casting context.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tiffio.h>
#include <zlib.h>

namespace fs = std::filesystem;

// shadow.cu
struct Scene; // the mosaic and its octree on the GPU
Scene* scene_upload(const std::vector<float>& dsm, int gw, int gh);
void scene_free(Scene* s);
std::vector<float> sunlit_fraction(const Scene& scene, int x0, int y0, int tw, int th, float cell,
                                   const std::vector<std::pair<float, float>>& sun, std::vector<float>* hourly);
void gpu_init();
void gpu_done();

[[noreturn]] static void die(const std::string& msg)
{
    fprintf(stderr, "%s\n", msg.c_str());
    exit(1);
}

// ---------------------------------------------------------------- GeoTIFF I/O

// GeoTIFF tags, which libtiff does not know by itself, and GDAL's metadata tag (band names).
enum : uint32_t { kPixelScale = 33550, kTiepoint = 33922, kGeoKeys = 34735, kGeoDoubles = 34736, kGeoAscii = 34737, kGdalMeta = 42112 };

static TIFFExtendProc g_parentExtender = nullptr;

static void geotiff_tags(TIFF* tif)
{
    static const TIFFFieldInfo info[] = {
        { kPixelScale, -1, -1, TIFF_DOUBLE, FIELD_CUSTOM, 1, 1, (char*)"ModelPixelScaleTag" },
        { kTiepoint,   -1, -1, TIFF_DOUBLE, FIELD_CUSTOM, 1, 1, (char*)"ModelTiepointTag" },
        { kGeoKeys,    -1, -1, TIFF_SHORT,  FIELD_CUSTOM, 1, 1, (char*)"GeoKeyDirectoryTag" },
        { kGeoDoubles, -1, -1, TIFF_DOUBLE, FIELD_CUSTOM, 1, 1, (char*)"GeoDoubleParamsTag" },
        { kGeoAscii,   -1, -1, TIFF_ASCII,  FIELD_CUSTOM, 1, 0, (char*)"GeoAsciiParamsTag" },
        { kGdalMeta,   -1, -1, TIFF_ASCII,  FIELD_CUSTOM, 1, 0, (char*)"GDALMetadata" },
    };
    TIFFMergeFieldInfo(tif, info, sizeof(info) / sizeof(info[0]));
    if (g_parentExtender) g_parentExtender(tif);
}

// Single-band float raster with the georeferencing needed to place and write it.
struct Raster {
    uint32_t w = 0, h = 0;
    uint32_t block_h = 0; // rows per strip or tile, when read
    std::vector<float> z;
    std::vector<double> scale, tie, geoDoubles; // tie[3], tie[4]: map x, y of the top-left corner
    std::vector<uint16_t> geoKeys;
    std::string geoAscii;
};

template <class T>
static std::vector<T> get_array(TIFF* tif, uint32_t tag)
{
    uint16_t n = 0;
    T* p = nullptr;
    return TIFFGetField(tif, tag, &n, &p) && p ? std::vector<T>(p, p + n) : std::vector<T>();
}

// Size, block height and georeferencing of a single-band float32 GeoTIFF; read_blocks reads its heights.
static Raster read_header(const fs::path& path)
{
    const std::string name = path.string();
    TIFF* tif = TIFFOpen(name.c_str(), "r");
    if (!tif) die("Cannot open " + name);

    Raster r;
    uint16_t bits = 0, format = 0, bands = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &r.w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &r.h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &format);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &bands);
    if (bits != 32 || format != SAMPLEFORMAT_IEEEFP || bands != 1) die(name + ": expected a single-band float32 GeoTIFF");

    r.scale = get_array<double>(tif, kPixelScale);
    r.tie = get_array<double>(tif, kTiepoint);
    r.geoKeys = get_array<uint16_t>(tif, kGeoKeys);
    r.geoDoubles = get_array<double>(tif, kGeoDoubles);
    char* ascii = nullptr;
    if (TIFFGetField(tif, kGeoAscii, &ascii) && ascii) r.geoAscii = ascii;
    if (r.scale.size() < 2 || r.tie.size() < 6) die(name + ": missing GeoTIFF pixel scale or tiepoint");

    if (TIFFIsTiled(tif)) TIFFGetField(tif, TIFFTAG_TILELENGTH, &r.block_h);
    else TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &r.block_h);
    r.block_h = std::max(1u, std::min(r.block_h, r.h));
    TIFFClose(tif);
    return r;
}

// Decodes the strips (or rows of tiles) b0 .. b1 - 1 of a GeoTIFF into `dst`, the place of its top-left pixel in the
// mosaic (row stride `stride`), up to `cols` columns and `rows` rows. Each call opens its own handle, so that calls can
// run in parallel threads.
static void read_blocks(const fs::path& path, uint32_t b0, uint32_t b1, float* dst, size_t stride, uint32_t cols,
                        uint32_t rows)
{
    const std::string name = path.string();
    TIFF* tif = TIFFOpen(name.c_str(), "r");
    if (!tif) die("Cannot open " + name);
    uint32_t w = 0, h = 0, bw = 0, bh = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    const bool tiled = TIFFIsTiled(tif);
    if (tiled) {
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &bw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &bh);
    } else {
        bw = w;
        TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &bh);
        bh = std::min(bh, h);
    }
    std::vector<float> buf((size_t)bw * bh);
    for (uint32_t b = b0; b < b1; ++b) {
        const uint32_t y = b * bh;
        for (uint32_t x = 0; x < w; x += bw) {
            if ((tiled ? TIFFReadTile(tif, buf.data(), x, y, 0, 0) : TIFFReadEncodedStrip(tif, b, buf.data(), -1)) < 0)
                die("Read error in " + name);
            for (uint32_t k = 0; k < bh && y + k < rows; ++k)
                if (x < cols) std::copy_n(&buf[(size_t)k * bw], std::min(bw, cols - x), dst + (size_t)(y + k) * stride + x);
        }
    }
    TIFFClose(tif);
}

// Writes r.z as band 1 and, if given, `extra` (one w * h band after another) as bands 2, 3, ...; `names` (one per
// band) go into GDAL's band descriptions.
static void write_tiff(const fs::path& path, const Raster& r, const std::vector<float>& extra = {},
                       const std::vector<std::string>& names = {})
{
    const std::string name = path.string();
    const fs::path part = fs::path(path) += ".part"; // written under this name, renamed when complete
    const size_t plane = (size_t)r.w * r.h;
    const bool big = (plane + extra.size()) * sizeof(float) > (size_t)3 << 30; // BigTIFF above 3 GiB of bands
    TIFF* tif = TIFFOpen(part.string().c_str(), big ? "w8" : "w");
    if (!tif) die("Cannot create " + part.string());
    const uint16_t bands = (uint16_t)(1 + extra.size() / plane);

    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, r.w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, r.h);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, bands);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 32);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, bands > 1 ? PLANARCONFIG_SEPARATE : PLANARCONFIG_CONTIG);
    if (bands > 1) {
        const std::vector<uint16_t> extras(bands - 1, EXTRASAMPLE_UNSPECIFIED); // bands 2.. are data, not colour
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, (uint16_t)extras.size(), extras.data());
    }
    constexpr uint32_t kRows = 16; // rows per strip
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, kRows);
    TIFFSetField(tif, kPixelScale, (uint16_t)r.scale.size(), r.scale.data());
    TIFFSetField(tif, kTiepoint, (uint16_t)r.tie.size(), r.tie.data());
    if (!r.geoKeys.empty()) TIFFSetField(tif, kGeoKeys, (uint16_t)r.geoKeys.size(), r.geoKeys.data());
    if (!r.geoDoubles.empty()) TIFFSetField(tif, kGeoDoubles, (uint16_t)r.geoDoubles.size(), r.geoDoubles.data());
    if (!r.geoAscii.empty()) TIFFSetField(tif, kGeoAscii, r.geoAscii.c_str());
    if (!names.empty()) {
        std::string meta = "<GDALMetadata>\n";
        for (size_t b = 0; b < names.size(); ++b)
            meta += "  <Item name=\"DESCRIPTION\" sample=\"" + std::to_string(b) + "\" role=\"description\">" + names[b] + "</Item>\n";
        TIFFSetField(tif, kGdalMeta, (meta + "</GDALMetadata>").c_str());
    }

    // The strips (band after band) are DEFLATE-compressed in parallel with zlib, one stream per thread, at level 1 (the
    // fastest; files about 10 % larger than at libtiff's default level 6), and written in order; in batches, to bound
    // the memory of many hourly bands.
    const uint32_t per_band = (r.h + kRows - 1) / kRows;
    const size_t n_strips = (size_t)bands * per_band;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    const size_t batch = std::min(n_strips, (size_t)threads * 8);
    const uLong bound = compressBound((uLong)kRows * r.w * sizeof(float)); // room for one compressed strip
    std::unique_ptr<unsigned char[]> packed(new unsigned char[batch * bound]);
    std::vector<uLong> len(batch);
    for (size_t first = 0; first < n_strips; first += batch) {
        const size_t count = std::min(batch, n_strips - first);
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        auto work = [&]() {
            z_stream z{};
            if (deflateInit(&z, Z_BEST_SPEED) != Z_OK) { failed = true; return; }
            for (size_t i; (i = next++) < count;) {
                const size_t s = first + i;
                const uint16_t b = (uint16_t)(s / per_band);
                const uint32_t y = (uint32_t)(s % per_band) * kRows, rows = std::min(kRows, r.h - y);
                const float* src = (b == 0 ? r.z.data() : extra.data() + (b - 1) * plane) + (size_t)y * r.w;
                if (deflateReset(&z) != Z_OK) { failed = true; break; }
                z.next_in = (Bytef*)src;
                z.avail_in = (uInt)(rows * r.w * sizeof(float));
                z.next_out = packed.get() + i * bound;
                z.avail_out = (uInt)bound;
                if (deflate(&z, Z_FINISH) != Z_STREAM_END) failed = true;
                len[i] = z.total_out;
            }
            deflateEnd(&z);
        };
        std::vector<std::thread> pool;
        for (unsigned k = 0; k < std::min<size_t>(threads, count); ++k) pool.emplace_back(work);
        for (std::thread& t : pool) t.join();
        if (failed) die("Compression error in " + name);
        for (size_t i = 0; i < count; ++i)
            if (TIFFWriteRawStrip(tif, (tstrip_t)(first + i), packed.get() + i * bound, (tmsize_t)len[i]) < 0)
                die("Write error in " + name);
    }
    TIFFClose(tif);
    std::error_code ec;
    fs::rename(part, path, ec);
    if (ec) die("Cannot rename " + part.string() + " to " + name);
}

// --------------------------------------------------------------- Sun position

// Sun (azimuth from north clockwise, altitude) in degrees at the given times of `year` (hours since 1 January 00:00
// UTC), with the PSA algorithm (Blanco-Muriel et al., Solar Energy 70(5), 431-441, 2001).
static std::vector<std::pair<float, float>> sun_positions(double lon, double lat, int year, const std::vector<double>& hours)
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

// ----------------------------------------------------------------------- Main

int main(int argc, char** argv)
{
    // positional arguments, and the options of the time window (local days and hours, inclusive) and the hourly bands
    std::vector<std::string> pos;
    int day0 = 1, day1 = 365, hour0 = 0, hour1 = 23;
    double tz = 0.0;
    bool hourly = false;
    for (int k = 1; k < argc; ++k) {
        const std::string a = argv[k];
        auto value = [&]() -> std::string { if (k + 1 >= argc) die("Missing value after " + a); return argv[++k]; };
        if (a == "--start-day") day0 = std::stoi(value());
        else if (a == "--end-day") day1 = std::stoi(value());
        else if (a == "--start-hour") hour0 = std::stoi(value());
        else if (a == "--end-hour") hour1 = std::stoi(value());
        else if (a == "--timezone") tz = std::stod(value());
        else if (a == "--hourly") hourly = true;
        else if (a.rfind("--", 0) == 0) die("Unknown option " + a);
        else pos.push_back(a);
    }
    if (pos.size() < 4 || pos.size() > 5) {
        printf("Usage: FastShadowGPU <tiles_dir> <target_tile>[,<target_tile>...] <lon> <lat> [output]\n"
               "         [--start-day D] [--end-day D] [--start-hour H] [--end-hour H] [--timezone UTC_OFFSET] [--hourly]\n"
               "  One target: `output` is the output file (default <target>_sunlit.tif). Several targets (comma-separated,\n"
               "  or \"*\" for every tile in the folder) are computed in one run on the same mosaic: `output` is then a\n"
               "  folder (default the current one) for the <target>_sunlit.tif files. Files named *_sunlit.tif in\n"
               "  tiles_dir are not read as tiles.\n"
               "  Days of the year 1-365 and hours 0-23 (inclusive, local time of --timezone, default UTC); default the\n"
               "  whole year. Band 1: the fraction of the window's daytime hours in direct sun. --hourly adds one band per\n"
               "  hour of the window (1 direct sun, 0 shade or sun below 1 degree).\n");
        return 1;
    }
    if (day0 < 1 || day1 > 365 || day0 > day1) die("Days must satisfy 1 <= start-day <= end-day <= 365");
    if (hour0 < 0 || hour1 > 23 || hour0 > hour1) die("Hours must satisfy 0 <= start-hour <= end-hour <= 23");
    const fs::path dir = pos[0];
    const float lon = std::stof(pos[2]), lat = std::stof(pos[3]);
    g_parentExtender = TIFFSetTagExtender(geotiff_tags);
    std::thread gpu(gpu_init); // CUDA starts (about 0.08 s) while the tiles are read

    // the hours of the window as hours since 1 January 00:00 UTC (2026 has 8760), with their names
    constexpr int kYear = 2026, kHoursInYear = 365 * 24;
    std::vector<double> hours;
    std::vector<std::string> names;
    for (int d = day0; d <= day1; ++d)
        for (int h = hour0; h <= hour1; ++h) {
            hours.push_back(std::fmod((d - 1) * 24.0 + h - tz + kHoursInYear, (double)kHoursInYear));
            if (!hourly) continue;
            char s[48];
            snprintf(s, sizeof(s), "day %d hour %02d", d, h);
            names.push_back(s);
        }
    const std::vector<std::pair<float, float>> sun = sun_positions(lon, lat, kYear, hours); // while CUDA starts

    // Every GeoTIFF in the folder is part of the shadow-casting context, except results of earlier runs (*_sunlit.tif).
    // (No file-system call below may throw while the CUDA thread runs: the error_code forms are used.)
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) die("Not a folder: " + dir.string());
    auto lower = [](std::string s) { std::transform(s.begin(), s.end(), s.begin(), ::tolower); return s; };
    auto ends_with = [](const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; };
    std::vector<fs::path> paths;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if ((ends_with(name, ".tif") || ends_with(name, ".tiff")) && !ends_with(name, "_sunlit.tif") &&
            it->is_regular_file(ec))
            paths.push_back(it->path());
    }
    if (ec) die("Cannot list " + dir.string());
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) die("No GeoTIFFs in " + dir.string());

    // the target tiles (indices into paths): one name, several comma-separated, or "*" for every tile; with several,
    // `output` is a folder
    const bool several = pos[1] == "*" || pos[1].find(',') != std::string::npos;
    std::vector<size_t> targets;
    for (size_t a = 0, b; a <= pos[1].size(); a = b + 1) {
        b = std::min(pos[1].find(',', a), pos[1].size());
        if (pos[1] == "*") {
            for (size_t k = 0; k < paths.size(); ++k) targets.push_back(k);
            break;
        }
        std::string item = pos[1].substr(a, b - a);
        item.erase(0, item.find_first_not_of(' '));
        item.erase(item.find_last_not_of(' ') + 1);
        if (item.empty()) continue;
        const fs::path name = fs::path(item).filename();
        const auto it = std::find_if(paths.begin(), paths.end(), [&](const fs::path& p) { return p.filename() == name; });
        if (it == paths.end()) die("Target tile " + name.string() + " is not in " + dir.string());
        const size_t k = (size_t)(it - paths.begin());
        if (std::find(targets.begin(), targets.end(), k) == targets.end()) targets.push_back(k); // once each
    }
    if (targets.empty()) die("No target tiles given");
    auto output = [&](size_t k) { // the output file of target k
        const fs::path name = paths[targets[k]].stem().string() + "_sunlit.tif";
        return several ? (pos.size() > 4 ? fs::path(pos[4]) / name : name) : (pos.size() > 4 ? fs::path(pos[4]) : name);
    };
    for (size_t k = 0; k < targets.size(); ++k)
        for (size_t j = 0; j < k; ++j)
            if (lower(output(j).string()) == lower(output(k).string()))
                die("Targets " + paths[targets[j]].filename().string() + " and " + paths[targets[k]].filename().string() +
                    " would write the same file");
    if (several && pos.size() > 4) {
        fs::create_directories(pos[4], ec);
        if (!fs::is_directory(pos[4], ec)) die("Cannot create the folder " + pos[4]);
    }

    std::vector<Raster> tiles;
    for (const auto& p : paths) tiles.push_back(read_header(p));

    // Mosaic all tiles on one grid (same square pixel size required).
    const double cell = tiles[0].scale[0];
    double minX = 1e300, maxX = -1e300, minY = 1e300, maxY = -1e300;
    for (const Raster& t : tiles) {
        if (std::abs(t.scale[0] - cell) > 1e-6 || std::abs(t.scale[1] - cell) > 1e-6)
            die("All tiles need the same square pixel size");
        minX = std::min(minX, t.tie[3]);
        maxX = std::max(maxX, t.tie[3] + t.w * cell);
        maxY = std::max(maxY, t.tie[4]);
        minY = std::min(minY, t.tie[4] - t.h * cell);
    }
    const int gw = (int)std::lround((maxX - minX) / cell), gh = (int)std::lround((maxY - minY) / cell);
    if ((size_t)gw * gh >> 32) die("The mosaic has more than 2^32 cells"); // the kernel uses 32-bit indices
    std::vector<float> dsm((size_t)gw * gh, 0.0f);

    std::vector<int> ox(tiles.size()), oy(tiles.size());
    for (size_t k = 0; k < tiles.size(); ++k) {
        ox[k] = (int)std::lround((tiles[k].tie[3] - minX) / cell);
        oy[k] = (int)std::lround((maxY - tiles[k].tie[4]) / cell);
    }

    // Decode the tiles straight into the mosaic, in parallel: each tile's strips (or rows of tiles) in chunks.
    struct Chunk { size_t tile; uint32_t b0, b1; };
    std::vector<Chunk> chunks;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    size_t blocks = 0;
    for (const Raster& t : tiles) blocks += (t.h + t.block_h - 1) / t.block_h;
    const uint32_t per_chunk = (uint32_t)std::max<size_t>(1, blocks / (2 * threads));
    for (size_t k = 0; k < tiles.size(); ++k)
        for (uint32_t b = 0, n = (tiles[k].h + tiles[k].block_h - 1) / tiles[k].block_h; b < n; b += per_chunk)
            chunks.push_back({k, b, std::min(n, b + per_chunk)});
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i; (i = next++) < chunks.size();) {
            const Chunk& c = chunks[i];
            const Raster& t = tiles[c.tile];
            const int cols = std::min((int)t.w, gw - ox[c.tile]), rows = std::min((int)t.h, gh - oy[c.tile]);
            if (cols > 0 && rows > 0)
                read_blocks(paths[c.tile], c.b0, c.b1, &dsm[(size_t)oy[c.tile] * gw + ox[c.tile]], gw, cols, rows);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned k = 0; k < std::min<size_t>(threads, chunks.size()); ++k) pool.emplace_back(work);
    for (std::thread& th : pool) th.join();
    const Raster& t0 = tiles[targets[0]];
    if (several) printf("%zu tiles, mosaic %d x %d px, pixel %g m; %zu target%s\n", tiles.size(), gw, gh, cell, targets.size(),
                        targets.size() == 1 ? "" : "s");
    else printf("%zu tiles, mosaic %d x %d px, pixel %g m; target %s (%u x %u) at (%d, %d)\n", tiles.size(), gw, gh, cell,
                paths[targets[0]].filename().string().c_str(), t0.w, t0.h, ox[targets[0]], oy[targets[0]]);

    if (day0 != 1 || day1 != 365 || hour0 != 0 || hour1 != 23 || tz != 0.0 || hourly)
        printf("Window: days %d-%d, hours %02d-%02d (UTC%+g), %zu hours%s\n", day0, day1, hour0, hour1, tz, hours.size(),
               hourly ? ", one band per hour" : "");
    if (hourly && hours.size() * (size_t)t0.w * t0.h * sizeof(float) > (size_t)1 << 30)
        printf("Warning: the hourly bands take %.1f GB per target before compression\n",
               hours.size() * (double)t0.w * t0.h * sizeof(float) / 1e9);
    if (hourly) names.insert(names.begin(), "sunlit fraction");

    // The mosaic goes to the GPU once; each target's result is written on a thread while the next one is computed.
    gpu.join();
    Scene* scene = nullptr;
    std::thread writer, release;
    for (size_t k = 0; k < targets.size(); ++k) {
        const size_t i = targets[k];
        if (several)
            printf("Target %s (%u x %u) at (%d, %d)\n", paths[i].filename().string().c_str(), tiles[i].w, tiles[i].h, ox[i], oy[i]);
        const auto c0 = std::chrono::steady_clock::now();
        if (!scene) {
            scene = scene_upload(dsm, gw, gh);
            release = std::thread([d = std::move(dsm)]() mutable { std::vector<float>().swap(d); }); // freed meanwhile
        }
        Raster r = tiles[i]; // the target's grid and georeferencing
        std::vector<float> bands;
        r.z = sunlit_fraction(*scene, ox[i], oy[i], (int)r.w, (int)r.h, (float)cell, sun, hourly ? &bands : nullptr);
        printf("Shadowing: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count());
        if (writer.joinable()) { writer.join(); printf("Wrote %s\n", output(k - 1).string().c_str()); }
        writer = std::thread([&, k, r = std::move(r), bands = std::move(bands)]() {
            if (hourly) write_tiff(output(k), r, bands, names);
            else write_tiff(output(k), r);
        });
    }
    std::thread teardown([scene] { scene_free(scene); gpu_done(); }); // CUDA shuts down while the last output is written
    writer.join();
    printf("Wrote %s\n", output(targets.size() - 1).string().c_str());
    teardown.join();
    release.join();
    return 0;
}
