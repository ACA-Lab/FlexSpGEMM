#pragma once
#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Read Matrix Market coordinates into row-sorted CSR, including explicit zeros.
struct Csr {
    int rows, cols, nnz = 0;
    bool symmetric;
    std::vector<int> ptr, idx;
    std::vector<double> val;
    explicit Csr(const std::string &path) {
        std::unique_ptr<FILE, decltype(&fclose)> file(fopen(path.c_str(), "r"), fclose);
        auto fail = [&]() { throw std::runtime_error("Invalid or missing Matrix Market file: " + path); };
        if (!file)
            fail();
        char line[4096];
        auto next = [&]() {
            if (!fgets(line, sizeof(line), file.get()))
                fail();
        };
        next();
        for (char *p = line; *p; ++p)
            *p = std::tolower(static_cast<unsigned char>(*p));
        std::string banner, object, format, field, storage;
        std::istringstream(line) >> banner >> object >> format >> field >> storage;
        if (banner != "%%matrixmarket" || object != "matrix" || format != "coordinate")
            fail();
        const bool pattern = field == "pattern", skew = storage == "skew-symmetric";
        symmetric = storage == "symmetric" || storage == "hermitian";
        auto coordinate = [&]() {
            do {
                next();
            } while (line[0] == '%' || line[0] == '\n');
        };
        coordinate();
        int n;
        if (sscanf(line, "%d %d %d", &rows, &cols, &n) != 3 || rows <= 0 || cols <= 0 ||
            rows > INT_MAX - 256 || cols > INT_MAX - 256 || n < 0 || ((symmetric || skew) && rows != cols))
            fail();
        struct Entry {
            int r, c;
            double v;
        };
        std::vector<Entry> entries;
        entries.reserve(size_t(n) * (1 + int(symmetric || skew)));
        ptr.resize(rows + 1);
        auto append = [&](int r, int c, double v) {
            if (entries.size() >= INT_MAX - 256)
                fail();
            entries.push_back({r, c, v});
            ++ptr[r + 1];
        };
        for (int i = 0; i < n; ++i) {
            coordinate();
            char *end = line;
            long r = strtol(line, &end, 10);
            long c = strtol(end, &end, 10);
            char *start = end;
            double v = pattern ? 1. : strtod(end, &end);
            if (r < 1 || r > rows || c < 1 || c > cols || (!pattern && start == end))
                fail();
            append(r - 1, c - 1, v);
            if ((symmetric || skew) && r != c)
                append(c - 1, r - 1, skew ? -v : v);
        }
        for (int r = 1; r <= rows; r++)
            ptr[r] += ptr[r - 1];
        auto write = ptr;
        std::vector<std::pair<int, double>> values(entries.size());
        for (auto e : entries)
            values[write[e.r]++] = {e.c, e.v};
        std::vector<Entry>().swap(entries);
        idx.reserve(values.size());
        val.reserve(values.size());
        for (int r = 0; r < rows; ++r) {
            auto first = values.begin() + ptr[r], last = values.begin() + ptr[r + 1];
            std::sort(first, last);
            ptr[r] = nnz;
            for (auto it = first; it != last; ++it) {
                if (nnz > ptr[r] && idx.back() == it->first)
                    val.back() += it->second;
                else {
                    idx.push_back(it->first);
                    val.push_back(it->second);
                    ++nnz;
                }
            }
        }
        ptr[rows] = nnz;
    }
    template <class T> void bind(T &matrix) {
        matrix.m = rows;
        matrix.n = cols;
        matrix.nnz = nnz;
        matrix.rowpointer = ptr.data();
        matrix.columnindex = idx.data();
        matrix.value = val.data();
    }
};
