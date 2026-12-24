// Offline check only: Flash-Next native v3/v4 index and adjacent GGUF shards.
// Never linked into the server. Writes only FP32 results to a pipe.
#include "strata/kernels/iq_kernels.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace k = strata::kernels;
namespace {
constexpr int H = 2560, FF = 640, layers = 48, experts = 512, batch = 64, cols = 4;
[[noreturn]] void fail(const char* why) {
    std::fprintf(stderr, "Real expert check failed: %s\n", why);
    std::exit(1);
}
void ck(hipError_t e) { if (e != hipSuccess) fail(hipGetErrorString(e)); }

template<class T> struct Gpu {
    T* p = nullptr;
    size_t size;
    explicit Gpu(size_t n) : size(n * sizeof(T)) {
        ck(hipMalloc(reinterpret_cast<void**>(&p), size + 256));
        ck(hipMemset(p, 0, size + 256));
    }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    ~Gpu() { ck(hipFree(p)); }
    void copy(const T* src) { ck(hipMemcpy(p, src, size, hipMemcpyHostToDevice)); }
};

struct Shard {
    std::ifstream file;
    uint64_t size;
    explicit Shard(const std::filesystem::path& path) : file(path, std::ios::binary | std::ios::ate) {
        if (!file || file.tellg() < 4) fail("missing or empty shard");
        size = file.tellg();
        file.seekg(0);
        char magic[4];
        if (!file.read(magic, 4) || std::memcmp(magic, "GGUF", 4)) fail("expected GGUF");
    }
};
struct Shards {
    std::filesystem::path first;
    std::map<std::string, Shard> files;
    Shard& get(const std::string& id) {
        auto it = files.find(id);
        if (it != files.end()) return it->second;
        auto path = first;
        if (!id.empty()) {
            const std::filesystem::path name(id);
            if (name.has_parent_path() || name.extension() != ".gguf") fail("invalid shard name");
            path = first.parent_path()/name;
            if (std::filesystem::is_symlink(path) || !std::filesystem::is_regular_file(path))
                fail("expected adjacent regular shard");
        }
        return files.try_emplace(id, path).first->second;
    }
};
void run_layer(Shards& shards, bool v4, const std::string& row, int layer,
               uint64_t& packed, std::mt19937& rng) {
    std::istringstream parse(row);
    int idx, gu, down;
    uint64_t offset, bytes, gate, up, d;
    std::string role, extra;
    if (!(parse >> idx >> gu >> down >> offset >> bytes >> gate >> up >> d) ||
        idx != layer || offset != packed || gu < 0 || gu > 255 || down < 0 || down > 255 ||
        !k::native_expert_supported(gu, down, H, FF)) fail("unsupported or inconsistent expert index");
    if ((parse >> role) && (parse >> extra)) fail("unexpected shard column");
    std::string gn=role, un=role, dn=role;
    auto a=role.find(',');
    if (a != std::string::npos) {
        auto b=role.find(',',a+1);
        if (!v4 || b == std::string::npos || role.find(',',b+1) != std::string::npos)
            fail("expected gate,up,down shard list in v4");
        gn=role.substr(0,a);
        un=role.substr(a+1,b-a-1);
        dn=role.substr(b+1);
    }
    auto& gs=shards.get(gn);
    auto& us=shards.get(un);
    auto& ds=shards.get(dn);
    const auto layout = k::native_expert_layout(gu, down, H, FF);
    if (!bytes || bytes > (8u << 20) || layout.bytes != bytes || !layout.up_off ||
        layout.down_off != layout.up_off * 2 || layout.down_off >= bytes || layout.tail_off ||
        layout.gu_nib || layout.had_block) fail("unsupported expert layout");
    packed += bytes * experts;
    std::vector<uint8_t> host(bytes * batch), temp(bytes * batch);
    Gpu<uint8_t> blobs(host.size()), quant(cols * (H / 32) * 36);
    Gpu<unsigned long long> address(batch);
    Gpu<int32_t> begin(batch + 1), count(1), dst(batch * cols), token(batch * cols);
    Gpu<float> input(H * cols);
    std::vector<unsigned long long> pointers(batch);
    for (int g = 0; g < batch; ++g) pointers[g] = reinterpret_cast<uintptr_t>(blobs.p + g * bytes);
    address.copy(pointers.data());
    const int32_t groups = batch;
    count.copy(&groups);
    std::vector<float> x(H * cols);
    for (float& v : x) v = (static_cast<int>(rng() & 0xffff) - 32768) / 32768.0f;
    input.copy(x.data());
    k::quantize_q8_1_rows(input.p, cols, H, quant.p, nullptr);
    ck(hipGetLastError());
    Gpu<uint8_t> scratch(k::native_expert_scratch_bytes(batch * cols, FF));
    Gpu<float> out((batch * cols + 1) * H);
    std::vector<int32_t> starts(batch + 1), indices(batch * cols), tokens(batch * cols);
    std::iota(indices.begin(), indices.end(), 0);
    dst.copy(indices.data());
    for (int g0 = 0; g0 < experts; g0 += batch) {
        auto read = [&](Shard& shard, uint64_t base, size_t pos, size_t n) {
            if (base > shard.size || n * experts > shard.size - base) fail("weight offset outside shard");
            auto& weights = shard.file;
            weights.seekg(base + g0 * n);
            if (!weights.read(reinterpret_cast<char*>(temp.data()), n * batch)) fail("short weight read");
            for (int g = 0; g < batch; ++g) std::memcpy(host.data() + bytes * g + pos, temp.data() + n * g, n);
        };
        read(ds, d, layout.down_off, bytes - layout.down_off);
        read(gs, gate, 0, layout.up_off);
        read(us, up, layout.up_off, layout.up_off);
        blobs.copy(host.data());
        for (int width : {1, cols}) {
            for (int g = 0; g <= batch; ++g) starts[g] = g * width;
            begin.copy(starts.data());
            for (size_t j = 0; j < tokens.size(); ++j) tokens[j] = j % width;
            token.copy(tokens.data());
            const int n = width * batch;
            ck(hipMemset(out.p, 0xff, out.size));
            ck(hipMemset(scratch.p, 0, scratch.size));
            k::native_expert_grouped(layout, address.p, begin.p, count.p, dst.p, token.p, batch, n,
                                     quant.p, scratch.p, out.p, nullptr);
            ck(hipGetLastError());
            ck(hipDeviceSynchronize());
            std::vector<float> result((n + 1) * H);
            ck(hipMemcpy(result.data(), out.p, result.size() * sizeof(float), hipMemcpyDeviceToHost));
            const auto end = result.begin() + n * H;
            if (!std::all_of(result.begin(), end, [](float v) { return std::isfinite(v); })) fail("missing or non-finite result");
            const auto* guard = reinterpret_cast<const uint8_t*>(result.data() + n * H);
            if (!std::all_of(guard, guard + H * sizeof(float), [](uint8_t b) { return b == 0xff; })) fail("guard row modified");
            if (std::fwrite(result.data(), sizeof(float), n * H, stdout) != size_t(n * H)) fail("write");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3 || isatty(STDOUT_FILENO)) fail("usage: expert-check INDEX GGUF | sha256sum (use pipefail)");
    std::ifstream index(argv[1]);
    Shards shards{argv[2], {}};
    std::string row;
    if (!std::getline(index, row) || row.find("n_expert 512,") == std::string::npos) fail("expected 512 experts");
    const bool v4=row.starts_with("# strata native experts v4:");
    if (!v4 && !row.starts_with("# strata native experts v3:")) fail("expected v3/v4 index");
    shards.get("");
    ck(hipSetDevice(0));
    k::native_expert_set_mode(8, 0);
    k::native_expert_set_expdec(0);
    std::mt19937 rng(906);
    uint64_t packed = 0;
    for (int i = 0; i < layers; ++i) {
        if (!std::getline(index, row)) fail("missing layer");
        run_layer(shards, v4, row, i, packed, rng);
    }
    if ((index >> row) || index.bad() || std::fflush(stdout)) fail("unexpected tail or I/O error");
    std::fprintf(stderr, "Verified %d experts, %llu weight bytes; compare both output digests.\n",
                 layers * experts, static_cast<unsigned long long>(packed));
}
