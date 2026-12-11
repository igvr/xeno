// Pack loading integrity: every tensor's resident bytes (node / DDR tier / common / GPU segment) equal the bytes in
// its segment file, in direct and mmap mode.
//   build/tests/test_pack_tiers <pack> [direct|mmap|both]      ends with "PACK OK"
#include <fcntl.h>
#include <fmt/format.h>
#include <unistd.h>

#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/check.h"
#include "core/json.h"
#include "io/pack.h"

using namespace xeno;

static int check(const std::string& dir, LoadMode mode) {
  Pack pack(dir, mode);
  int bad = 0;
  size_t n = 0, ddr = 0, bytes = 0;
  std::vector<uint8_t> buf;
  std::map<std::string, int> fds;
  const Json man = Json::parse(read_file(dir + "/manifest.json"));
  for (auto& j : man["tensors"].arr()) {
    const std::string name = j["name"].str();
    const int seg = (int)j["seg"].i64();
    const bool in_ddr = j.has("tier") && j["tier"].str() == "ddr";
    const size_t off = (size_t)j["offset"].i64(), len = (size_t)j["bytes"].i64();
    const std::string f = seg == kSegGpu      ? "gpu.bin"
                          : seg == kSegCommon ? "common.bin"
                                              : fmt::format("{}{}.bin", in_ddr ? "ddr" : "node", seg);
    auto it = fds.find(f);
    if (it == fds.end()) it = fds.emplace(f, open((dir + "/" + f).c_str(), O_RDONLY)).first;
    XENO_CHECK(it->second >= 0, "open {}", f);
    buf.resize(len);
    XENO_CHECK(pread(it->second, buf.data(), len, (off_t)off) == (ssize_t)len, "read {}", name);
    const PackTensorInfo& ti = pack.info(name, seg == kSegCommon ? 0 : seg);
    XENO_CHECK(ti.seg == seg && ti.ddr == in_ddr, "{}: info seg {} ddr {}, manifest {} {}", name, ti.seg, ti.ddr, seg,
               in_ddr);
    const void* p = pack.raw(name, seg == kSegCommon ? 0 : seg);
    if (len && memcmp(p, buf.data(), len) != 0) {
      if (bad++ < 5) fmt::print("  MISMATCH {}@{} ({})\n", name, seg, f);
    }
    ++n;
    ddr += in_ddr;
    bytes += len;
  }
  for (auto& [f, d] : fds) close(d);
  fmt::print("{}: {} tensors ({} in the DDR tier), {} checked, {} mismatches\n",
             mode == LoadMode::Direct ? "direct" : "mmap", n, ddr, human_bytes((double)bytes), bad);
  return bad;
}

int main(int argc, char** argv) {
  XENO_CHECK(argc >= 2, "usage: test_pack_tiers <pack> [direct|mmap|both]");
  const std::string m = argc > 2 ? argv[2] : "both";
  int bad = 0;
  if (m == "direct" || m == "both") bad += check(argv[1], LoadMode::Direct);
  if (m == "mmap" || m == "both") bad += check(argv[1], LoadMode::Mmap);
  fmt::print("{}\n", bad ? "PACK MISMATCH" : "PACK OK");
  return bad ? 1 : 0;
}
