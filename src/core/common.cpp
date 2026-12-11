#include "core/common.h"

#include <fmt/format.h>
#include <sys/stat.h>

#include <fstream>
#include <sstream>

#include "core/check.h"

#if defined(__linux__) && defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#include <sys/personality.h>
#include <unistd.h>
#define XENO_FIXED_ADDRESS_SPACE 1
#endif

namespace xeno {

#ifdef XENO_FIXED_ADDRESS_SPACE
// Release builds run without address space randomisation: where the heap, stacks and mappings land decides which
// loads alias or split cache lines, and with it the speed of a run. Performance is reproducible only with fixed
// addresses, so before main the process sets ADDR_NO_RANDOMIZE and executes itself again, once. An exec that gains
// privileges clears the flag (e.g. a wrapper without the binary's file capabilities): the program then runs
// randomised and address_space_fixed() says so.
static const char* const kFixedTried = "_XENO_ADDRESS_SPACE_TRIED";
__attribute__((constructor)) static void fix_address_space(int, char** argv, char**) {
  const int per = personality(0xffffffff);
  if (per < 0 || (per & ADDR_NO_RANDOMIZE) || getenv(kFixedTried)) {
    unsetenv(kFixedTried);
    return;
  }
  char self[4096];  // the file's own path: a process started from /proc/self/exe would be named "exe"
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n <= 0 || personality(per | ADDR_NO_RANDOMIZE) < 0) return;
  self[n] = 0;
  setenv(kFixedTried, "1", 1);
  execv(self, argv);
  personality(per);  // the exec failed: run as started
  unsetenv(kFixedTried);
}
bool address_space_fixed() {
  const int per = personality(0xffffffff);
  return per >= 0 && (per & ADDR_NO_RANDOMIZE);
}
#else
bool address_space_fixed() { return false; }
#endif

size_t file_size(const std::string& path) {
  struct stat st;
  if (stat(path.c_str(), &st)) return 0;
  return (size_t)st.st_size;
}

bool file_exists(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  XENO_CHECK(f.good(), "cannot open {}", path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string human_bytes(double b) {
  static const char* const kUnit[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  int i = 0;
  while (b >= 1024 && i < 4) b /= 1024, ++i;
  return fmt::format("{:.2f} {}", b, kUnit[i]);
}

}  // namespace xeno
