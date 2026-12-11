// The kernel NUMA node of a file's storage: the PCIe root(s) of the block device(s) under it. No Tracy here:
// linux/btrfs.h (through linux/fs.h) defines BLOCK_SIZE, a name Tracy's headers use.
#include <dirent.h>
#include <fcntl.h>
#include <fmt/format.h>
#include <linux/btrfs.h>
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <climits>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "platform/numa.h"

namespace xeno {

static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  if (!f) return {};
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Nodes of the PCIe roots under a sysfs device directory: walk up to the first valid numa_node (a partition's disk, an
// NVMe namespace's controller, the PCI function); a stacked device (md / dm: slaves/, NVMe multipath head: multipath/,
// whose own directory is virtual) is the union of its members'. A virtual device without members gives -1.
static void dev_dir_nodes(const std::string& sys_devices, const std::string& dir, std::set<int>& out, int depth) {
  char rp[PATH_MAX];
  if (depth > 8 || !realpath(dir.c_str(), rp)) {
    out.insert(-1);
    return;
  }
  for (std::string d = rp; d.size() > sys_devices.size() && d.compare(0, sys_devices.size(), sys_devices) == 0 &&
                           d[sys_devices.size()] == '/';
       d.resize(d.rfind('/'))) {
    const std::string nn = slurp(d + "/numa_node");
    if (!nn.empty() && atoi(nn.c_str()) >= 0) {
      out.insert(atoi(nn.c_str()));
      return;
    }
    bool stacked = false;
    for (const char* sub : {"slaves", "multipath"})
      if (DIR* dp = opendir((d + "/" + sub).c_str())) {
        while (dirent* e = readdir(dp))
          if (e->d_name[0] != '.') {
            stacked = true;
            dev_dir_nodes(sys_devices, d + "/" + sub + "/" + e->d_name, out, depth + 1);
          }
        closedir(dp);
      }
    if (stacked) return;
  }
  out.insert(-1);
}

static int devices_node(const std::string& root, const std::vector<std::string>& dirs) {
  char rp[PATH_MAX];
  if (dirs.empty() || !realpath((root + "/sys/devices").c_str(), rp)) return -1;
  std::set<int> s;
  for (const std::string& d : dirs) dev_dir_nodes(rp, d, s, 0);
  return s.size() == 1 ? *s.begin() : -1;
}

int block_dev_numa_node(const std::string& root, unsigned major, unsigned minor) {
  return devices_node(root, {fmt::format("{}/sys/dev/block/{}:{}", root, major, minor)});
}

int file_numa_node(const std::string& path) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) return -1;
  if (major(st.st_dev) != 0) return block_dev_numa_node("", major(st.st_dev), minor(st.st_dev));
  // anonymous device number: btrfs lists its members under /sys/fs/btrfs/<fsid>/devices; NFS, tmpfs, overlay: -1
  struct statfs sf;
  if (statfs(path.c_str(), &sf) != 0 || (unsigned long)sf.f_type != (unsigned long)BTRFS_SUPER_MAGIC) return -1;
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  btrfs_ioctl_fs_info_args fi{};
  const int e = ioctl(fd, BTRFS_IOC_FS_INFO, &fi);
  close(fd);
  if (e != 0) return -1;
  const uint8_t* u = fi.fsid;
  const std::string devs = fmt::format(
      "/sys/fs/btrfs/{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-"
      "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}/devices",
      u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
  std::vector<std::string> dirs;
  if (DIR* dp = opendir(devs.c_str())) {
    while (dirent* de = readdir(dp))
      if (de->d_name[0] != '.') dirs.push_back(devs + "/" + de->d_name);
    closedir(dp);
  }
  return devices_node("", dirs);
}

}  // namespace xeno
