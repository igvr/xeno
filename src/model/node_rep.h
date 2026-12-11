// Small read-only arrays with one copy per NUMA node: the pack's common tensors (common.bin is loaded once into every
// node) and constants derived from them at load time (1 + w norms). Every node runs the replicated per-token work
// (norms, residual mixing, gates) over all of them, so a single pointer — node 0's copy — would make the other nodes
// read them remotely in every layer (half of them across UPI), after the weight stream has evicted them from the LLC.
// Indexed by the reader's node; deliberately not convertible to a plain pointer, so every reader states its node.
#pragma once
#include "platform/numa.h"
#include "io/pack.h"
#include <cstring>
#include <vector>

namespace xeno {

template <class T>
struct NodeRep {
  std::vector<const T*> p;  // [node]; empty = absent
  const T* operator[](int node) const { return p[node]; }
  explicit operator bool() const { return !p.empty() && p[0]; }
};

// Every node's copy of a common pack tensor (absent → empty; Mmap packs map common.bin once, so all entries match).
template <class T>
NodeRep<T> rep_common(const Pack& pack, const std::string& name) {
  NodeRep<T> r;
  if (!pack.has(name)) return r;
  r.p.resize(pack.nnodes());
  for (int n = 0; n < pack.nnodes(); ++n) r.p[n] = pack.raw_as<T>(name, n);
  return r;
}

// Copies of host data into each node's arena.
template <class T>
NodeRep<T> rep_copy(std::vector<NodeArena>& arenas, const T* src, size_t n) {
  NodeRep<T> r;
  r.p.resize(arenas.size());
  for (size_t i = 0; i < arenas.size(); ++i) {
    T* d = (T*)arenas[i].alloc(n * sizeof(T), 64);
    memcpy(d, src, n * sizeof(T));
    r.p[i] = d;
  }
  return r;
}

}  // namespace xeno
