// Minimal GGUF reader: mmap the file, parse the metadata key/values and the
// tensor directory. Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

enum GgmlType : uint32_t { GGML_F32 = 0, GGML_F16 = 1, GGML_Q8_0 = 8, GGML_BF16 = 30 };

struct GgufTensor {
  std::string name;
  uint32_t type;
  std::vector<int64_t> ne;  // ne[0] is the contiguous (inner) dimension
  const uint8_t *data;
  size_t nbytes;
  int64_t nelem() const {
    int64_t n = 1;
    for (auto d : ne) n *= d;
    return n;
  }
};

struct GgufValue {
  uint32_t type;
  double num = 0;  // every scalar we care about fits in a double
  std::string str;
  std::vector<std::string> strs;  // string arrays (the vocab)
};

struct Gguf {
  std::map<std::string, GgufValue> kv;
  std::map<std::string, GgufTensor> tensors;
  uint8_t *base = nullptr;
  size_t size = 0;

  explicit Gguf(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path);
    struct stat st;
    fstat(fd, &st);
    size = st.st_size;
    base = (uint8_t *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    const uint8_t *p = base;
    auto rd = [&](auto &v) { memcpy(&v, p, sizeof(v)); p += sizeof(v); };
    auto rdstr = [&]() { uint64_t n; rd(n); std::string s((const char *)p, n); p += n; return s; };
    uint32_t magic, version;
    uint64_t n_tensors, n_kv;
    rd(magic); rd(version); rd(n_tensors); rd(n_kv);
    if (memcmp(&magic, "GGUF", 4)) throw std::runtime_error("not a GGUF file");

    // Scalar sizes by GGUF value type id (8 = string, 9 = array).
    const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto rdnum = [&](uint32_t t) -> double {
      double v = 0;
      switch (t) {
        case 0: v = *(uint8_t *)p; break;   case 1: v = *(int8_t *)p; break;
        case 2: v = *(uint16_t *)p; break;  case 3: v = *(int16_t *)p; break;
        case 4: v = *(uint32_t *)p; break;  case 5: v = *(int32_t *)p; break;
        case 6: v = *(float *)p; break;     case 7: v = *(uint8_t *)p; break;
        case 10: v = *(uint64_t *)p; break; case 11: v = *(int64_t *)p; break;
        case 12: v = *(double *)p; break;
      }
      p += sz[t];
      return v;
    };
    for (uint64_t i = 0; i < n_kv; i++) {
      std::string key = rdstr();
      GgufValue v;
      rd(v.type);
      if (v.type == 8) v.str = rdstr();
      else if (v.type == 9) {
        uint32_t et; uint64_t n;
        rd(et); rd(n);
        for (uint64_t j = 0; j < n; j++) {
          if (et == 8) v.strs.push_back(rdstr());
          else rdnum(et);
        }
      } else v.num = rdnum(v.type);
      kv[key] = std::move(v);
    }
    std::vector<std::pair<GgufTensor, uint64_t>> infos;
    for (uint64_t i = 0; i < n_tensors; i++) {
      GgufTensor t;
      t.name = rdstr();
      uint32_t nd; rd(nd);
      for (uint32_t d = 0; d < nd; d++) { uint64_t e; rd(e); t.ne.push_back(e); }
      rd(t.type);
      uint64_t off; rd(off);
      infos.push_back({t, off});
    }
    size_t align = kv.count("general.alignment") ? (size_t)kv["general.alignment"].num : 32;
    size_t data0 = ((p - base) + align - 1) / align * align;
    for (auto &[t, off] : infos) {
      t.data = base + data0 + off;
      int64_t n = t.nelem();
      switch (t.type) {
        case GGML_F32: t.nbytes = n * 4; break;
        case GGML_F16: case GGML_BF16: t.nbytes = n * 2; break;
        case GGML_Q8_0: t.nbytes = n / 32 * 34; break;
        default: throw std::runtime_error("unsupported tensor type " + std::to_string(t.type) + " for " + t.name);
      }
      tensors[t.name] = t;
    }
  }
  ~Gguf() { if (base) munmap(base, size); }

  double num(const std::string &k, double dflt) const {
    auto it = kv.find(k);
    return it == kv.end() ? dflt : it->second.num;
  }
  double num(const std::string &k) const {
    auto it = kv.find(k);
    if (it == kv.end()) throw std::runtime_error("missing key " + k);
    return it->second.num;
  }
  const GgufTensor &tensor(const std::string &name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
  }
};
