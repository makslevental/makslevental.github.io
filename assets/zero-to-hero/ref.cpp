// Reference harness on top of libllama, used to validate our engine.
//   ref MODEL tok "text"          -> prints token ids (BOS added, specials parsed)
//   ref MODEL detok IDS_FILE      -> prints the text for a file of ids
//   ref MODEL gen IDS_FILE N OUT  -> decodes the prompt, writes last-token logits
//                                    to OUT (f32), greedy-generates N tokens
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<llama_token> read_ids(const char *path) {
  std::ifstream f(path);
  std::vector<llama_token> ids;
  for (std::string s; f >> s;) {
    for (auto &c : s) if (c == ',' || c == '[' || c == ']') c = ' ';
    for (char *p = s.data(); *p;) {
      char *end;
      long v = strtol(p, &end, 10);
      if (end == p) { p++; continue; }
      ids.push_back((llama_token)v);
      p = end;
    }
  }
  return ids;
}

static std::string piece(const llama_vocab *vocab, llama_token t) {
  char buf[256];
  int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
  return n > 0 ? std::string(buf, n) : std::string();
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: see header\n"); return 1; }
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  llama_model *model = llama_model_load_from_file(argv[1], mp);
  const llama_vocab *vocab = llama_model_get_vocab(model);
  std::string mode = argv[2];

  if (mode == "tok") {
    std::string text = argv[3];
    std::vector<llama_token> ids(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), ids.data(), ids.size(), true, true);
    for (int i = 0; i < n; i++) printf("%d%c", ids[i], i + 1 < n ? ' ' : '\n');
    return 0;
  }
  if (mode == "detok") {
    for (auto t : read_ids(argv[3])) printf("%s", piece(vocab, t).c_str());
    printf("\n");
    return 0;
  }
  if (mode == "gen") {
    std::vector<llama_token> ids = read_ids(argv[3]);
    int n_gen = atoi(argv[4]);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 4096;  // whole prompt in one llama_decode call
    cp.n_ubatch = 512;
    llama_context *ctx = llama_init_from_model(model, cp);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size()))) return 1;
    const float *logits = llama_get_logits_ith(ctx, -1);
    FILE *f = fopen(argv[5], "wb");
    fwrite(logits, 4, n_vocab, f);
    fclose(f);
    std::string text;
    for (int i = 0; i < n_gen; i++) {
      logits = llama_get_logits_ith(ctx, -1);
      llama_token best = 0;
      for (int v = 1; v < n_vocab; v++) if (logits[v] > logits[best]) best = v;
      printf("%d ", best);
      text += piece(vocab, best);
      if (llama_decode(ctx, llama_batch_get_one(&best, 1))) return 1;
    }
    printf("\n%s\n", text.c_str());
    return 0;
  }
  return 1;
}
