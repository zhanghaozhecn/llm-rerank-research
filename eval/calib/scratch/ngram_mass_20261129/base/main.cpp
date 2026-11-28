// mass_main.cpp — 离线对拍：top-20 / 全 finals / beam 路径质量 三档 P(lead)
// 用法: mass_main <gram> <dictdir> <cache> <input.tsv> <topk> <out.tsv>
// input.tsv 每行: code<TAB>ctx
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "ngram.h"

using rime_llm::ngram::Engine;
using rime_llm::ngram::Params;
using rime_llm::ngram::Sentence;

struct PStat {
  double p = 0.0;
  std::string lead;
  double score_margin = 0.0;  // 该 lead 最高句分 - 最佳异 lead 最高句分
  size_t n = 0;
};

static PStat Calc(const std::vector<Sentence> &v, size_t k, bool use_mass) {
  PStat st;
  const size_t lim = k < v.size() ? k : v.size();
  if (lim == 0) return st;
  double mx = -1e300;
  for (size_t i = 0; i < lim; ++i) {
#ifdef HAVE_MASS
    const double s = use_mass ? v[i].mass : v[i].score;
#else
    const double s = v[i].score;
#endif
    if (s > mx) mx = s;
  }
  std::map<std::string, double> mass;   // lead -> Σ exp(x - mx)
  std::map<std::string, double> bests;  // lead -> 最高句分
  double tot = 0.0;
  for (size_t i = 0; i < lim; ++i) {
#ifdef HAVE_MASS
    const double s = use_mass ? v[i].mass : v[i].score;
#else
    const double s = v[i].score;
#endif
    if (v[i].words.empty()) continue;
    const std::string &lead = v[i].words[0].word;
    const double w = std::exp(s - mx);
    tot += w;
    mass[lead] += w;
    auto it = bests.find(lead);
    if (it == bests.end() || v[i].score > it->second) bests[lead] = v[i].score;
  }
  double best = -1.0;
  std::string lead;
  for (const auto &kv : mass) {
    if (kv.second > best) {
      best = kv.second;
      lead = kv.first;
    }
  }
  if (tot > 0.0 && !lead.empty()) {
    st.p = best / tot;
    st.lead = lead;
    double other = -1e300;
    for (const auto &kv : bests)
      if (kv.first != lead && kv.second > other) other = kv.second;
    st.score_margin = bests[lead] - other;
  }
  st.n = lim;
  return st;
}

static void PrintEscaped(FILE *f, const std::string &s) {
  std::string out;
  for (char c : s) {
    if (c == '\t' || c == '\n' || c == '\r') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  fputs(out.c_str(), f);
}

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s gram dictdir cache in.tsv topk out.tsv\n",
            argv[0]);
    return 1;
  }
  const std::string gram = argv[1], dict = argv[2], cache = argv[3];
  const std::string in_path = argv[4], out_path = argv[6];
  const int topk = atoi(argv[5]);

  Engine eng;
  const std::vector<std::string> files = {"zi",   "jichu",  "duoyin",
                                          "diming", "mingren", "yiren"};
  const auto t_load0 = std::chrono::steady_clock::now();
  if (!eng.Load(gram, dict, files, "", cache)) {
    fprintf(stderr, "load failed: %s\n", eng.error().c_str());
    return 2;
  }
  const auto t_load1 = std::chrono::steady_clock::now();
  fprintf(stderr, "load=%.0fms status=%s\n",
          std::chrono::duration<double, std::milli>(t_load1 - t_load0).count(),
          eng.status().c_str());

  FILE *fin = fopen(in_path.c_str(), "rb");
  if (!fin) {
    fprintf(stderr, "open input failed\n");
    return 3;
  }
  std::vector<std::pair<std::string, std::string>> cases;
  {
    std::string line;
    int c;
    bool eof = false;
    while (!eof) {
      line.clear();
      while ((c = fgetc(fin)) != EOF && c != '\n') line.push_back((char)c);
      if (c == EOF) eof = true;
      if (line.empty()) continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      cases.emplace_back(line.substr(0, tab), line.substr(tab + 1));
    }
  }
  fclose(fin);

  Params p;
  p.topk = topk;
  p.beam = 32;
  p.min_weight = 10.0;
  p.max_edges = 8;
  p.ctx_tail = 10;

  FILE *fout = fopen(out_path.c_str(), "wb");
  if (!fout) return 4;
  fputs("code\tms\tnfinal\tnlead\tp1\tpa\tpb\tlead1\tleadA\tleadB\tsame\t"
        "marginA\tfirst\n",
        fout);

  double sum_ms = 0.0, max_ms = 0.0;
  for (const auto &cs : cases) {
    const std::string &code = cs.first;
    const std::string &ctx = cs.second;
    eng.Generate(code, ctx, p);  // 预热（首调用有 gram mmap 缺页）
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Sentence> out = eng.Generate(code, ctx, p);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    sum_ms += ms;
    if (ms > max_ms) max_ms = ms;

    const PStat s1 = Calc(out, 20, false);
    const PStat sa = Calc(out, out.size(), false);
    const PStat sb = Calc(out, out.size(), true);
    std::map<std::string, int> lead_set;
    for (const auto &s : out)
      if (!s.words.empty()) lead_set[s.words[0].word] = 1;

    fprintf(fout, "%s\t%.3f\t%zu\t%zu\t%.6f\t%.6f\t%.6f\t", code.c_str(), ms,
            out.size(), lead_set.size(), s1.p, sa.p, sb.p);
    PrintEscaped(fout, s1.lead);
    fputc('\t', fout);
    PrintEscaped(fout, sa.lead);
    fputc('\t', fout);
    PrintEscaped(fout, sb.lead);
    fprintf(fout, "\t%d\t%.4f\t", (s1.lead == sa.lead && sa.lead == sb.lead),
            sa.score_margin);
    PrintEscaped(fout, out.empty() ? std::string() : out[0].text);
    fputc('\n', fout);
  }
  fclose(fout);
  fprintf(stderr, "cases=%zu avg=%.2fms max=%.2fms\n", cases.size(),
          cases.empty() ? 0.0 : sum_ms / (double)cases.size(), max_ms);
  return 0;
}
