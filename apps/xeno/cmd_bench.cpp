// xeno bench: speed on one loaded model, one run per (prefill chunk, prompt, draft setting). A random-token prompt
// or chat prompts (real text: realistic draft acceptance), greedy unless --temp. Every run starts from the same state
// (an empty cache, the plan's expert tiers unless --adapted, one copy of the draft statistics taken after an untimed
// warm-up run), so runs compare whatever their order. stdout: one JSON row per run (scripts/bench.sh compares them
// across builds: the fields and their meaning are fixed), then the comparison of the outputs and the draft
// controller's state. The statistics of each run go to the log.
#include <fmt/format.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>

#include "commands.h"
#include "core/common.h"

namespace xeno::tool {

namespace {

struct BenchOptions : GenOptions {
  std::string chat;
  std::vector<std::string> chat_list;
  std::vector<int> drafts_list, chunk_list;
  int prompt_len = 512, gen = 64;
  bool print = false, adapted = false, no_warmup = false;
  CLI::Option* temp = nullptr;
};

// FNV-1a of the generated tokens: equal outputs across processes and packs
uint64_t out_hash(const std::vector<int32_t>& out) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (int32_t t : out) h = (h ^ (uint32_t)t) * 0x100000001b3ull;
  return h;
}

// first index where two outputs differ, -1: none
int first_difference(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  for (size_t i = 0; i < std::max(a.size(), b.size()); ++i)
    if (i >= a.size() || i >= b.size() || a[i] != b[i]) return (int)i;
  return -1;
}

void print_row(const GenStats& st, int chunk, int drafts, size_t prompt, double temp, bool adapted,
               const std::vector<int32_t>& out, int first_diff) {
  std::string more = fmt::format(
      ", \"out_hash\": \"{:016x}\", \"gate_early\": {}, \"prompt\": {}, \"temp\": {:.3g}, \"draft_ms\": {:.3f}, "
      "\"draft_calls\": {}, \"verify_ms_step\": {:.3f}, \"ingest_ms_step\": {:.3f}, \"tiers\": \"{}\"",
      out_hash(out), st.gate_early, prompt, temp, 1e3 * st.draft_s / std::max(1, st.draft_calls), st.draft_calls,
      1e3 * st.verify_s / std::max(1, st.spec_steps), 1e3 * st.ingest_s / std::max(1, st.spec_steps),
      adapted ? "adapted" : "plan");
  if (st.spec_full_k > 0) {
    more += ", \"acc_hist\": [";
    for (int a = 0; a <= st.spec_full_k; ++a) more += (a ? "," : "") + std::to_string(st.spec_acc_count[a]);
    more += "]";
  }
  fmt::print(
      "{{\"chunk\": {}, \"drafts\": \"{}\", \"prompt_tokens\": {}, \"prefill_tok_s\": {:.2f}, \"gen_tokens\": {}, "
      "\"decode_tok_s\": {:.3f}, \"spec_steps\": {}, \"accepted\": {:.4f}, \"tokens_per_step\": {:.3f}, "
      "\"same_output\": "
      "{}, \"first_diff\": {}{}}}\n",
      chunk, drafts < 0 ? "auto" : std::to_string(drafts), st.prompt_tokens, st.prefill_tps(), st.gen_tokens,
      st.decode_tps(), st.spec_steps, (double)st.spec_accepted / std::max(1, st.spec_drafted),
      st.spec_steps ? (double)st.gen_tokens / st.spec_steps : 1.0, first_diff < 0 ? "true" : "false", first_diff, more);
  fflush(stdout);
}

// The adaptive draft length's state after the runs, and the confidence gate's calibration
void print_controller(const DraftController& dc) {
  fmt::print("adaptive draft length: best k={}; p(i) =", dc.best());
  for (int i = 1; i <= dc.kmax(); ++i) fmt::print(" {:.2f}", dc.p(i));
  fmt::print("; step ms per k =");
  for (int k = 0; k <= dc.kmax(); ++k) fmt::print(" {:.2f}{}", dc.t(k) * 1e3, dc.timed(k) ? "" : "*");
  fmt::print("  (* = estimated)\n");
  if (dc.observed() == 0) return;
  // the gate's view: calibrated confidence per position (shared table | position-blended)
  fmt::print("confidence calibration ({} observations): position prior pb(i) =", dc.observed());
  for (int i = 1; i <= dc.kmax(); ++i) fmt::print(" {:.2f}", dc.prior(i));
  fmt::print("; cal(0.3 | 0.6 | 0.9) shared = {:.2f} {:.2f} {:.2f}", dc.calibrated(0.3f), dc.calibrated(0.6f),
             dc.calibrated(0.9f));
  for (int i = 1; i <= dc.kmax(); ++i)
    fmt::print("; pos {} = {:.2f} {:.2f} {:.2f} (n {} {} {})", i, dc.calibrated(0.3f, i), dc.calibrated(0.6f, i),
               dc.calibrated(0.9f, i), dc.observations(0.3f, i), dc.observations(0.6f, i), dc.observations(0.9f, i));
  fmt::print("\n");
}

int run_bench(BenchOptions& o) {
  ChatOptions co;
  if (!chat_options(o, co)) return 2;
  Engine eng(o.eo);
  std::vector<std::vector<int32_t>> prompts;
  auto chat_prompt = [&](const std::string& text) {
    prompts.push_back(eng.tokenizer().encode(format_chat(one_message(o, text), co)));
  };
  if (!o.chat_list.empty()) {
    for (const std::string& f : o.chat_list) chat_prompt(read_file(f));
  } else if (!o.chat.empty()) {
    chat_prompt(o.chat);
  } else {
    std::mt19937 rng(1);
    prompts.emplace_back();
    for (int i = 0; i < o.prompt_len; ++i) prompts.back().push_back(1000 + rng() % 100000);
  }
  GenRequest rq;
  rq.max_tokens = o.gen;
  rq.sampling.temperature = 0;
  const bool sampled = o.temp->count() > 0 && o.sp.temperature > 0;
  if (sampled) rq.sampling = o.sp;  // the generate command's sampler (temperature, top-p, seed)
  const std::vector<int> specs = o.drafts_list.empty() ? std::vector<int>{o.drafts} : o.drafts_list;
  const std::vector<int> chunks = o.chunk_list.empty() ? std::vector<int>{eng.max_chunk()} : o.chunk_list;
  // One generation from the common start: an empty cache, the plan's tiers (unless --adapted), `adapt`'s draft
  // statistics. Returns its stats, the generated tokens in `out`.
  eng.tune.step_clock = true;  // the same draft lengths in every run
  Engine::Adaptation adapt = eng.adaptation();
  auto run = [&](std::vector<int32_t>& out) {
    if (!o.adapted) eng.reset_tiers();
    eng.set_adaptation(adapt);
    eng.reset_cache();
    out.clear();
    return eng.generate(rq, [&](const std::string&, int32_t t) {
      if (t >= 0) out.push_back(t);
      return true;
    });
  };
  // untimed: the first use of every buffer, kernel and graph, and draft statistics for every run to start from
  if (!o.no_warmup) {
    std::vector<int32_t> out;
    rq.prompt = prompts[0];
    rq.speculative = specs.back();
    rq.chunk = chunks[0];
    run(out);
    adapt = eng.adaptation();
  }
  for (int ch : chunks)
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      rq.prompt = prompts[pi];
      std::vector<int32_t> first;
      bool all_same = true;
      for (size_t si = 0; si < specs.size(); ++si) {
        rq.speculative = specs[si];
        rq.chunk = ch;
        std::vector<int32_t> out;
        const GenStats st = run(out);
        log_stats(st);
        int first_diff = -1;
        if (si == 0) {
          first = out;
        } else {
          first_diff = first_difference(out, first);
          all_same &= first_diff < 0;
        }
        if (o.print) fmt::print("{}\n", eng.tokenizer().decode(out));
        print_row(st, ch, specs[si], pi, (double)rq.sampling.temperature, o.adapted, out, first_diff);
      }
      if (specs.size() > 1)
        fmt::print("outputs across draft settings: {}\n", sampled
                                                              ? "SAMPLED (not compared: same distribution, other draws)"
                                                          : all_same ? "IDENTICAL"
                                                                     : "DIFFER");
    }
  if (eng.draft_controller(sampled).ready()) print_controller(eng.draft_controller(sampled));
  return 0;
}

}  // namespace

Subcommand add_bench(CLI::App& app) {
  auto o = std::make_shared<BenchOptions>();
  CLI::App& bench = *app.add_subcommand("bench", "speed: one run per list entry on the same loaded model");
  bench.footer(
      "A random-token prompt (or chat prompts: real text, realistic draft acceptance), greedy decoding; one run per "
      "list "
      "entry on the same loaded model. With several --drafts-list entries the outputs must be identical (speculative "
      "decoding does not change them). --temp T > 0: sampled decoding (speculative sampling keeps the distribution, "
      "not "
      "the draws, so outputs are not compared). Every run starts from the same state: an empty cache, the plan's "
      "expert "
      "tiers and one copy of the draft controllers' statistics (taken after an untimed warm-up run), so runs compare "
      "whatever their order.");
  o->engine_cli = std::make_unique<EngineCli>(bench, o->eo);
  CLI::Option_group& bp = *bench.add_option_group("prompt");
  bp.add_option("--prompt-len", o->prompt_len, "random-token prompt of N tokens")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  cli::add_text(bp, "--chat", o->chat, "a user message, formatted as a chat");
  bp.add_option("--chat-list", o->chat_list, "user messages from these files, one run each")
      ->delimiter(',')
      ->type_name("@F1,@F2,..")
      ->transform(CLI::Validator(
          [](std::string& v) {
            if (!v.empty() && v[0] == '@') v.erase(0, 1);
            return std::string();
          },
          ""))
      ->check(CLI::ExistingFile);
  bp.require_option(0, 1);
  bench.add_option("--gen", o->gen, "tokens to generate per run")->check(CLI::PositiveNumber)->capture_default_str();
  bench.add_option("--drafts-list", o->drafts_list, "one run per draft setting, e.g. 0,1,3,auto")
      ->delimiter(',')
      ->type_name("K,..")
      ->transform(cli::DraftCount)
      ->check(CLI::Range(-1, std::numeric_limits<int>::max()).description(""));
  bench.add_option("--prefill-chunk-list", o->chunk_list, "one run per prefill chunk, e.g. 512,1024,2048")
      ->delimiter(',')
      ->type_name("N,..")
      ->check(CLI::PositiveNumber);
  bench.add_flag("--print", o->print, "print every run's text");
  bench.add_flag("--adapted", o->adapted, "the tiers stay as the runs before left them (the steady state of one text)");
  bench.add_flag("--no-warmup", o->no_warmup, "no untimed run first (a single long run, e.g. a 1M-token prompt)");
  add_sampling(bench, *o, true);
  o->temp = bench.get_option("--temp");
  return {&bench, [o] { return run_bench(*o); }};
}

}  // namespace xeno::tool
