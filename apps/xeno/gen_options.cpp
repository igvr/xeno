// The options generate, chat and bench share, and a generation's statistics for the log.
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>

#include "commands.h"

namespace xeno::tool {

void add_sampling(CLI::App& s, GenOptions& g, bool greedy) {
  s.add_option("--system", g.system, "system message");
  CLI::Option* t = s.add_option("--temp", g.sp.temperature,
                                greedy ? "sampled decoding at this temperature (default: greedy)" : "temperature")
                       ->check(CLI::NonNegativeNumber);
  if (!greedy) t->capture_default_str();
  s.add_option("--top-p", g.sp.top_p, "nucleus sampling: the smallest set of tokens holding P")
      ->check(CLI::Range(0.0, 1.0))
      ->capture_default_str();
  s.add_option("--top-k", g.sp.top_k, "only the K most likely tokens (0 = all)")->check(CLI::NonNegativeNumber);
  s.add_option("--min-p", g.sp.min_p, "drop tokens below M times the top token's probability")
      ->check(CLI::Range(0.0, 1.0));
  s.add_option("--rep-pen", g.sp.repetition_penalty, "repetition penalty")->check(CLI::PositiveNumber);
  s.add_option("--seed", g.sp.seed, "sampler seed (0 = random)");
  s.add_flag("--no-think", g.no_think, "thinking off");
  s.add_option("--effort", g.effort, "reasoning effort")->type_name("low|high|max|1-100|none");
  cli::add_drafts(s, "--drafts", g.drafts,
                  "draft tokens per step (0 = no speculative decoding, auto = adaptive length)")
      ->default_str("auto");
}

bool chat_options(const GenOptions& g, ChatOptions& co) {
  co.thinking = !g.no_think;
  if (std::string err; !set_reasoning_effort(Json(g.effort), co, err)) {
    spdlog::error("--effort: {}", err);
    return false;
  }
  return true;
}

std::vector<ChatMessage> one_message(const GenOptions& g, const std::string& text) {
  std::vector<ChatMessage> msgs;
  if (!g.system.empty()) msgs.push_back({"system", g.system});
  msgs.push_back({"user", text});
  return msgs;
}

namespace {

// long generations: the speed of every 100 tokens (GenStats::decode_marks)
void log_marks(const GenStats& st) {
  if (st.decode_marks.size() < 3) return;
  std::string seg;
  float prev = 0;
  for (float t : st.decode_marks) {
    seg += fmt::format(" {:.1f}", t > prev ? 100.0 / (t - prev) : 0.0);
    prev = t;
  }
  spdlog::info("decode tok/s per 100 tokens:{}", seg);
}

// full-length model steps: accepted-count histogram and the conditional acceptance per position
void log_acceptance(const GenStats& st) {
  std::string hs, ps;
  long reach = 0;
  for (int a = 0; a <= st.spec_full_k; ++a) reach += st.spec_acc_count[a];
  const long n_full = reach;
  for (int a = 0; a <= st.spec_full_k; ++a) {
    hs += fmt::format(" {}", st.spec_acc_count[a]);
    if (a < st.spec_full_k) {  // P(acc > a | acc >= a): position a + 1
      const long next = reach - st.spec_acc_count[a];
      ps += reach > 0 ? fmt::format(" {:.3f}", (double)next / reach) : std::string(" -");
      reach = next;
    }
  }
  spdlog::info("acceptance by position ({} full {}-draft steps): accepted-count histogram{}; conditional p(i) ={}",
               n_full, st.spec_full_k, hs, ps);
}

void log_speculative(const GenStats& st) {
  std::string ks;
  for (size_t k = 0; k < st.spec_k_count.size(); ++k)
    if (st.spec_k_count[k]) ks += fmt::format(" k{}:{}", k, st.spec_k_count[k]);
  spdlog::info("speculative: {} steps, {} drafted, {} accepted ({:.1f}%), {:.2f} tokens/step; steps per draft length{}",
               st.spec_steps, st.spec_drafted, st.spec_accepted,
               100.0 * st.spec_accepted / std::max(1, st.spec_drafted), (double)st.gen_tokens / st.spec_steps, ks);
  if (st.copy_steps || st.refuted_cut || st.region_steps)
    spdlog::info(
        "copy drafter: {} of the steps ({:.1f}%), {} drafted, {} accepted ({:.1f}%), {} offered tokens its gate left "
        "out; {} model drafts cut as refuted; {} steps began in a code block or a tool call",
        st.copy_steps, 100.0 * st.copy_steps / st.spec_steps, st.copy_drafted, st.copy_accepted,
        100.0 * st.copy_accepted / std::max(1, st.copy_drafted), st.copy_cut, st.refuted_cut, st.region_steps);
  if (st.gate_steps || st.gate_early)
    spdlog::info(
        "confidence gate: {} model-drafter steps, {} drafts dropped ({:.2f} per step), {} never drafted (chain "
        "stopped), {} draft calls ended before the head pass",
        st.gate_steps, st.gate_cut, (double)st.gate_cut / std::max(1, st.gate_steps), st.gate_saved, st.gate_early);
  if (st.left_steps)
    spdlog::info(
        "dropped drafts: {} steps kept all their drafts with two or more dropped behind them; the next token was the "
        "first dropped draft in {}; the step after would have accepted the second in {}",
        st.left_steps, st.left_first, st.left_second);
  const double per = 1e3 / st.spec_steps;
  spdlog::info(
      "step time: {:.2f} ms/step = verify {:.2f} + draft {:.2f} + drafter ingest {:.2f} + rest {:.2f}; {} draft "
      "calls, {:.2f} ms each",
      per * st.decode_s, per * st.verify_s, per * st.draft_s, per * st.ingest_s,
      per * (st.decode_s - st.verify_s - st.draft_s - st.ingest_s), st.draft_calls,
      1e3 * st.draft_s / std::max(1, st.draft_calls));
  if (st.spec_full_k > 0) log_acceptance(st);
}

}  // namespace

void log_stats(const GenStats& st) {
  if (!st.error.empty()) {
    spdlog::error("{}", st.error);
    return;
  }
  spdlog::info(
      "prompt {} tok ready {:.3f}s = {:.1f} tok/s ({} reused, {} prefilled {:.3f}s = {:.1f} tok/s) | gen {} tok "
      "{:.2f}s "
      "= {:.2f} tok/s",
      st.prompt_tokens, st.ready_s, st.ready_tps(), st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.prefill_s,
      st.prefill_tps(), st.gen_tokens, st.decode_s, st.decode_tps());
  log_marks(st);
  if (st.spec_steps) log_speculative(st);
  const int steps = std::max(1, st.spec_steps ? st.spec_steps : st.gen_tokens);
  spdlog::info("pool sync per {}: {:.2f} dispatches, {:.1f} global + {:.1f} node barriers",
               st.spec_steps ? "step" : "token", (double)st.decode_dispatches / steps,
               (double)st.decode_bar_all / steps, (double)st.decode_bar_node / steps);
}

}  // namespace xeno::tool
