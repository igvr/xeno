// xeno generate (one completion of a raw prompt or a chat message) and xeno chat (an interactive conversation).
// The generated text goes to stdout as it comes; the statistics go to the log.
#include <cstdio>
#include <iostream>
#include <memory>

#include "commands.h"

namespace xeno::tool {

namespace {

bool print_piece(const std::string& piece) {
  fputs(piece.c_str(), stdout);
  fflush(stdout);
  return true;
}

}  // namespace

Subcommand add_generate(CLI::App& app) {
  struct Options : GenOptions {
    std::string prompt, chat;
    CLI::Option* raw = nullptr;
  };
  auto o = std::make_shared<Options>();
  CLI::App& gen = *app.add_subcommand("generate", "one completion: a raw prompt or a chat message");
  o->engine_cli = std::make_unique<EngineCli>(gen, o->eo);
  CLI::Option_group& gp = *gen.add_option_group("prompt");
  o->raw = cli::add_text(gp, "--prompt", o->prompt, "raw prompt (BOS added)");
  cli::add_text(gp, "--chat", o->chat, "a user message, formatted as a chat");
  gp.require_option(1);
  gen.add_option("--max-tokens", o->max_tokens, "tokens to generate")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  add_sampling(gen, *o);
  return {&gen, [o] {
            ChatOptions co;
            if (!chat_options(*o, co)) return 2;
            const bool raw = o->raw->count() > 0;
            Engine eng(o->eo);
            GenRequest rq;
            const std::string text = raw ? o->prompt : format_chat(one_message(*o, o->chat), co);
            rq.prompt = eng.tokenizer().encode(text);
            if (raw && eng.arch() == "dsv4") rq.prompt.insert(rq.prompt.begin(), 0);  // BOS
            rq.max_tokens = o->max_tokens;
            rq.sampling = o->sp;
            rq.speculative = o->drafts;
            const GenStats st = eng.generate(rq, [](const std::string& p, int32_t) { return print_piece(p); });
            print_piece("\n");
            log_stats(st);
            return st.error.empty() ? 0 : 1;
          }};
}

Subcommand add_chat(CLI::App& app) {
  auto o = std::make_shared<GenOptions>();
  CLI::App& chat = *app.add_subcommand("chat", "interactive multi-turn chat");
  o->engine_cli = std::make_unique<EngineCli>(chat, o->eo);
  chat.add_option("--max-tokens", o->max_tokens, "tokens to generate per turn")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  add_sampling(chat, *o);
  return {&chat, [o] {
            ChatOptions co;
            if (!chat_options(*o, co)) return 2;
            Engine eng(o->eo);
            std::vector<ChatMessage> msgs;
            if (!o->system.empty()) msgs.push_back({"system", o->system});
            std::string line;
            for (;;) {
              print_piece("\n>>> ");
              if (!std::getline(std::cin, line)) break;
              if (line.empty()) continue;
              msgs.push_back({"user", line});
              GenRequest rq;
              eng.chat_request(rq, msgs,
                               co);  // prompt + snapshot at the end of the history (prefix cache across turns)
              rq.max_tokens = o->max_tokens;
              rq.sampling = o->sp;
              rq.speculative = o->drafts;
              std::string out;
              const GenStats st = eng.generate(rq, [&](const std::string& p, int32_t) {
                out += p;
                return print_piece(p);
              });
              print_piece("\n");
              log_stats(st);
              ParsedCompletion pc = parse_completion(out, co.thinking);
              ChatMessage am;
              am.role = "assistant";
              am.content = pc.content;
              am.reasoning_content = pc.reasoning;
              msgs.push_back(am);
            }
            return 0;
          }};
}

}  // namespace xeno::tool
