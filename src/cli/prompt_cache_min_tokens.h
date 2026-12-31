#pragma once
// The minimum complete prompt size eligible for the prefix cache, in tokens.
#include <cstdint>

#include "cli/flags.h"

namespace cli::serve {

// The command-line value wins over the environment. An unset or empty environment value is the default, zero.
inline uint32_t resolve_prompt_cache_min_tokens(const cli::flags::Arg<uint32_t>& flag, const char* environment) {
  if (flag.given) return flag.value;
  if (environment == nullptr || *environment == '\0') return 0;
  return cli::flags::parse_u32("B70_PROMPT_CACHE_MIN_TOKENS", environment);
}

}  // namespace cli::serve
