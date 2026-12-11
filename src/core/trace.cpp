#include "core/trace.h"

#include <pthread.h>

#include <cstdio>

namespace xeno::trace {

void name_thread(const char* name, int group) {
  char os_name[16];  // the kernel's limit, terminator included
  snprintf(os_name, sizeof os_name, "%s", name);
  pthread_setname_np(pthread_self(), os_name);
#ifdef TRACY_ENABLE
  tracy::SetThreadNameWithHint(name, group);
#else
  (void)group;
#endif
}

}  // namespace xeno::trace
