// cpp-httplib as the server uses it. The engine holds more than FD_SETSIZE file descriptors before the listener opens
// its socket (Engram tables, io_uring rings, the pack), so httplib must wait with poll(), not select(): every
// translation unit that includes httplib includes it through here, so that all of them agree.
#pragma once
#define CPPHTTPLIB_USE_POLL
#include <cpp-httplib/httplib.h>
