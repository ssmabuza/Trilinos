/*
// Copyright 2002 - 2008, 2010, 2011 National Technology Engineering
// Solutions of Sandia, LLC (NTESS). Under the terms of Contract
// DE-NA0003525 with NTESS, the U.S. Government retains certain rights
// in this software.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
// 
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
// 
//     * Redistributions in binary form must reproduce the above
//       copyright notice, this list of conditions and the following
//       disclaimer in the documentation and/or other materials provided
//       with the distribution.
// 
//     * Neither the name of NTESS nor the names of its contributors
//       may be used to endorse or promote products derived from this
//       software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// 
 */

#include "stk_util/diag/Platform.hpp"
#include "stk_util/diag/SlibDiagWriter.hpp"  // for dendl, slibout
#include "stk_util/environment/Env.hpp"      // IWYU pragma: keep
#include "stk_util/util/FeatureTest.hpp"     // for SIERRA_HEAP_INFO, SIERRA_MEMORY_INFO
#include "stk_util/util/Writer.hpp"          // for operator<<, Writer, dendl
#include "stk_util/util/Writer_fwd.hpp"      // for LOG_MEMORY
#ifdef _MSC_VER
#include <io.h>
#include <process.h>
#ifndef F_OK
#define F_OK 0
#endif
#ifndef R_OK
#define R_OK 4
#endif
#else
#include <pwd.h>                             // for getpwuid, passwd
#include <unistd.h>                          // for access, getdomainname, geteuid, gethostname
#endif
#include <cstdlib>                           // for getenv
#include <cstring>                           // for strlen
#include <fstream>

#if defined(__GNUC__)
  #include <sys/time.h>
  #include <sys/resource.h>

  #ifndef __APPLE__
    #include <malloc.h>                          // for mallinfo
  #else
    #include <sys/malloc.h>
  #endif

#elif defined(__PGI)
  #include <malloc.h>
  #include <sys/time.h>
  #include <sys/resource.h>
#endif

#if defined(_MSC_VER)
#elif defined(__IBMC__) || defined(__IBMCPP__)
  #include <sys/utsname.h>
  #include <sys/time.h>
  #include <sys/resource.h>
  #include <netdb.h>
#else
  #include <sys/utsname.h>                     // for uname, utsname
  #include <sys/time.h>
  #include <netdb.h>
#endif

namespace sierra {
namespace Env {

void
startup_preparallel_platform()
{}

void
get_heap_info(
  size_t &		heap_size,
  size_t &		largest_free)
{
  heap_size = 0;
  largest_free = 0;

#if defined(SIERRA_HEAP_INFO)

#if defined(__linux__) && ! defined(__IBMCPP__)
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
    // mallinfo2 is available
    struct mallinfo2 minfo = mallinfo2();
#else
    // Fallback to mallinfo
    struct mallinfo minfo = mallinfo();
#endif
  heap_size = minfo.uordblks + minfo.hblkhd;
  largest_free = minfo.fordblks;

  slibout.m(Slib::LOG_MEMORY) << "size_t size " << sizeof(size_t)*8 << " bits"
                              << ", heap size " << heap_size
                              << ", arena " << static_cast<size_t>(minfo.arena)
			      << ", ordblks " << minfo.ordblks
			      << ", smblks " << minfo.smblks
			      << ", hblks " << minfo.hblks
			      << ", hblkhd " << static_cast<size_t>(minfo.hblkhd)
			      << ", usmblks " << minfo.usmblks
			      << ", fsmblks " << minfo.fsmblks
			      << ", uordblks " << static_cast<size_t>(minfo.uordblks)
			      << ", fordblks " << static_cast<size_t>(minfo.fordblks)
			      << ", keepcost " << minfo.keepcost << Diag::dendl;
#endif

#endif // defined(SIERRA_HEAP_INFO)
}

void
get_memory_info(
  size_t &		memory_usage,
  size_t &		faults)
{
  memory_usage = 0;
  faults = 0;

#if defined(SIERRA_MEMORY_INFO)

#if defined(__linux__)
  std::ifstream proc("/proc/self/stat", std::ios_base::in|std::ios_base::binary);
  if (proc) {

    std::string s("");
    int i=-1;
    for (i = 0; i < 11; ++i)
      proc >> s;

    proc >> faults;
    ++i;

    for (; i < 22; ++i)
      proc >> s;

    proc >> memory_usage;
    ++i;
  }
# endif

#endif // defined(SIERRA_MEMORY_INFO)
}

std::string
hostname()
{
#ifdef _MSC_VER
  const char* name = std::getenv("COMPUTERNAME");
  return name ? std::string(name) : std::string("unknown");
#else
  char buf[255];
  ::gethostname(buf, sizeof(buf));
  return std::string(buf);
#endif
}

std::string
domainname()
{
  std::string domain(".");
#ifndef _MSC_VER
  char buf[255];

  int errCode = ::getdomainname(buf, sizeof(buf));
  if (!errCode && ::strlen(buf)) {
    domain += buf;
  }
#endif
  return domain;
}

namespace {

std::string get_env_user()
{
  char* env_user = std::getenv("USER");
  if (env_user) {
    std::string str_env_user(env_user);
    if (!str_env_user.empty()) {
      return str_env_user;
    }
  }
  return std::string("unknown");
}

}

std::string
username()
{
  std::string env_user_name = get_env_user();
#if defined(_MSC_VER)
  if (env_user_name != "unknown") return env_user_name;
  const char* win_user = std::getenv("USERNAME");
  return win_user ? std::string(win_user) : std::string("unknown");
#elif defined(__CRAYXT_COMPUTE_LINUX_TARGET)
  std::string user_name(get_param("username"));

  if (user_name.empty()) {
    return env_user_name;
  }

  return user_name;
#else
  struct passwd *user_info = ::getpwuid(::geteuid());
  std::string user_name = (user_info ? user_info->pw_name : "unknown");

  if (user_name == "unknown") {
    return env_user_name;
  }

  return user_name;
#endif
}

std::string
hardware()
{
#ifdef _MSC_VER
  return "x86_64";
#else
  struct utsname	uts_name;

  uname(&uts_name);

  return uts_name.machine;
#endif
}

std::string
osname()
{
#ifdef _MSC_VER
  return "Windows";
#else
  struct utsname	uts_name;

  uname(&uts_name);

  return uts_name.sysname;
#endif
}

std::string
osversion()
{
#ifdef _MSC_VER
  return "Windows";
#else
  struct utsname	uts_name;

  uname(&uts_name);

  return uts_name.release;
#endif
}

int pid()
{
#ifdef _MSC_VER
  return _getpid();
#else
  return ::getpid();
#endif
}

int pgrp()
{
#ifdef _MSC_VER
  return _getpid();
#else
  return ::getpgrp();
#endif
}

bool
path_access( const std::string & name, int mode)
{
#ifdef _MSC_VER
  return !name.empty() && _access(name.c_str(), mode) == 0;
#else
  return !name.empty() && ::access(name.c_str(), mode) == 0;
#endif
}

bool
path_exists(const std::string&	name)
{
  return path_access(name, F_OK);
}

bool
path_read_access(const std::string& name)
{
  return path_access(name, R_OK);
}

} // namespace Env
} // namespace sierra

