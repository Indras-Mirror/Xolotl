// include/xolotl/platform/process.hpp - starting a child and stopping one, so Win32 stays out of the engine.
//
// The engine wants two shapes. `exec_replacing` is what `xolotl serve` does: the child takes this process's place,
// and this one is gone when the child ends. `spawn_and_wait` is what a tool that runs a child to completion and
// keeps its own process wants. A caller that starts the child itself - because it is wiring the child's standard
// descriptors to pipes it owns - gets `Child` plus the wait/stop calls and the signal helpers, which is the Ctrl+C
// shape a bench run already uses: one child of record, terminated with the run.
//
// There is no process-stats reading here. Windows has none to move: the engine's stall report reads /proc and says
// nothing there today, so a wrapper would be new behaviour rather than the same behaviour spelled portably.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::platform {

/// Quotes one argument for a platform that takes one command line rather than a vector: backslashes before a quote
/// are doubled, a run of backslashes before the closing quote is doubled, and anything with a space or a quote is
/// wrapped. Linux hands arguments as a vector and needs no quoting, but the function is built there too so a call
/// site can keep one spelling.
std::string quote_arg(const std::string& arg);

/// A child process this process started, as far as waiting for it and stopping it goes. The caller fills it in from
/// whatever it started the child with; `handle` is the process handle where the OS has one and is unused elsewhere.
struct Child {
    int64_t id = -1;          ///< the process id, on both platforms
    void* handle = nullptr;   ///< where the OS names the child by a handle
};

/// A child whose standard input and output are pipes this process holds, and whose standard error goes to a file:
/// the shape of a program driven over a line protocol. `in_fd` writes to the child's input, `out_fd` reads its
/// output; both are descriptors the CRT can read and write in binary mode, and `close_fd` closes either.
struct PipedChild {
    Child child;
    int in_fd = -1;
    int out_fd = -1;
};

/// Starts `argv` (argv[0] is the program path) with its standard input and output piped to this process and its
/// standard error written to the file at `stderr_path`, which is created or truncated and can be read while the child
/// runs. The ends this process does not use are not inherited, so a closed end is seen as such on the other side.
/// False with `err` filled in when something could not be set up.
bool spawn_piped(const std::vector<std::string>& argv, const std::string& stderr_path, PipedChild& out,
                 std::string& err);

/// Writes all of `n` bytes to a pipe descriptor, over short writes and interrupted calls. False when the other end is
/// gone.
bool pipe_write_all(int fd, const void* data, size_t n);

/// Reads up to `n` bytes from a pipe descriptor, restarting an interrupted call. The bytes read; 0 at the end of the
/// stream; -1 on failure.
int64_t pipe_read(int fd, void* dst, size_t n);

/// Whether `pipe_read` on the descriptor would return at once (bytes, the end of the stream or an error), waiting at
/// most `timeout_ms`. A descriptor that cannot be waited on counts as ready.
bool pipe_wait_readable(int fd, int timeout_ms);

/// Waits for the child to end. `timeout_ms` of 0 only asks whether it already has, -1 waits as long as it takes.
/// Returns the child's exit code, or -1 when it is still running at the timeout. A child stopped by a signal
/// reports 128 + the signal number, which is how a shell spells it. Linux has reaped the child when this returns a
/// code; Windows leaves the handle until `child_close`.
int child_wait(Child& c, int timeout_ms);

/// A diagnostic for a status from `child_wait`, or empty when no status was obtained.
std::string child_exit_diagnostic(int status);

/// Stops a child that will not end by itself. It is still a child until it is waited on.
void child_terminate(Child& c);

/// Lets go of what the Child holds. Safe to call twice.
void child_close(Child& c);

/// Terminates this process immediately with exit status `code`, bypassing C++ static destructors, `atexit` handlers,
/// and (on Windows) `LdrShutdownProcess` / `DllMain(DLL_PROCESS_DETACH)`. MSVC UCRT `std::_Exit` calls `ExitProcess`,
/// which runs `DllMain` on loaded CUDA/WDDM DLLs after abruptly killing sibling threads and can deadlock the process
/// into an unkillable kernel zombie; `TerminateProcess(GetCurrentProcess(), code)` avoids loader/driver teardown while
/// still delivering `code` cleanly to the parent.
[[noreturn]] void hard_exit(int code) noexcept;

/// Names the child a stop signal should end (the run's engine), or says there is none.
void set_stop_child(const Child& c);
void clear_stop_child();

/// Installs the handler that ends that child and leaves with 130, for SIGINT and SIGTERM. A handler installed here
/// replaces the caller's own, so install it once, at the start of a run.
void install_child_stop_signals();

/// Makes a closed pipe surface as a failed write rather than ending the process. There is no SIGPIPE to ignore on
/// Windows, so this says nothing there.
void ignore_broken_pipe();

/// Installs handlers for unhandled C++ exceptions (`std::set_terminate`) and fatal OS faults (access violation,
/// stack overflow, illegal instruction, integer divide by zero, page fault) so a dying engine writes a single
/// `xolotl crash: error: ...` line with the fault kind, address and `xolotl::core::progress()` stage before exiting.
void install_crash_handler();

/// A fatal handler has claimed the crash report. Background guards must leave the exit to that handler.
bool crash_in_progress() noexcept;

/// Sets an environment variable of this process, which a child started from it inherits. The two platforms spell the
/// call differently; neither keeps a value that is already there, so a caller that means "only when unset" asks
/// `getenv` first.
void set_env(const std::string& name, const std::string& value);

/// Runs `argv` (argv[0] is the program, found on PATH as execvp finds it) to completion in a child process and
/// returns the child's exit code. -1 when the child could not be started, with errno set: ENOENT for a program that
/// is not there, EINVAL for an empty argv.
int spawn_and_wait(const std::vector<std::string>& argv);

/// Gives `argv` this process's place. It does not return when it works. -1 with errno set when the program cannot
/// be run, which is the caller's message. Linux replaces the process; Windows has no exec, so the child is run,
/// waited on, and this process ends with the child's exit code - which is what makes a wrapper's exit status mean
/// what the child's did.
int exec_replacing(const std::vector<std::string>& argv);

}  // namespace xolotl::platform
