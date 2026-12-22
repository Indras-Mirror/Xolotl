#pragma once

#include <string>
#include <vector>

namespace basalt::program::cli {

/// What `basalt serve` and `basalt doctor` read from their command line (argv[2] on).
struct ServerArgs {
    std::string python;                  ///< --python; empty for the interpreter `basalt serve` defaults to
    std::vector<std::string> args;       ///< the server's arguments, the model and config paths made absolute
    std::vector<std::string> problems;   ///< a --model or --config path that cannot be made absolute, with the fix
};

/// Reads argv[2..]: `--config FILE`, `--model FILE` (or a first bare MODEL.basalt), `--python PY` and the server's own
/// arguments. A path that cannot be made absolute (an empty one) is left out of `args` and named in `problems`; whether the file is there is serve/doctor.py's check. False after an error line for
/// a malformed command line (an option without its value).
bool read_server_args(int argc, char** argv, ServerArgs& out);

int serve_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli
