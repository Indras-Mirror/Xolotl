#include "serve.hpp"
#include "doctor.hpp"

#include "xolotl/log.hpp"
#include "xolotl/platform/file.hpp"
#include "xolotl/platform/process.hpp"
#include "xolotl/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace xolotl::program::cli {

bool read_server_args(int argc, char** argv, ServerArgs& out) {
    bool have_model = false;
    const std::string tag = std::string("xolotl ") + (argc >= 2 ? argv[1] : "serve");
    // the working directory changes before the server starts: the paths it reads must not depend on it
    auto path_arg = [&](const char* flag, const std::string& path) {
        std::string real;
        if (xolotl::platform::absolute_path(path, real)) {
            out.args.insert(out.args.end(), {flag, real});
            return;
        }
        const bool model = std::strcmp(flag, "--model") == 0;
        out.problems.push_back("the path '" + path + "' (" + flag + ") cannot be made absolute: give the path of " +
                               (model ? "a .xolotl model file" : "a xolotl_config.json"));
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        // the `--config=FILE` and `--model=FILE` spellings take the same path handling as the two-word forms
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        const bool takes_value = a == "--python" || a == "--model" || a == "--config";
        if (takes_value && i + 1 >= argc) {
            xolotl::log::error(tag.c_str(), "%s needs a value", a.c_str());
            return false;
        }
        if (const char* v = joined("--model")) { path_arg("--model", v); have_model = true; }
        else if (const char* v = joined("--config")) path_arg("--config", v);
        else if (a == "--python") out.python = value();
        else if (a == "--model") { path_arg("--model", value()); have_model = true; }
        else if (a == "--config") path_arg("--config", value());
        // only the first argument can be MODEL.xolotl; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { path_arg("--model", a); have_model = true; }
        else out.args.push_back(a);
    }
    return true;
}

/// `xolotl serve --config FILE` or `xolotl serve MODEL.xolotl [--python PY] [server args...]`: runs the Python server
/// over this binary.  The server gets `--engine-bin` and the arguments with their model and config paths made absolute;
/// a MODEL.xolotl argument stands for `--model MODEL.xolotl`. The checks of `xolotl doctor` run first, and a problem
/// stops it with their lines. Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    if (argc <= 2) {
        xolotl::log::error("xolotl", "usage: xolotl-mistral serve --config FILE | MODEL.xolotl [--python PY] [server args...]");
        return 2;
    }
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    const std::string exe = xolotl::platform::module_path();
    if (exe.empty()) { xolotl::log::error("xolotl serve", "cannot find this binary"); return 1; }
    const std::string src_dir = xolotl::platform::install_root();
    if (src_dir.empty()) { xolotl::log::error("xolotl serve", "cannot find the directory above this binary"); return 1; }
    if (sa.python.empty()) sa.python = xolotl::platform::python_interpreter(src_dir);
    if (xolotl::platform::set_working_dir(src_dir) != 0) {
        xolotl::log::error("xolotl serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    // a request for the server's help needs nothing of the machine
    bool help = false;
    for (const std::string& a : sa.args) help = help || a == "--help" || a == "-h";
    if (!help && !run_checks("xolotl serve", exe, src_dir, sa, /*quiet=*/true)) return 1;
    std::vector<std::string> args = {sa.python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), sa.args.begin(), sa.args.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    xolotl::platform::exec_replacing(args);
    xolotl::log::error("xolotl serve", "cannot run %s: %s", sa.python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace xolotl::program::cli
