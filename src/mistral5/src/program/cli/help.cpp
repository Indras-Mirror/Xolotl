#include "help.hpp"

#include "xolotl/log.hpp"

namespace xolotl::program::cli {

void usage() {
    xolotl::log::raw_text("xolotl serve --config FILE [--python PY] [server args...]\n"
                 "xolotl serve MODEL.xolotl [--python PY] [server args...]\n"
                 "    runs the Python server (serve/) over this binary: the server reads its options and the engine flags\n"
                 "    from the config file and the command line (the model is the config's or MODEL.xolotl, which stands\n"
                 "    for --model); --python defaults to .venv/bin/python in the source tree, else python3 (on Windows\n"
                 "    .venv/Scripts/python.exe, else python); the other arguments go to the server.  It runs in the source\n"
                 "    tree; --model and --config paths are made absolute.  It runs the checks of xolotl doctor first and\n"
                 "    stops with their lines when one fails.\n"
                 "xolotl doctor [--config FILE | MODEL.xolotl] [--python PY] [--json] [--models-dir DIR] [server args...]\n"
                 "    checks what serving needs, one line each: the NVIDIA driver (CUDA 13), a Blackwell GPU, cuBLAS, the\n"
                 "    Python environment against uv.lock, the model files the settings name and the server's port. A\n"
                 "    problem is one error line with its fix; the exit code is 1 when there is one, else 0.  --json writes one\n"
                 "    JSON object to standard output instead (docs/configuration/doctor-json.md); --models-dir names the\n"
                 "    folder whose free disk space it reports when no model file is named\n"
                 "xolotl --version\n"
                 "    prints the engine version\n"
                 "xolotl config check FILE [--json] [--python PY]\n"
                 "    reads a --config file as the server does, without starting it, and names every setting the server\n"
                 "    would refuse (an unknown key, a value that is not valid, an engine flag the binary lacks).  The exit\n"
                 "    code is 0 when the file is fine and 1 when it has errors; --json writes them as one JSON object\n"
                 "xolotl --model FILE.xolotl --tokens \"1,2,3\" [options]\n"
                 "\n"
#include "flag_help.inc"
    );
}

}  // namespace xolotl::program::cli
