#!/bin/bash
# Build xolotl-lfm3's two helper programs against a llama.cpp checkout with LFM3 support (upstream f3586e6 or later,
# built with its default CMake so build/bin has libmtmd + libllama + ggml).  They run as separate processes so
# libmtmd's shared ggml never meets the engine's own vendored ggml.
#   tools/lfm3/build-helpers.sh ~/llama.cpp
#   -> build-xolotl/xolotl-lfm3-vision (images, audio, video in) and build-xolotl/xolotl-lfm3-speech (speech out)
# The helpers run on the cards llama.cpp was built for; its default is only the card in this PC. For every NVIDIA
# card from the 20 series up (so speech can sit on a second card beside a big model), configure it with
#   cmake -B build-anycard ... "-DCMAKE_CUDA_ARCHITECTURES=75-virtual;80-virtual;86-real;89-real;90-virtual;120-virtual"
# and point this script at that build:  LFM3_BUILD=build-anycard tools/lfm3/build-helpers.sh ~/llama.cpp
set -euo pipefail
L=${1:?usage: build-helpers.sh <llama.cpp checkout>}
cd "$(dirname "$0")/../.."
B="$L/${LFM3_BUILD:-build}/bin"
O=${LFM3_OUT:-build-xolotl}
mkdir -p "$O"
F=(-O2 -std=c++17 -Itools/vision -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd"
   -L"$B" -lmtmd -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$B")
g++ tools/vision/strata_vision.cpp "${F[@]}" -o "$O"/xolotl-lfm3-vision
g++ tools/lfm3/lfm3_speech.cpp "${F[@]}" -o "$O"/xolotl-lfm3-speech
g++ tools/lfm3/lfm3_ref_dump.cpp -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" -L"$B" -lllama \
    -Wl,-rpath,"$B" -o "$O"/lfm3_ref_dump
echo "built $O/xolotl-lfm3-vision, xolotl-lfm3-speech, lfm3_ref_dump"
