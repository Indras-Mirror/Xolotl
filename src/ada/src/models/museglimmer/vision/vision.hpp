// src/models/museglimmer/vision/vision.hpp - Muse Glimmer image and video input: the release's preprocessing (transformers'
// MuseGlimmerImageProcessor and MuseGlimmerVideoProcessor) and the tower's shape from the pack.
//
// A picture is composited over white when it has transparency (Pillow's alpha_composite), resized with torchvision's LANCZOS
// (antialiased, on uint8, the CPU kernel's 16-bit fixed-point weights, the width first) to the patch grid smart_resize
// picks: whole 28-pixel cells, at most `max_tokens` of them, the aspect ratio kept as near as whole cells allow (small
// pictures are scaled up). Values are (v - 127.5) / 127.5. Every cell of 2 x 2 patches of 14 pixels becomes one row of the
// text model's width; a picture's rows stand in for its <|patch|> tokens. A video is read as Meta's vLLM port reads it:
// sampled at `fps` frames a second (at most `max_frames`, an even count), each frame resized with Pillow's LANCZOS to whole
// cells of 28 x pool pixels, at most `max_frame_tokens` of them (pool = sqrt(video_compression_ratio)), and each pair of
// frames read as one group: a 2-frame patch per 14 x 14 square. After the tower's last norm each pool x pool square of a
// group's patches is averaged, so a cell of the video plan is one row.
#pragma once

#include "xolotl/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer::vision {

/// The tower's shape (the pack's museglimmer.vision.* keys) and what the text side gives it.
struct Geometry {
    bool bf16 = false;   // a GGUF vision tower widened during conversion
    int layers = 0, width = 0, ff = 0, heads = 0, patch = 14, merge = 2, temporal = 2, grid = 32, proj_hidden = 0;
    int text_width = 0;
    float eps = 1e-5f, theta = 1e4f, text_eps = 1e-5f;
    std::vector<bool> full;          ///< per layer: full attention over the frame (else 32 x 32-patch windows)
    int max_image_tokens = 4096, max_frame_tokens = 256, video_max_frames = 600;
    int video_pool = 1;              ///< sqrt(video_compression_ratio): a video group's patches averaged pool x pool
    double video_fps = 2.0;
    int head_dim() const { return heads ? width / heads : 0; }
    int cell() const { return patch * merge; }
    int video_cell() const { return cell() * video_pool; }
    /// The patches of the largest frame the encoder reads: a picture of max_image_tokens cells or a video frame.
    int max_patches() const { return std::max(max_image_tokens * merge * merge, max_frame_tokens * video_cell() * video_cell() / (patch * patch)); }
};

/// The tower's geometry from the pack's gguf_kv; false with `err` when it has none or one the engine does not run.
bool read_geometry(const core::Json& kv, int text_width, float text_eps, Geometry& g, std::string& err);

/// A picture or video frame as the encoder reads it: `rows` x `cols` cells (of 2 x 2 patches for a picture, of 2 pool x 2 pool
/// patches for a video frame), each one row into the text.
struct ImagePlan {
    int rows = 0, cols = 0;
    int w(int cell = 28) const { return cols * cell; }
    int h(int cell = 28) const { return rows * cell; }
    int cells() const { return rows * cols; }
    int patches() const { return cells() * 4; }
};

/// smart_resize (transformers' and vLLM's) for a w x h picture, cells of `cell` pixels and at most `max_cells` of them, its
/// ties settled as Python's set order settles them.
ImagePlan plan_image(int w, int h, int max_cells, int cell = 28);
/// A video frame's plan: vLLM's _smart_resize(h, w, 28 x pool, max_video_frame_tokens).
ImagePlan plan_video(int w, int h, const Geometry& g);

struct Rgb {
    int w = 0, h = 0;
    std::vector<uint8_t> px;   ///< interleaved, w * h * 3
};

/// The picture over white where `alpha` (w * h values, or empty) is below 255, as Pillow's alpha_composite computes it.
void composite_white(Rgb& img, const std::vector<uint8_t>& alpha);

/// The two LANCZOS resizes the release's runtimes use (antialiased, uint8, the width first): torchvision's CPU kernel (int16
/// weights at the largest precision that fits), which transformers' image processor runs, and Pillow's (Image.resize, 22-bit
/// weights), which vLLM's port runs on video frames.
enum class Lanczos { Torchvision, Pillow };

/// The LANCZOS resize of `src` to ow x oh; the same picture when the size is its own.
Rgb resize_lanczos(const Rgb& src, int ow, int oh, Lanczos kind = Lanczos::Torchvision);

/// The processor's patch rows of one frame pair (or a picture, `b` null: its frame in both slots): [gh * gw][1176], rows in
/// raster order of 14-pixel patches, each (frame, channel, row, column), values (v - 127.5) / 127.5. For tests and the
/// reference: the encoder cuts the same rows on the card.
void patch_rows(const Rgb& a, const Rgb* b, std::vector<float>& out);

/// The window order of a gh x gw frame (the reference's get_vision_window_index for 32 x 32-patch windows): order[i] is the
/// raster index of the i-th row, `windows` each window's row count (empty windows dropped).
void window_order(int gh, int gw, int window, std::vector<int32_t>& order, std::vector<int>& windows);

/// The source frames a video of `total` frames at `src_fps` (0 or less: 24) is read at: vLLM's _sample_video_indices
/// (float64 linspace, truncated).
std::vector<int64_t> sample_frames(int64_t total, double src_fps, double fps, int max_frames, int temporal = 2);
/// The frames a second a video is sampled at: `asked` (a request's fps), or the pack's video_fps when it names none (0).
double sample_rate(double asked, const Geometry& g);

/// The text of one video in the prompt around its groups' <|video|> runs: "Time: t.ts" before each group, the groups
/// apart by <|vid_frame_separator|>. `times` the timestamp of each group's first frame. For the serve side's tests.
std::string group_label(double t);

}  // namespace xolotl::models::museglimmer::vision
