// src/models/museglimmer/vision/encoder.hpp - the Muse Glimmer image encoder on the model's card, as the session drives it.
#pragma once

#include "xolotl/vision/encoder_region.hpp"
#include "models/museglimmer/vision/vision.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::models::museglimmer::vision {

/// A pack tensor's type id, absolute file offset and bytes; false when the pack has none of that name.
using TensorFind = std::function<bool(const std::string& name, int& type, uint64_t& offset, uint64_t& bytes)>;

/// --vision dynamic: the tower's weights (v.*) staged once in page-locked RAM; it holds no VRAM at rest. A request's pictures
/// open one device region (the tower's global weights, two layers streamed through it, the fc1 weights widened to BF16 for
/// the layer in hand, and the work buffers for the largest picture), its room lent by the model (set_lender); `release`
/// gives the region back and the lender its room. The MXFP8 products run on the FP8 block-scaled tensor cores with the rows
/// rounded to MXFP8 per 32 values (W8A8, as the release is served), fc1 with BF16 rows (W4A16), the adapter and projection
/// on BF16 weights and rows; the residual stream is fp32.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Reads the pack's v.* tensors (from `fd`) into page-locked RAM.
    bool stage(const Geometry& g, int fd, const TensorFind& find, std::string& err);
    bool staged() const { return impl_ != nullptr; }
    const Geometry& geometry() const;
    void set_lender(xolotl::vision::RegionLender lender);
    /// Model-owned allocation of region_bytes() bytes, borrowed exclusively between open and release.
    void set_workspace(uint8_t* workspace);
    uint64_t weights_bytes() const;
    /// The device bytes of the region for a picture of `cells` cells (default the largest picture).
    uint64_t region_bytes(int cells = 0) const;

    /// A picture file's rows [cells][text width] (cells in raster order); opens the region when none is open.
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err);
    /// The rows of one frame pair (a video group; `b` the second frame) or one picture (`b` null), both already at a plan's
    /// size (whole cells of 28 x `pool` pixels, at most the largest frame's). After ln_post each `pool` x `pool` square of
    /// patches is averaged (fp32, vLLM's _pool_video_features) before the 2 x 2 shuffle: a cell is one row. `shuffled`
    /// (diagnostic, may be null): the adapter's input rows [cells][4 x width] (bf16 values) as well.
    bool run(const Rgb& a, const Rgb* b, int pool, std::vector<float>& rows, std::string& err, std::vector<float>* shuffled = nullptr);
    /// A video's sampled frames (`n` frames of w x h, RGB, in time order) a two-frame group at a time, each pair resized
    /// with Pillow's LANCZOS to the video plan (plan_video; an odd last frame paired with itself) and pooled by the
    /// geometry's video_pool: `group(rows, n)` takes each group's rows (false: stop). `per_group` the rows of a group.
    bool encode_frames(const std::vector<uint8_t>& frames, int n, int w, int h,
                       const std::function<bool(const std::vector<float>&, int)>& group, int& per_group, std::string& err);
    /// The region goes back to the driver and its room to the lender.
    void release();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// The device bytes of the region for a picture of `cells` cells (0: the largest picture), from the geometry alone.
uint64_t region_bytes(const Geometry& g, int cells = 0);

}  // namespace xolotl::models::museglimmer::vision
