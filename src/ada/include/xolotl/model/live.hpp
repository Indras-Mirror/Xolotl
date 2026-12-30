// xolotl/model/live.hpp - a conversation in sound and pictures that runs beside the text requests on one session of the loaded model.
#pragma once

#include "xolotl/model/adapter.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace xolotl::model {

/// The small models around a core. Made before the core is loaded (the core's memory plan then counts what they left), joined to it by attach().
class Live {
public:
    virtual ~Live() = default;
    /// What it says: 'j' a JSON object, 's' sound. Called in step(), and in put() when a message is refused.
    using Say = std::function<void(char kind, const void* data, size_t bytes)>;
    /// `session`: loaded with keep_hidden, for this conversation alone. Runs every kernel once.
    virtual Result attach(ModelSession& session, const ModelDesc& desc, int device, int64_t context, const std::string& pack, Say say) = 0;
    /// A message from outside; the kinds are the model's. Any thread.
    virtual void put(char kind, std::vector<uint8_t>&& bytes) = 0;
    /// Whether step() has work. Any thread.
    virtual bool due() = 0;
    /// Whether a conversation runs. Any thread.
    virtual bool on() const = 0;
    /// The next message, or at most one second of the conversation. On the thread that runs the model, between its windows.
    virtual void step() = 0;
    /// The rate of the sound it says, and whether it takes pictures.
    virtual int sample_rate() const = 0;
    virtual bool sees() const = 0;
    /// A text request's picture through the same eyes, as ModelSession::encode_image (its grid may be an ImageSheet's), and the tokens of the sheet's
    /// marks (LoadRequest::sheet_marks). On the thread that runs the model; `between` is called while it works, so that the conversation gets its seconds.
    virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid,
                                const std::function<void()>& between) {
        (void) data, (void) bytes, (void) rows, (void) n_rows, (void) grid, (void) between;
        return {Status::NotImplemented, "this model takes no images"};
    }
    virtual std::vector<int32_t> sheet_marks() const { return {}; }
    /// A text request's video file through the same eyes and ears: `fps` pictures a second (0: the model's own rate), at most `most`, a longer video spread
    /// evenly. `sound`: a file of its sound at 16 kHz, mono, FP32 ("": none). `put` takes the records in the prompt's order, each picture and then the sound
    /// from its moment to the next picture's (false: stop, with the writer's error).
    struct Film {
        int picture_rows = 0;               ///< of every picture
        std::vector<double> times;          ///< each picture's moment in seconds
        std::vector<int> sound_rows;        ///< the rows of the sound behind each picture, 0: no record; empty without sound
    };
    virtual bool reads_video() const { return false; }
    virtual Result encode_video(const std::string& path, const std::string& sound, double fps, int most,
                                const std::function<bool(const std::vector<float>& rows, int n, ImageGrid grid)>& put, Film& film,
                                const std::function<void()>& between) {
        (void) path, (void) sound, (void) fps, (void) most, (void) put, (void) film, (void) between;
        return {Status::NotImplemented, "this model reads no video"};
    }
    /// A text request's sound file (16 kHz, mono, FP32) through the same ears: `rows` its rows, ten a second, `n_rows` how many.
    virtual bool hears_audio() const { return false; }
    virtual Result encode_audio(const std::string& sound, std::vector<float>& rows, int& n_rows, const std::function<void()>& between) {
        (void) sound, (void) rows, (void) n_rows, (void) between;
        return {Status::NotImplemented, "this model reads no audio"};
    }
};

/// What the start asks of it.
struct LiveRequest {
    std::string senses, voice;   ///< files: the small models, the speaker it starts with
    int device = 0;              ///< the card they stand on
    bool see = true;
};

}  // namespace xolotl::model
