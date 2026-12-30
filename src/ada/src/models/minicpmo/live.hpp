// src/models/minicpmo/live.hpp - MiniCPM-o's live conversation as the server and xolotl-ada-omni run it.
//   put:  'o' a new conversation: a line of name=value with tabs between them (voice=FILE seed temperature above listen wait agent think detail motion), then
//             the system prompt. With agent=1 it calls tools: the prompt then has a second part behind a form feed, the task and the tools, which
//             stands behind the voice's recording (0x1E in either part: the text on its two sides is tokenized apart).
//         'a' sound, FP32 mono 16 kHz, any length
//         'p' a picture: i32 width, i32 height, 8-bit RGB; it is seen every second until the next one, 0 x 0 takes it away.
//             With motion=1 send several a second: the first is the second's picture, up to four of the others go on a sheet beside it
//         't' of a tool: "started ID", "result ID" or "note", a line end and the text. IDs are the engine's, call_1 on.
//         'i' stops the turn it is speaking    'c' ends the conversation
//   say:  'j' one JSON object with an `event`: open, second, call (id, text), thought (text), refused, closed or error (text)
//         's' sound, FP32 mono 24 kHz
#pragma once

#include "xolotl/model/live.hpp"

#include <memory>
#include <string>

namespace xolotl::models::minicpmo {

/// Loads the small models on `ask.device`. Null with `err`.
std::unique_ptr<model::Live> make_live(const model::LiveRequest& ask, std::string& err);

}  // namespace xolotl::models::minicpmo
