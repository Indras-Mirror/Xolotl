// src/models/minicpmo/picture.hpp - a picture of a text request as MiniCPM-o reads it: whole at about 448 x 448, and a larger one also cut into up to nine
// parts of about that size each, so that small things stay readable.
#pragma once

#include "models/minicpmo/sight.hpp"
#include "xolotl/model/image_sheet.hpp"

#include <functional>

namespace xolotl::models::minicpmo {

struct Cut {
    int cols = 0, lines = 0;   // 0 x 0: not cut
    Sight::Size part;          // what each part is read at
};
/// How a w x h picture is cut.
Cut cut(int w, int h, int most = 9);

/// An 8-bit RGB picture through the eyes, cut into at most `most` parts (1: only whole): the block of rows model::ImageSheet describes, the marks' rows zero.
/// `between`: called before each part.
bool read_picture(Sight& eyes, const uint8_t* rgb, Sight::Size size, int width, std::vector<float>& rows, model::ImageSheet& sheet, std::string& err,
                  int most = 9, const std::function<void()>& between = {});

/// Two to four frames of one size on one picture with black lines between them, as the release puts the frames of a second together: four as 2 x 2, two or
/// three in the row or column that comes nearer to a square. `size`: a frame's, then the sheet's.
std::vector<uint8_t> sheet_of(const std::vector<const uint8_t*>& frames, Sight::Size& size);

}  // namespace xolotl::models::minicpmo
