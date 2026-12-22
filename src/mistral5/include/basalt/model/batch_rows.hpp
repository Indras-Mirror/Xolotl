// include/basalt/model/batch_rows.hpp - the rows a model's batch windows hold, from the slots a start runs.
#pragma once

namespace basalt::model {

/// The rows of a model's batch windows for `slots` slots (--max-running): every slot's whole draft window of `window` rows
/// side by side, at most `cap` (the model's widest batch window; a round of more rows runs several windows). Every model
/// that batches sizes its batch-window buffers from this, so a start pays for the slots it runs.
constexpr int batch_window_rows(int slots, int window, int cap) {
    const int r = (slots > 1 ? slots : 1) * window;
    return r < cap ? r : cap;
}

}  // namespace basalt::model
