// src/models/deepseek41/prompt_record.hpp - XOLOTL_PROMPT_RECORD=<dir>: what a drafter for this model is trained on, a file per prompt
// chunk. For every row: its token, the drafter's input features (the mean of the four hyper-connection streams that enter each target
// layer), the state the output matrix reads, and the experts every layer chose. Off (null) without the variable; a read that records
// runs every row through all layers.
//
// <dir>/<number>.rec: Head, tokens int32 [T], features bf16 [n_feat][T][n_embd], last bf16 [T][n_embd], experts int16 [n_layers][T][k].
// tools/draft_train reads them. The rows are this model's own: with its quantized experts, its ablation and its caches.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace xolotl::models::deepseek41 {

class PromptRecord {
public:
    /// Null when the variable is unset; throws nothing: a folder that cannot be written is said in the log and records nothing.
    static std::unique_ptr<PromptRecord> from_env(int n_embd, int n_layers, int k);

    /// The layers whose inputs are features, in the drafter's order.
    static constexpr int kTarget[3] = {37, 38, 39};
    static int slot(int layer);

    void begin(const int32_t* tokens, int T, int64_t pos0);
    /// `rows` (device) [T][n_embd] once `stream` has written them; feature `slot`, or the last state for slot 3.
    void rows(int slot, const float* rows, void* stream);
    /// `ids` (device) [T][k] of `layer`.
    void experts(int layer, const int32_t* ids, void* stream);
    /// Writes the chunk's file.
    void end();

private:
    struct Head {
        char magic[8] = {'X', 'O', 'L', 'P', 'R', 'E', 'C', '1'};
        int32_t T = 0, n_embd = 0, n_feat = 3, n_layers = 0, k = 0, reserved = 0;
        int64_t pos0 = 0;
    };
    std::string dir_;
    Head h_;
    int64_t next_ = 0;
    std::vector<int32_t> tokens_, ids_;
    std::vector<float> f32_;
    std::vector<uint16_t> bf16_;
    std::vector<int16_t> experts_;
};

/// XOLOTL_STATE_MEANS=FILE:OPEN,CLOSE[,TAIL]: what steers a model towards the end of its thinking. Over every prompt read, the sums of the
/// state that enters each layer (the mean of the four streams), of the thinking tokens between the token ids OPEN and CLOSE, in two
/// classes: the last TAIL (48) before CLOSE and the rest. A prompt without both ids, or read in two chunks, is left out. FILE after every
/// prompt: "STM1", int32 n_embd, n_layers, float64 tokens of the rest, of the tail, then float64 [2][n_layers][n_embd] sums, [2][n_layers] norms.
class StateMeans {
public:
    /// The run's one collector (null: off): a prompt path is made anew for a request, the sums go on over all of them.
    static StateMeans* from_env(int n_embd, int n_layers);
    /// Whether this prompt counts.
    bool begin(const int32_t* tokens, int T);
    void rows(int layer, const float* rows, void* stream);
    void end();

private:
    std::string file_;
    int32_t n_embd_ = 0, n_layers_ = 0, open_ = -1, close_ = -1;
    int tail_ = 48, T_ = 0, a_ = 0, b_ = 0;   ///< the prompt's thinking tokens [a, b)
    double tokens_[2] = {};
    std::vector<double> sums_, norms_;
    std::vector<float> f32_;
};

}  // namespace xolotl::models::deepseek41
