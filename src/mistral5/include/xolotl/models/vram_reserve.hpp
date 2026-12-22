// include/xolotl/models/vram_reserve.hpp - every model's default `--vram-reserve-mib`, in one place.
//
// The reserve is the VRAM the main card leaves free. A model that leaves its late allocations (graphs, scratch, a
// window's buffers) out of its own memory plan covers them here; each entry says what its value is for. A value given
// on the command line replaces the default on every model (program/flag_rules.hpp, resolve_vram_reserve), and a floor
// a model needs (the platform's, GLM's pass footprint) raises either one. The `docs` text is the entry's wording in the
// `vram-reserve-mib` row of docs/configuration/index.md; tests/models/vram_reserve_test.cpp keeps the two equal.
#pragma once

namespace xolotl::models {

struct VramReserveDefault {
    const char* arch;        ///< the model's architecture name
    int mib;                 ///< the default on one card
    int split_card_mib;      ///< the default a card takes when the model runs over several cards
    const char* covers;      ///< what the reserve is for on this model
    const char* docs;        ///< the entry's text in the docs row (empty: the default is 0 and the row does not list it)
};

/// The default a start with `cards` cards takes.
constexpr int default_vram_reserve_mib(const VramReserveDefault& d, int cards) { return cards > 1 ? d.split_card_mib : d.mib; }

inline constexpr VramReserveDefault kQwen4expReserve = {
    "qwen4exp", 700, 700,
    "the graphs, the hit scratch and the head, which the expert cache auto-size leaves out of its plan",
    "700 on Flash-Next, which lowers it to 300 on a card with too few slots"};

/// Qwen4-35B-A3B's shape (kA3bShape) on a driver that fails an allocation past the end of the card.
inline constexpr VramReserveDefault kQwen4A3bReserve = {
    "qwen4exp-a3b", 544, 544,
    "the graphs, the hit scratch and the head beside an expert cache that already counts what loads after it, where a "
    "full card fails an allocation; a driver that pages device memory keeps qwen4exp's",
    "544 on Qwen4-35B-A3B (700 on Windows and WSL2, which page device memory), also lowered to 300 on a card with too few slots"};

/// The reserve an unset value shrinks to on a card the default leaves too few expert slots (qwen4exp).
inline constexpr int kQwen4expSmallCardReserveMib = 300;

inline constexpr VramReserveDefault kHy4flashReserve = {
    "hy4flash", 1536, 512,
    "the 41-layer graph capture, `dfly` and the `mmq` prefill scratch on one card; on a layer split each card runs half "
    "the layers and only the head card runs the drafter, so a card takes a third of it",
    "1536 on Hy4-flash with one card, 512 a card on a split"};

inline constexpr VramReserveDefault kGemma4Reserve = {
    "gemma4", 1024, 1024,
    "the card's spare: the graphs and scratch allocated after the plan, and the vision modules' load",
    "1 GiB on Gemma 4, Inkling-2-Mini and Muse Glimmer 1.5"};

inline constexpr VramReserveDefault kInkling2Reserve = {
    "inkling2", 1024, 1024,
    "the card's spare the spill and the sessions are sized against, beside the plan's own graphs",
    "1 GiB on Gemma 4, Inkling-2-Mini and Muse Glimmer 1.5"};

inline constexpr VramReserveDefault kMuseglimmerReserve = {
    "museglimmer", 1024, 1024,
    "the card's spare: the graphs and scratch allocated after the plan",
    "1 GiB on Gemma 4, Inkling-2-Mini and Muse Glimmer 1.5"};

inline constexpr VramReserveDefault kGlm5nextReserve = {
    "glm5next", 0, 0,
    "nothing beyond the floor: the pass's footprint and its scratch are counted by the model's own floor", ""};

inline constexpr VramReserveDefault kDeepseek41Reserve = {
    "deepseek41", 0, 0, "nothing: the model's plan counts what it allocates", ""};

inline constexpr VramReserveDefault kErnie55Reserve = {
    "ernie55", 0, 0, "nothing: the model's plan counts what it allocates", ""};

inline constexpr VramReserveDefault kMistral5Reserve = {
    "mistral5", 512, 512,
    "the room the expert tier never grows into: the kernels loaded at their first launch, the prompt products' pools and "
    "the graphs",
    "512 MiB on Mistral 5 Nano"};

inline constexpr VramReserveDefault kQwen35Reserve = {
    "qwen35", 0, 0, "nothing: the model's plan counts what it allocates", ""};

/// Every entry, in the order the docs row lists them.
inline constexpr const VramReserveDefault* kVramReserveDefaults[] = {
    &kQwen4expReserve, &kQwen4A3bReserve, &kGemma4Reserve, &kInkling2Reserve, &kMuseglimmerReserve, &kHy4flashReserve,
    &kGlm5nextReserve, &kDeepseek41Reserve, &kErnie55Reserve, &kMistral5Reserve, &kQwen35Reserve};

}  // namespace xolotl::models
