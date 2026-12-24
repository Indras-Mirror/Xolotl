#pragma once

#include "xolotl/core/checkpoint_transfer.hpp"
#include "xolotl/core/conversation_cache.hpp"
#include "xolotl/core/conversation_stream.hpp"
#include "xolotl/models/qwen4exp/decode/layer.hpp"
#include "xolotl/models/qwen4exp/decode/session.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace xolotl::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                             size_t* full_segments = nullptr, std::vector<size_t>* segments = nullptr);
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr,
                          ConversationSegmentPool* pool = nullptr, bool compact_growth = false);
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error, bool compact_growth = false);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error);
// The same with the payload's sizes (k, v, k scales, v scales, pooled rows) given apart: an image whose K/V was left
// where a disk read found it carries the shapes only.
bool conversation_kv_validate(const ConversationKv& image, const std::array<uint64_t, 5>& payload,
                              const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                              std::string& error);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error);
// The K/V a save would copy, as readers of the state's own buffers (no copy now).  Caller synchronizes the device; the
// state stays unchanged while `out` is read, on the thread and device of this call.
bool conversation_kv_source(ConversationKvSource& out, const QsaState& state, const ModelGeometry& g, int64_t upto,
                            bool include_index, std::string& error);
// `base` with the bytes of its pages [first, last), `page_bytes` each, read from a ring that keeps them apart: page p
// at `ring + (p % ring_pages) * pitch`, device memory copied out on the calling thread.
ConversationBytes conversation_bytes_over_ring(ConversationBytes base, const void* ring, uint64_t page_bytes,
                                               uint64_t pitch, int64_t ring_pages, int64_t first, int64_t last);
// A restore of every layer at once from K/V left where a disk read found it: layer j of `kv` goes into
// `targets[j]`, each piece copied as it arrives.  Caller synchronizes the device before; a failure may leave the
// states partly written.
struct ConversationKvTarget {
    const QsaState* state = nullptr;
    bool include_index = true;
};
bool conversation_kv_restore(ConversationKvRead& kv, const std::vector<ConversationKvTarget>& targets,
                             const ModelGeometry& g, int64_t upto, std::string& error);
// The K/V up to `upto` of `from` into `to` (the same layout) without a host copy: what a save of `from` and a
// restore of it into `to` leave there.
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto,
                          bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve: `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
/// Overwrites the running state of layers [layer_lo, layer_hi) in a whole-model checkpoint with `part`'s, a session
/// that holds those layers (another card's share of a prompt read).  The caller has synchronized `part`'s device.
bool conversation_checkpoint_save_layers(ConversationCheckpoint& checkpoint, const SessionState& part,
                                         const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi, std::string& error);
/// The bytes of one checkpoint of this session's carve: what its host parts add up to, and the size of the device buffer
/// a deferred save snapshots into.
size_t conversation_checkpoint_bytes(const SessionState& session, const ModelGeometry& g);
/// The same for a session of layers [layer_lo, layer_hi) as session_init carves it (its PLE history included), from the
/// geometry alone: what a start sizes beside its expert cache and --gpu-plan counts.
size_t conversation_checkpoint_bytes(const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi);
/// A server's running state carries a head before these parts: the PLE hash's last tokens and the pictures it names.
inline constexpr int kRunningMaxImages = 4096;
inline constexpr size_t kRunningHeadBytes = 3 * sizeof(int32_t) + (size_t) kRunningMaxImages * 4 * sizeof(int32_t);
/// The same save with the host copy off the caller's critical path (xolotl/core/checkpoint_transfer.hpp): the checkpoint's
/// bytes are valid only once the deferral has finished.  Without a deferral buffer it is a plain save.
bool conversation_checkpoint_save_deferred(CheckpointDeferral& deferral, ConversationCheckpoint& checkpoint,
                                           const SessionState& session, const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error);

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
// With `kv`, the image's K/V was left where a disk read found it (ConversationStore::load): validate checks its
// sizes and restore reads it into the session's buffers.  A failed read is a transfer failure.
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error,
                                    const ConversationKvRead* kv = nullptr);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error,
                                                   ConversationKvRead* kv = nullptr);
// What a save would capture, left where it is: the tokens, pictures and checkpoints by reference (what `view` refers
// to outlives `out`), the running state and the K/V as readers of the session's buffers, for a write to the disk tier
// a buffer at a time.  Synchronizes the device; the session's state stays unchanged while `out` is read, on the
// thread and device of this call.
bool conversation_snapshot_source(ConversationSource& out, const ConversationView& view, const SessionState& session,
                                  const ModelGeometry& g, const QsaState* draft, std::string& error);

} // namespace xolotl::core
