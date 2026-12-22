#pragma once
// The .xolotl model file: one file holds everything the engine, the server and the vision sidecar load.
//
// Layout (little-endian):
//   [0, 64 KiB)          FileHeader, then n_sections SectionEntry records (the table fits in the first 64 KiB)
//   every section        starts at a multiple of kSectionAlign, so it can be mapped, read with O_DIRECT and
//                        backed by huge pages; the bytes between sections are zero
//
// A pack too large for one file (Hugging Face caps a file at 500 GB) comes in parts, NAME-01.xolotl, NAME-02.xolotl, ...;
// a pack that fits in one file is NAME.xolotl and is a one-part pack.  Part 1 holds the whole section table: each
// entry names the part that holds the section (`part`, from 0) and the offset inside that part's file, and a table of
// the other parts (size and pack id) follows the section table.  Every other part starts with its own header (its
// index in `part`, the same `pack_id`, a table of its own sections) and is refused as `--model`.  A section is never
// split across files.  `pack_id` is the SHA-256 of the section table (names, parts, offsets, sizes, hashes) and is
// zero in a one-file pack, in either version.  Every pack written now is version 3; version 2 packs (one file) still read.  An
// engine that reads version 2 only refuses a version 3 pack as a newer format.
//
// A section's bytes are opaque to the container; what each one holds is listed below.  Text sections are UTF-8.
// tools/model_file.py is the Python side of this layout and must stay byte-compatible with it.
//
// Sections (version 2; docs/xolotl-file-changelog.md lists what each version holds):
//   meta                     JSON: format/version, model name, the source GGUF metadata the engine and the server read
//                            (`gguf_kv`, with the sampling defaults as general.sampling.*), the type, shape, size and
//                            offset in `gguf` of every source tensor (`tensors`), provenance (source files, sizes,
//                            sha256) and the license / attribution text
//   tokenizer/<file>         the tokenizer directory's files (tokenizer.json, vocab.json, merges.txt,
//                            token_type.json, chat_template.jinja)
//   dense                    the dense weight pool
//   dense.index              its tensor index (text, first line "# dense index v3")
//   experts                  the routed experts' blobs
//   experts.layout           their per-layer layout (text, first line "# experts v3"; offsets relative to `experts`)
//   gguf                     every non-expert tensor of the source GGUFs (token_embd.weight,
//                            per_layer_token_embd.weight, ...), raw bytes, each starting at a multiple of
//                            kTensorAlign within the section; meta.tensors[name].offset is relative to the section
//   engram                   an Engram table alone, rows of 256 values (IQ4_NL, Q5_K, Q6_K, MXFP4 or MXFP8);
//                            meta.engram has the geometry (type_id, row_values, row_bytes)
//   mtp/dense, mtp/dense.index, mtp/experts, mtp/draft_vocab
//                            the drafter (the files of an mtp runtime directory)
//   hc8                      the 8-bit copies of the hyper-connection matrices (model_file.hpp), required
//   dspark/gguf              a DSpark drafter GGUF, whole; optional, meta.dspark records it
//   vision/mmproj            the vision projector GGUF, whole
//   vision/<name>            anything else the vision sidecar reads
#include <cstdint>

namespace xolotl::core {

constexpr char kModelMagic[8] = {'X', 'O', 'L', 'O', 'T', 'L', 'M', 'F'};
constexpr char kModelMagicBasalt[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};   ///< read too: a pack Basalt's converter wrote
constexpr uint32_t kModelVersion = 3;         ///< what a writer writes, one file or parts
constexpr uint32_t kModelVersionV2 = 2;       ///< read too: a pack of one file, never parts
constexpr uint64_t kSectionAlign = 2ull << 20;
constexpr uint64_t kHeaderBytes = 64ull << 10;
constexpr uint64_t kTensorAlign = 4096;

struct FileHeader {
    char magic[8];           ///< kModelMagic
    uint32_t version;        ///< kModelVersion, or kModelVersionV2 (extra_parts is 0)
    uint32_t n_sections;
    uint64_t file_bytes;     ///< this whole file, for a truncation check
    uint8_t part;            ///< this file's index in the pack, from 0 (0 for a one-file pack)
    uint8_t extra_parts;     ///< the files after the first (0 for a one-file pack)
    uint8_t reserved[6];
    uint8_t pack_id[32];     ///< identifies the pack across its parts; zero for a one-file pack
};
static_assert(sizeof(FileHeader) == 64);

struct SectionEntry {
    char name[64];           ///< NUL-padded
    uint64_t offset;         ///< from the start of the file, a multiple of kSectionAlign
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;            ///< the part (file) that holds the section, from 0; `offset` is inside that file
    uint8_t reserved[15];
};
static_assert(sizeof(SectionEntry) == 128);

/// Part 1 only: one record per later part, after the section table (extra_parts of them, parts 2, 3, ...).
struct PartEntry {
    uint64_t bytes;          ///< that part's file size
    uint8_t pack_id[32];     ///< the pack_id its header carries
};
static_assert(sizeof(PartEntry) == 40);

constexpr uint32_t kMaxSections = (uint32_t) ((kHeaderBytes - sizeof(FileHeader)) / sizeof(SectionEntry));
constexpr uint32_t kMaxParts = 99;   ///< two digits in the file names

}  // namespace xolotl::core
