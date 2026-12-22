// include/xolotl/model/kv_formats.hpp - the KV cache formats a model accepts for --kv, declared once in its adapter.
//
// The list is in order, the default first. The adapter's flag validation, the engine's --gpu-plan answer (which the server
// lists on the model's /v1/models row) and the bench's choice of a community format all read it.
#pragma once

#include <optional>
#include <string>
#include <vector>

namespace xolotl::model {

struct KvFormat {
    const char* name;
    bool experimental = false;
};

/// The accepted formats, default first; empty for a model that takes no --kv.
using KvFormats = std::vector<KvFormat>;

/// The default format: the first of the list ("" for an empty list).
std::string kv_default(const KvFormats& formats);

/// Whether `value` is one of the formats.
bool kv_accepts(const KvFormats& formats, const std::string& value);

/// A given --kv checked against the list; an empty value is not given and passes. A refused value ends with the generic
/// invalid-value error naming the accepted values (default first, experimental ones marked), exit code 2.
std::optional<int> check_kv(const KvFormats& formats, const std::string& value, const char* area);

/// The error line's text for a refused value: `--kv X: invalid value; accepted: fp16 (default), int8, k8v5 (experimental)`.
std::string kv_refusal(const KvFormats& formats, const std::string& value);

/// The list as the JSON object `{"supported":[...],"default":"...","experimental":[...]}` the plan answer and /v1/models
/// carry; empty for a model that takes no --kv.
std::string kv_formats_json(const KvFormats& formats);

}  // namespace xolotl::model
