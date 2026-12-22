// src/model/kv_formats.cpp - see xolotl/model/kv_formats.hpp.
#include "xolotl/model/kv_formats.hpp"

#include "xolotl/log.hpp"

namespace xolotl::model {

std::string kv_default(const KvFormats& formats) { return formats.empty() ? std::string() : std::string(formats.front().name); }

bool kv_accepts(const KvFormats& formats, const std::string& value) {
    for (const KvFormat& f : formats)
        if (value == f.name) return true;
    return false;
}

std::string kv_refusal(const KvFormats& formats, const std::string& value) {
    std::string out = "--kv " + value + ": invalid value; accepted: ";
    for (size_t i = 0; i < formats.size(); ++i) {
        if (i != 0) out += ", ";
        out += formats[i].name;
        if (i == 0) out += " (default)";
        if (formats[i].experimental) out += " (experimental)";
    }
    return out;
}

std::optional<int> check_kv(const KvFormats& formats, const std::string& value, const char* area) {
    if (value.empty() || kv_accepts(formats, value)) return std::nullopt;
    xolotl::log::error(area, "%s", kv_refusal(formats, value).c_str());
    return 2;
}

std::string kv_formats_json(const KvFormats& formats) {
    if (formats.empty()) return {};
    std::string supported, experimental;
    for (const KvFormat& f : formats) {
        supported += (supported.empty() ? "\"" : ",\"") + std::string(f.name) + "\"";
        if (f.experimental) experimental += (experimental.empty() ? "\"" : ",\"") + std::string(f.name) + "\"";
    }
    return "{\"supported\":[" + supported + "],\"default\":\"" + kv_default(formats) + "\",\"experimental\":[" + experimental + "]}";
}

}  // namespace xolotl::model
