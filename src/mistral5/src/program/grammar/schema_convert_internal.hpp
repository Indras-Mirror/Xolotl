// src/program/grammar/schema_convert_internal.hpp - the SchemaNode -> GBNF converter's private state and the rule builders it uses. See schema_internal.hpp.
#pragma once

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "schema_internal.hpp"

namespace basalt::program::grammar {

namespace schema_convert_detail {

inline std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) o += sep;
        o += v[i];
    }
    return o;
}

inline std::string repeat(const std::string& s, size_t n) {
    std::string r;
    for (size_t i = 0; i < n; ++i) r += s;
    return r;
}

std::vector<uint32_t> utf8_points(const std::string& s);

const char* const kSpaceRule = "| \" \" | \"\\n\"{1,2} [ \\t]{0,20}";

struct BuiltinRule {
    std::string content;
    std::vector<std::string> deps;
};

const int kMaxPatternDepth = 100;

// A trie over the code points of a set of strings.
struct Trie {
    struct Node {
        std::map<uint32_t, size_t> children;
        int32_t pattern = -1;
    };
    std::vector<Node> nodes;
    int32_t n_patterns = 0;

    explicit Trie(const std::vector<std::string>& words) {
        nodes.emplace_back();
        for (const auto& w : words) {
            size_t cur = 0;
            for (uint32_t ch : utf8_points(w)) {
                auto it = nodes[cur].children.find(ch);
                if (it == nodes[cur].children.end()) {
                    nodes.emplace_back();
                    size_t child = nodes.size() - 1;
                    nodes[cur].children[ch] = child;
                    cur = child;
                } else {
                    cur = it->second;
                }
            }
            if (nodes[cur].pattern < 0) nodes[cur].pattern = n_patterns++;
        }
    }
};

// thrown when the pattern is a valid regex with no grammar equivalent
struct unsupported_pattern : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// thrown when the pattern is not a valid regex
struct invalid_pattern : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string sanitize(const std::string& in);
std::string build_repetition(const std::string& item_rule, int min_items, int max_items,
                             const std::string& separator_rule = "");
void build_min_max_int(bool has_min, int64_t min_value, bool has_max, int64_t max_value, std::stringstream& out, int decimals_left = 16);
const std::unordered_map<std::string, BuiltinRule>& primitive_rules();
const std::unordered_map<std::string, BuiltinRule>& string_format_rules();
bool is_reserved_name(const std::string& name);
bool non_literal(char c);
bool escaped_in_regexps_but_not_in_literals(char c);
size_t gbnf_escape_length(const std::string& pattern, size_t pos);
std::string gbnf_escape_ctl(const std::string& s);
std::string cpt_to_utf8(uint32_t c);

}  // namespace schema_convert_detail
using namespace schema_convert_detail;

struct SchemaConverter::Impl {
    bool dotall;
    std::map<std::string, std::string> rules;
    std::unordered_map<const SchemaNode*, std::string> ref_rule_names;
    std::unordered_set<std::string> reserved_ref_names;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    std::vector<uint32_t> excl_tag_pts;
    std::string excl_string_rule, excl_string1_rule, excl_object_rule, excl_array_rule, excl_value_rule;

    explicit Impl(bool d) : dotall(d) { rules["space"] = kSpaceRule; }

    static bool is_excl_prim_name(const std::string& name) {
        return name == "string" || name == "object" || name == "array" || name == "value";
    }
    // schema_convert.cpp
    static std::string class_hex_escape(uint32_t cp);
    void set_excluded_string_tag(const std::string& tag);
    std::string ensure_excl_string(bool nonempty);
    std::string excl_prim(const std::string& name);
    std::string add_rule(const std::string& name, const std::string& rule);
    std::string add_primitive(const std::string& name, const BuiltinRule& rule);
    std::string prim(const std::string& name);
    std::string generate_union_rule(const std::string& name, const std::vector<SchemaPtr>& alt_schemas);
    std::string visit_pattern(const std::string& pattern, const std::string& name);
    // schema_convert_pattern.cpp
    std::string pattern_to_rule(const std::string& pattern, const std::string& name);
    std::string not_strings(const std::vector<std::string>& strings);
    std::string resolve_ref(const SchemaNode& schema);
    // schema_convert_visit.cpp
    std::string build_object_rule(const std::vector<std::pair<std::string, const SchemaNode*>>& properties,
                                  const std::unordered_set<std::string>& required, const std::string& name,
                                  const SchemaNode* additional_properties, bool in_order = false,
                                  bool any_order = false);

    static std::string generate_constant_rule(const JsonValue& value) { return gbnf_format_literal(value.dump()); }
    std::string visit_primitive(const std::string& rule_name, const std::string& type);
    std::string visit_all_of(const SchemaNode& schema, const std::string& name, const std::string& rule_name);
    std::string visit(const SchemaNode& schema, const std::string& name);
};

}  // namespace basalt::program::grammar
