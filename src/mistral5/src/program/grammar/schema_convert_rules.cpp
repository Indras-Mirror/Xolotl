// src/program/grammar/schema_convert_rules.cpp - GBNF rule builders: repetition, integer ranges, builtin rules, literals.
#include "schema_convert_internal.hpp"

namespace basalt::program::grammar {

namespace schema_convert_detail {

// Every run of characters that cannot be in a rule name becomes one '-'.
std::string sanitize(const std::string& in) {
    std::string o;
    bool gap = false;
    for (char c : in) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
        if (ok) {
            if (gap) o += '-';
            gap = false;
            o += c;
        } else {
            gap = true;
        }
    }
    if (gap) o += '-';
    return o;
}

std::string build_repetition(const std::string& item_rule, int min_items, int max_items,
                             const std::string& separator_rule) {
    if (min_items < 0 || max_items < 0 || min_items > max_items) {
        throw std::runtime_error("invalid repetition bounds");
    }
    auto has_max = max_items != (std::numeric_limits<int>::max)();

    if (max_items == 0) return "";
    if (min_items == 0 && max_items == 1) return item_rule + "?";

    if (separator_rule.empty()) {
        if (min_items == 1 && !has_max) return item_rule + "+";
        if (min_items == 0 && !has_max) return item_rule + "*";
        return item_rule + "{" + std::to_string(min_items) + "," + (has_max ? std::to_string(max_items) : "") + "}";
    }

    auto result = item_rule + " " +
                  build_repetition("(" + separator_rule + " " + item_rule + ")", min_items == 0 ? 0 : min_items - 1,
                                   has_max ? max_items - 1 : max_items);
    if (min_items == 0) result = "(" + result + ")?";
    return result;
}

}  // namespace schema_convert_detail

namespace {

uint64_t neg_magnitude(int64_t v) {
    return (uint64_t) (-(v + 1)) + 1u;
}

}  // namespace

namespace schema_convert_detail {

void build_min_max_int(bool has_min, int64_t min_value, bool has_max, int64_t max_value, std::stringstream& out, int decimals_left) {

    auto digit_range = [&](char from, char to) {
        out << "[";
        if (from == to) {
            out << from;
        } else {
            out << from << "-" << to;
        }
        out << "]";
    };
    auto more_digits = [&](int min_digits, int max_digits) {
        out << "[0-9]";
        if (min_digits == max_digits && min_digits == 1) return;
        out << "{";
        out << min_digits;
        if (max_digits != min_digits) {
            out << ",";
            if (max_digits != (std::numeric_limits<int>::max)()) out << max_digits;
        }
        out << "}";
    };
    std::function<void(const std::string_view&, const std::string_view&)> uniform_range =
        [&](const std::string_view& from, const std::string_view& to) {
            size_t i = 0;
            while (i < from.length() && i < to.length() && from[i] == to[i]) i++;
            if (i > 0) out << "\"" << from.substr(0, i) << "\"";
            if (i < from.length() && i < to.length()) {
                if (i > 0) out << " ";
                auto sub_len = from.length() - i - 1;
                if (sub_len > 0) {
                    auto from_sub = from.substr(i + 1);
                    auto to_sub = to.substr(i + 1);
                    auto sub_zeros = repeat("0", sub_len);
                    auto sub_nines = repeat("9", sub_len);

                    auto to_reached = false;
                    out << "(";
                    if (from_sub == sub_zeros) {
                        digit_range(from[i], (char) (to[i] - 1));
                        out << " ";
                        more_digits((int) sub_len, (int) sub_len);
                    } else {
                        out << "[" << from[i] << "] ";
                        out << "(";
                        uniform_range(from_sub, sub_nines);
                        out << ")";
                        if (from[i] < to[i] - 1) {
                            out << " | ";
                            if (to_sub == sub_nines) {
                                digit_range((char) (from[i] + 1), to[i]);
                                to_reached = true;
                            } else {
                                digit_range((char) (from[i] + 1), (char) (to[i] - 1));
                            }
                            out << " ";
                            more_digits((int) sub_len, (int) sub_len);
                        }
                    }
                    if (!to_reached) {
                        out << " | ";
                        digit_range(to[i], to[i]);
                        out << " ";
                        uniform_range(sub_zeros, to_sub);
                    }
                    out << ")";
                } else {
                    out << "[" << from[i] << "-" << to[i] << "]";
                }
            }
        };

    auto build_bounded_uint = [&](uint64_t lo, uint64_t hi) {
        auto min_s = std::to_string(lo);
        auto max_s = std::to_string(hi);
        auto min_digits = min_s.length();
        auto max_digits = max_s.length();

        for (auto digits = min_digits; digits < max_digits; digits++) {
            uniform_range(min_s, repeat("9", digits));
            min_s = "1" + repeat("0", digits);
            out << " | ";
        }
        uniform_range(min_s, max_s);
    };

    std::function<void(std::string_view, int, bool)> build_min_digits =
        [&](std::string_view min_s, int rem_decimals, bool top_level) {
            const size_t len = min_s.length();
            const int less_decimals = (std::max)(rem_decimals - 1, 1);
            bool all_zero = true;
            for (char ch : min_s) {
                if (ch != '0') { all_zero = false; break; }
            }
            if (all_zero) {
                if (top_level) {
                    out << "[0] | [1-9] ";
                    more_digits(0, less_decimals);
                } else {
                    more_digits((int) len, rem_decimals);
                }
                return;
            }
            const char c = min_s[0];
            const char range_start = top_level ? '1' : '0';
            if (len == 1) {
                if (c > range_start) {
                    digit_range(range_start, (char) (c - 1));
                    out << " ";
                    more_digits(1, less_decimals);
                    out << " | ";
                }
                digit_range(c, '9');
                out << " ";
                more_digits(0, less_decimals);
                return;
            }
            if (c > range_start) {
                digit_range(range_start, (char) (c - 1));
                out << " ";
                more_digits((int) len, less_decimals);
                out << " | ";
            }
            digit_range(c, c);
            out << " (";
            build_min_digits(min_s.substr(1), less_decimals, /* top_level= */ false);
            out << ")";
            if (c < '9') {
                out << " | ";
                digit_range((char) (c + 1), '9');
                out << " ";
                more_digits((int) len - 1, less_decimals);
            }
        };

    if (has_min && has_max) {
        if (min_value > max_value) throw std::runtime_error("minimum exceeds maximum");
        if (min_value < 0 && max_value < 0) {
            out << "\"-\" (";
            build_bounded_uint(neg_magnitude(max_value), neg_magnitude(min_value));
            out << ")";
            return;
        }
        if (min_value < 0) {
            out << "\"-\" (";
            build_bounded_uint(0, neg_magnitude(min_value));
            out << ") | ";
            build_bounded_uint(0, (uint64_t) max_value);
            return;
        }
        build_bounded_uint((uint64_t) min_value, (uint64_t) max_value);
        return;
    }

    if (has_min) {
        if (min_value < 0) {
            out << "\"-\" (";
            build_bounded_uint(0, neg_magnitude(min_value));
            out << ") | [0] | [1-9] ";
            more_digits(0, decimals_left - 1);
        } else {
            const std::string ms = std::to_string((uint64_t) min_value);
            const int dl = (int) ms.length() >= decimals_left ? (int) ms.length() + 1 : decimals_left;
            build_min_digits(ms, dl, /* top_level= */ true);
        }
        return;
    }

    if (has_max) {
        if (max_value >= 0) {
            out << "\"-\" [1-9] ";
            more_digits(0, (std::max)(decimals_left - 1, 1));
            out << " | ";
            build_bounded_uint(0, (uint64_t) max_value);
        } else {
            const std::string ms = std::to_string(neg_magnitude(max_value));
            const int dl = (int) ms.length() >= decimals_left ? (int) ms.length() + 1 : decimals_left;
            out << "\"-\" (";
            build_min_digits(ms, dl, /* top_level= */ false);
            out << ")";
        }
        return;
    }

    throw std::runtime_error("At least one of min_value or max_value must be set");
}

const std::unordered_map<std::string, BuiltinRule>& primitive_rules() {
    static const std::unordered_map<std::string, BuiltinRule> t = {
        {"boolean", {"(\"true\" | \"false\")", {}}},
        {"decimal-part", {"[0-9]{1,16}", {}}},
        {"integral-part", {"[0] | [1-9] [0-9]{0,15}", {}}},
        {"number", {"(\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)?", {"integral-part", "decimal-part"}}},
        {"integer", {"(\"-\"? integral-part)", {"integral-part"}}},
        {"value", {"object | array | string | number | boolean | null", {"object", "array", "string", "number", "boolean", "null"}}},
        {"object", {"\"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? space \"}\"", {"string", "value"}}},
        {"array", {"\"[\" space ( value (\",\" space value)* )? space \"]\"", {"value"}}},
        {"uuid", {"\"\\\"\" [0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12} \"\\\"\"", {}}},
        {"char", {"[^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})", {}}},
        {"string", {"\"\\\"\" char* \"\\\"\"", {"char"}}},
        {"null", {"\"null\"", {}}},
    };
    return t;
}

const std::unordered_map<std::string, BuiltinRule>& string_format_rules() {
    static const std::unordered_map<std::string, BuiltinRule> t = {
        {"date", {"[0-9]{4} \"-\" ( \"0\" [1-9] | \"1\" [0-2] ) \"-\" ( \"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1] )", {}}},
        {"time", {"([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] ( \".\" [0-9]{3} )? ( \"Z\" | ( \"+\" | \"-\" ) ( [01] [0-9] | \"2\" [0-3] ) \":\" [0-5] [0-9] )", {}}},
        {"date-time", {"date \"T\" time", {"date", "time"}}},
        {"date-string", {"\"\\\"\" date \"\\\"\"", {"date"}}},
        {"time-string", {"\"\\\"\" time \"\\\"\"", {"time"}}},
        {"date-time-string", {"\"\\\"\" date-time \"\\\"\"", {"date-time"}}},
    };
    return t;
}

bool is_reserved_name(const std::string& name) {
    static const std::unordered_set<std::string> reserved = [] {
        std::unordered_set<std::string> s;
        s.insert("root");
        for (const auto& p : primitive_rules()) s.insert(p.first);
        for (const auto& p : string_format_rules()) s.insert(p.first);
        for (const char* k : {"param-string", "param-string-1", "param-object", "param-array", "param-value", "param-str-esc"})
            s.insert(k);
        return s;
    }();
    return reserved.find(name) != reserved.end() || name.rfind("param-str-", 0) == 0;
}

bool non_literal(char c) {
    switch (c) {
        case '|': case '.': case '(': case ')': case '[': case ']': case '{': case '}': case '*': case '+': case '?':
        case '^': case '$':
            return true;
        default:
            return false;
    }
}

bool escaped_in_regexps_but_not_in_literals(char c) {
    switch (c) {
        case '^': case '$': case '.': case '[': case ']': case '(': case ')': case '|': case '{': case '}': case '*':
        case '+': case '?':
            return true;
        default:
            return false;
    }
}

// The length of a backslash escape the GBNF parser understands at `pos`, 0 if it is not one.
size_t gbnf_escape_length(const std::string& pattern, size_t pos) {
    if (pos + 1 >= pattern.length() || pattern[pos] != '\\') return 0;
    size_t n_hex = 0;
    switch (pattern[pos + 1]) {
        case 'x': n_hex = 2; break;
        case 'u': n_hex = 4; break;
        case 'U': n_hex = 8; break;
        case 't': case 'r': case 'n': case '\\': case '"': case '[': case ']': case '-':
            return 2;
        default:
            return 0;
    }
    if (pos + 2 + n_hex > pattern.length()) return 0;
    for (size_t i = pos + 2; i < pos + 2 + n_hex; i++) {
        char h = pattern[i];
        if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return 0;
    }
    return 2 + n_hex;
}

// Bytes below 0x20 and 0x7F as GBNF \xNN escapes; every other byte passes through untouched. A JSON schema can
// carry a raw control byte (a decoded \u0000 escape in a pattern or an enum string), and the grammar parser reads its
// text as a C string: a raw NUL would end the text mid-rule ("unexpected end of input"). The escape names the
// same code point and keeps the grammar text free of control bytes.
std::string gbnf_escape_ctl(const std::string& s) {
    static const char* hexd = "0123456789abcdef";
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        unsigned char v = (unsigned char) c;
        if (v < 0x20 || v == 0x7F) {
            out += "\\x";
            out += hexd[v >> 4];
            out += hexd[v & 0xF];
        } else {
            out += c;
        }
    }
    return out;
}

// UTF-8 code points of `s`; a malformed byte ends the walk.
std::vector<uint32_t> utf8_points(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0 || i + (size_t) len > s.size()) break;
        uint32_t v = len == 1 ? c : c & (0xFFu >> (len + 1));
        bool ok = true;
        for (int k = 1; k < len; ++k) {
            unsigned char d = (unsigned char) s[i + (size_t) k];
            if ((d & 0xC0) != 0x80) { ok = false; break; }
            v = (v << 6) | (d & 0x3F);
        }
        if (!ok) break;
        out.push_back(v);
        i += (size_t) len;
    }
    return out;
}

std::string cpt_to_utf8(uint32_t c) {
    std::string o;
    if (c < 0x80) {
        o += (char) c;
    } else if (c < 0x800) {
        o += (char) (0xC0 | (c >> 6));
        o += (char) (0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        o += (char) (0xE0 | (c >> 12));
        o += (char) (0x80 | ((c >> 6) & 0x3F));
        o += (char) (0x80 | (c & 0x3F));
    } else {
        o += (char) (0xF0 | (c >> 18));
        o += (char) (0x80 | ((c >> 12) & 0x3F));
        o += (char) (0x80 | ((c >> 6) & 0x3F));
        o += (char) (0x80 | (c & 0x3F));
    }
    return o;
}

}  // namespace schema_convert_detail

std::string gbnf_format_literal(const std::string& literal) {
    std::string escaped;
    for (char c : literal) {
        switch (c) {
            case '\r': escaped += "\\r"; break;
            case '\n': escaped += "\\n"; break;
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            default: escaped += gbnf_escape_ctl(std::string(1, c));
        }
    }
    return "\"" + escaped + "\"";
}

}  // namespace basalt::program::grammar
