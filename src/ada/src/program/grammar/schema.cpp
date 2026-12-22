// src/program/grammar/schema.cpp - see schema.hpp. The JSON-schema conversion is a port of llama.cpp's
// json-schema-to-grammar (schema_convert.cpp, json_schema.cpp); this file adds the tool-call and request grammars.
#include "xolotl/program/grammar/schema.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

#include "schema_internal.hpp"

namespace xolotl::program::grammar {

namespace {

using Type = JsonValue::Type;

std::string literal(const std::string& s) { return gbnf_format_literal(s); }

std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); ++i) o += (i ? sep : "") + v[i];
    return o;
}

bool read_json(const std::string& text, JsonValue& v, std::string& err) { return JsonReader::parse(text, v, err); }

// Follows local $ref links ("#/a/b") to the schema they name; null if one does not resolve.
const JsonValue* deref(const JsonValue* root, const JsonValue* s) {
    for (int guard = 0; s && s->is(Type::Object) && guard < 32; ++guard) {
        const JsonValue* r = s->get("$ref");
        if (!r || !r->is(Type::String)) break;
        if (r->s.compare(0, 2, "#/") != 0 || !root) return nullptr;
        const JsonValue* cur = root;
        size_t pos = 2;
        while (cur && pos <= r->s.size()) {
            size_t e = r->s.find('/', pos);
            std::string_view raw = std::string_view(r->s).substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            std::string part;
            if (!json_pointer_unescape(raw, part)) {
                cur = nullptr;
                break;
            }
            if (cur->is(Type::Object)) {
                cur = cur->get(part);
            } else if (cur->is(Type::Array)) {
                size_t idx = 0;
                cur = json_pointer_index(part, cur->items.size(), idx) ? &cur->items[idx] : nullptr;
            } else {
                cur = nullptr;
            }
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        s = cur;
    }
    if (s && s->is(Type::Object)) {
        if (const JsonValue* r = s->get("$ref"); r && r->is(Type::String)) return nullptr;
    }
    return s;
}

}  // namespace

std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err) {
    JsonValue schema;
    if (!read_json(schema_json, schema, err)) return "";
    try {
        return schema_document_to_gbnf(build_schema_document(schema));
    } catch (const std::invalid_argument& e) {
        err = std::string("schema: ") + e.what();
    } catch (const std::runtime_error& e) {
        err = std::string("schema: JSON schema conversion failed:\n") + e.what();
    }
    return "";
}

// ------------------------------------------------------------------------------------------ tool calls

namespace {

// True when the schema is a type that is raw text in a parameter: "string", or a type list naming "string".
bool is_text_type(const JsonValue& t) {
    if (t.is(Type::String)) return t.s == "string";
    return t.is(Type::Array) && std::any_of(t.items.begin(), t.items.end(),
                                            [](const JsonValue& v) { return v.is(Type::String) && v.s == "string"; });
}

// One branch of an anyOf/oneOf/allOf: a plain string (type "string" or a list of string and null, no enum/const/
// structure) or null. `has_text` is set when it can be text.
bool plain_text_branch(const JsonValue* b, bool& has_text) {
    if (!b || !b->is(Type::Object)) return false;
    for (const char* k : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
        if (b->get(k)) return false;
    const JsonValue* t = b->get("type");
    if (!t) return false;
    if (t->is(Type::String)) {
        if (t->s == "string") has_text = true;
        return t->s == "string" || t->s == "null";
    }
    if (!t->is(Type::Array)) return false;
    for (const JsonValue& v : t->items) {
        if (!v.is(Type::String) || (v.s != "string" && v.s != "null")) return false;
        if (v.s == "string") has_text = true;
    }
    return true;
}

// A client may send a schema whose $ref names a $defs entry it dropped (some clients forward properties but not
// $defs). The reference cannot resolve; `true` (the empty schema) stands in for it so the tool stays callable,
// while every other parameter keeps its constraints.
void replace_dangling_refs(JsonValue& node, const JsonValue& root) {
    if (node.is(Type::Object)) {
        const JsonValue* ref = node.get("$ref");
        if (ref && ref->is(Type::String) && !deref(&root, &node)) {
            node = JsonValue();
            node.type = Type::Bool;
            node.b = true;
            return;
        }
        for (auto& m : node.members) replace_dangling_refs(m.second, root);
    } else if (node.is(Type::Array)) {
        for (JsonValue& v : node.items) replace_dangling_refs(v, root);
    }
}

// A parameter written as anyOf/oneOf (or a one-branch allOf) whose every branch is a plain string or null, with at
// least one string: it takes raw text like a string, and `null` is just text it may write.
bool text_union(const JsonValue* ps, const JsonValue* root) {
    if (!ps || !ps->is(Type::Object) || ps->get("type") || ps->get("enum") || ps->get("const") ||
        ps->get("properties") || ps->get("items"))
        return false;
    const JsonValue* u = nullptr;
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        if (const JsonValue* v = ps->get(k)) {
            if (u || !v->is(Type::Array) || v->items.empty()) return false;
            if (k[0] == 'a' && k[1] == 'l' && v->items.size() != 1) return false;
            u = v;
        }
    }
    if (!u) return false;
    bool has_text = false;
    for (const JsonValue& b : u->items)
        if (!plain_text_branch(deref(root, &b), has_text)) return false;
    return has_text;
}

// A union whose every branch is only a type ({"anyOf":[{"type":"number"},{"type":"string"}]}) is the type list it
// spells (["number","string"]), and takes raw text like that list (is_text_type) when one of its types is "string".
// Clients that cannot send type arrays write every type list this way. Any other key in a branch (enum, items, a
// bound) keeps the union a JSON value. The parser decodes the raw text as JSON when it parses.
bool bare_type_union(const JsonValue* ps, const JsonValue* root) {
    if (!ps || !ps->is(Type::Object) || ps->get("type") || ps->get("enum") || ps->get("const") ||
        ps->get("properties") || ps->get("items") || ps->get("allOf"))
        return false;
    const JsonValue* one = ps->get("oneOf");
    const JsonValue* any = ps->get("anyOf");
    if ((one != nullptr) == (any != nullptr)) return false;
    const JsonValue* u = one ? one : any;
    if (!u->is(Type::Array) || u->items.empty()) return false;
    bool has_text = false;
    for (const JsonValue& item : u->items) {
        const JsonValue* b = deref(root, &item);
        if (!b || !b->is(Type::Object)) return false;
        for (const auto& m : b->members)
            if (m.first != "type" && m.first != "title" && m.first != "description") return false;
        const JsonValue* t = b->get("type");
        if (!t) return false;
        if (t->is(Type::String)) {
            if (t->s == "string") has_text = true;
        } else if (t->is(Type::Array) && !t->items.empty()) {
            for (const JsonValue& v : t->items) {
                if (!v.is(Type::String)) return false;
                if (v.s == "string") has_text = true;
            }
        } else {
            return false;
        }
    }
    return has_text;
}

// All remaining JSON alternatives of a string-or-object parameter must be objects: a single opener
// can distinguish an object from the free text without making numeric or array unions ambiguous.
bool only_objects(const JsonValue* ps, const JsonValue* root, int depth = 0) {
    ps = deref(root, ps);
    if (!ps || !ps->is(Type::Object) || depth > 16) return false;
    const JsonValue* t = ps->get("type");
    if (t) return t->is(Type::String) && t->s == "object";
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = ps->get(k)) {
            return u->is(Type::Array) && !u->items.empty() &&
                   std::all_of(u->items.begin(), u->items.end(), [&](const JsonValue& b) {
                       return only_objects(&b, root, depth + 1);
                   });
        }
    }
    return false;
}

// A union of finite string literal branches takes the same raw form as an all-string enum.
std::vector<std::string> string_choice_union(const JsonValue& schema) {
    const JsonValue* one = schema.get("oneOf");
    const JsonValue* any = schema.get("anyOf");
    if ((one != nullptr) == (any != nullptr)) return {};
    const JsonValue* branches = one ? one : any;
    if (!branches->is(Type::Array) || branches->items.empty()) return {};
    for (const auto& m : schema.members)
        if (m.first != "oneOf" && m.first != "anyOf" && m.first != "title" && m.first != "description") return {};

    std::set<std::string> seen;
    std::vector<std::string> choices;
    for (const JsonValue& branch : branches->items) {
        if (!branch.is(Type::Object)) return {};
        for (const auto& m : branch.members)
            if (m.first != "type" && m.first != "enum" && m.first != "const" &&
                m.first != "title" && m.first != "description") return {};
        const JsonValue* type = branch.get("type");
        if (type && (!type->is(Type::String) || type->s != "string")) return {};
        const JsonValue* en = branch.get("enum");
        const JsonValue* cn = branch.get("const");
        if ((en != nullptr) == (cn != nullptr) || (en && (!en->is(Type::Array) || en->items.empty()))) return {};
        auto add = [&](const JsonValue& v) {
            // Keep choices that need escaping out of the raw parameter form.
            if (!v.is(Type::String) || v.s.empty() || std::any_of(v.s.begin(), v.s.end(), [](unsigned char c) {
                    return c < ' ' || c == 127 || c == '<';
                })) return false;
            if (!seen.insert(v.s).second) return !one;
            choices.push_back(literal(v.s));
            return true;
        };
        if (en) {
            for (const JsonValue& v : en->items)
                if (!add(v)) return {};
        } else if (!add(*cn)) {
            return {};
        }
    }
    return choices;
}

// An allOf whose every branch only checks a string ({"allOf":[{"pattern":"^[a-z]+$"},{"maxLength":300}]}). A string
// under it takes raw text like a plain string, which leaves these checks to the client too. Any other key in a branch
// (const, enum, a bound on a number) keeps the string a JSON value.
bool string_checks(const JsonValue* all) {
    if (!all || !all->is(Type::Array) || all->items.empty()) return false;
    for (const JsonValue& b : all->items) {
        if (!b.is(Type::Object)) return false;
        for (const auto& m : b.members)
            if (m.first != "pattern" && m.first != "minLength" && m.first != "maxLength" && m.first != "format" &&
                m.first != "title" && m.first != "description" &&
                !(m.first == "type" && m.second.is(Type::String) && m.second.s == "string"))
                return false;
    }
    return true;
}

// Splits plain-string branches out of a parameter schema for tool forms whose text and JSON delimiters differ.
// Sets `has_text` when at least one unconstrained string branch is found, and returns true with `out` holding
// the remaining non-text JSON branches (false when no JSON branch remains).
bool split_text_branches(const JsonValue* node, const JsonValue* root, bool& has_text, JsonValue& out,
                         std::set<const JsonValue*>& visiting, int depth) {
    if (!node) return false;
    if (node->is(Type::Bool)) {
        if (!node->b) return false;
        out = *node;
        return true;
    }
    if (!node->is(Type::Object) || depth > 16 || !visiting.insert(node).second) {
        out = *node;
        return true;
    }
    struct Guard {
        std::set<const JsonValue*>& s;
        const JsonValue* p;
        ~Guard() { s.erase(p); }
    } guard{visiting, node};

    if (const JsonValue* ref = node->get("$ref"); ref && ref->is(Type::String)) {
        const JsonValue* target = deref(root, node);
        if (!target) {
            out = *node;
            return true;
        }
        bool sub_text = false;
        JsonValue sub_out;
        const bool sub_rest = split_text_branches(target, root, sub_text, sub_out, visiting, depth + 1);
        if (!sub_text) {
            out = *node;   // keep original $ref untouched (preserves recursive $refs)
            return sub_rest;
        }
        has_text = true;
        if (!sub_rest) return false;
        out = std::move(sub_out);
        return true;
    }

    // A string under an allOf of string checks is text at the top of a parameter. Inside a union it stays a JSON value,
    // as the parser decodes that branch.
    const JsonValue* all = node->get("allOf");
    const bool has_struct = node->get("enum") || node->get("const") || node->get("anyOf") || node->get("oneOf") ||
                            (all && !(depth == 0 && string_checks(all))) || node->get("properties") ||
                            node->get("items");
    if (const JsonValue* ty = node->get("type")) {
        if (ty->is(Type::String)) {
            if (ty->s == "string" && !has_struct) {
                has_text = true;
                return false;
            }
            out = *node;
            return true;
        }
        if (ty->is(Type::Array) && !node->get("enum") && !node->get("const") && !node->get("anyOf") &&
            !node->get("oneOf") && !node->get("allOf")) {
            bool found_str = false;
            std::vector<JsonValue> rest_types;
            for (const JsonValue& v : ty->items) {
                if (v.is(Type::String) && v.s == "string") found_str = true;
                else rest_types.push_back(v);
            }
            if (!found_str) {
                out = *node;
                return true;
            }
            has_text = true;
            if (rest_types.empty()) return false;
            out = *node;
            if (rest_types.size() == 1) {
                out.set("type", std::move(rest_types[0]));
            } else {
                JsonValue arr;
                arr.type = Type::Array;
                arr.items = std::move(rest_types);
                out.set("type", std::move(arr));
            }
            return true;
        }
        out = *node;
        return true;
    }

    if (!node->get("enum") && !node->get("const") && !node->get("properties") && !node->get("items")) {
        // Match json_schema.cpp precedence: oneOf before anyOf, then single-branch allOf wrapper.
        for (const char* k : {"oneOf", "anyOf"}) {
            const JsonValue* u = node->get(k);
            if (!u || !u->is(Type::Array) || u->items.empty()) continue;
            bool any_text = false;
            std::vector<JsonValue> kept;
            for (const JsonValue& b : u->items) {
                JsonValue branch_out;
                if (split_text_branches(&b, root, any_text, branch_out, visiting, depth + 1))
                    kept.push_back(std::move(branch_out));
            }
            if (any_text) has_text = true;
            if (kept.empty()) return false;
            if (kept.size() == 1) {
                out = std::move(kept[0]);
                return true;
            }
            out = *node;
            JsonValue arr;
            arr.type = Type::Array;
            arr.items = std::move(kept);
            out.set(k, std::move(arr));
            return true;
        }
        if (const JsonValue* a = node->get("allOf"); a && a->is(Type::Array) && a->items.size() == 1) {
            return split_text_branches(&a->items[0], root, has_text, out, visiting, depth + 1);
        }
    }

    out = *node;
    return true;
}

// The object variants of a oneOf/anyOf union, nested unions flattened.
void collect_variants(const JsonValue* root, const JsonValue* s, std::vector<const JsonValue*>& out, int depth) {
    s = deref(root, s);
    if (!s || !s->is(Type::Object) || depth > 8) return;
    bool is_union = false;
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = s->get(k); u && u->is(Type::Array)) {
            is_union = true;
            for (const JsonValue& alt : u->items) collect_variants(root, &alt, out, depth + 1);
        }
    }
    const JsonValue* p = s->get("properties");
    if (!is_union && p && p->is(Type::Object)) out.push_back(s);
}

bool string_enum(const JsonValue& s) {
    const JsonValue* e = s.is(Type::Object) ? s.get("enum") : nullptr;
    return e && e->is(Type::Array) &&
           std::all_of(e->items.begin(), e->items.end(), [](const JsonValue& v) { return v.is(Type::String); });
}

JsonValue json_string(const std::string& text) {
    JsonValue v;
    v.type = Type::String;
    v.s = text;
    return v;
}

// Two schemas for one property name in different variants: string enums are united, anything else becomes an anyOf.
JsonValue merge_property(const JsonValue& cur, const JsonValue& add) {
    if (cur.dump() == add.dump()) return cur;
    if (string_enum(cur) && string_enum(add)) {
        JsonValue merged = cur;
        JsonValue en = *cur.get("enum");
        for (const JsonValue& e : add.get("enum")->items) {
            auto same = [&](const JsonValue& x) { return x.s == e.s; };
            if (std::none_of(en.items.begin(), en.items.end(), same)) en.items.push_back(e);
        }
        merged.set("enum", en);
        return merged;
    }
    JsonValue alts;
    alts.type = Type::Array;
    const JsonValue* any = cur.get("anyOf");
    if (any && any->is(Type::Array) && cur.members.size() == 1) alts = *any;
    else alts.items.push_back(cur);
    auto same = [&](const JsonValue& x) { return x.dump() == add.dump(); };
    if (std::none_of(alts.items.begin(), alts.items.end(), same)) alts.items.push_back(add);
    JsonValue merged;
    merged.type = Type::Object;
    merged.set("anyOf", alts);
    return merged;
}

// Parameters sent as a union of objects ({"properties": {}, "oneOf": [...]}, as zod-generated tools do) become one
// object: every property of every variant, and required only what every variant requires (the client still checks
// the variant). False when the parameters are not such a union.
bool flatten_union(const JsonValue* params, JsonValue& out) {
    if (!params || !params->is(Type::Object)) return false;
    if (const JsonValue* p = params->get("properties"); p && p->is(Type::Object) && !p->members.empty()) return false;
    std::vector<const JsonValue*> variants;
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = params->get(k); u && u->is(Type::Array))
            for (const JsonValue& alt : u->items) collect_variants(params, &alt, variants, 0);
    }
    if (variants.empty()) return false;

    JsonValue props;
    props.type = Type::Object;
    std::map<std::string, size_t> required_by;   // property -> number of variants that require it
    for (const JsonValue* v : variants) {
        for (const auto& m : v->get("properties")->members) {
            const JsonValue* r = deref(params, &m.second);
            JsonValue value;
            if (r) value = *r;
            else value.type = Type::Object;
            const JsonValue* cur = props.get(m.first);
            props.set(m.first, cur ? merge_property(*cur, value) : value);
        }
        if (const JsonValue* req = v->get("required"); req && req->is(Type::Array)) {
            for (const JsonValue& n : req->items)
                if (n.is(Type::String)) ++required_by[n.s];
        }
    }

    JsonValue required;
    required.type = Type::Array;
    for (const auto& m : props.members) {
        auto it = required_by.find(m.first);
        if (it != required_by.end() && it->second == variants.size()) required.items.push_back(json_string(m.first));
    }
    out = JsonValue();
    out.type = Type::Object;
    out.set("type", json_string("object"));
    out.set("properties", props);
    out.set("required", required);
    for (const char* k : {"$defs", "definitions"})
        if (const JsonValue* d = params->get(k)) out.set(k, *d);
    return true;
}

void mark_any_order_node(SchemaNode& node) {
    if ((node.kind == SchemaNode::Object || node.kind == SchemaNode::AllOf) && !node.keys_in_order)
        node.keys_any_order = true;
    for (auto& prop : node.properties)
        if (prop.schema) mark_any_order_node(*prop.schema);
    if (node.additional_properties) mark_any_order_node(*node.additional_properties);
    if (node.items) mark_any_order_node(*node.items);
    for (auto& child : node.children)
        if (child) mark_any_order_node(*child);
}

void mark_any_order(SchemaDocument& doc) {
    if (doc.root) mark_any_order_node(*doc.root);
    for (auto& kv : doc.refs)
        if (kv.second) mark_any_order_node(*kv.second);
}

}  // namespace

namespace {
ToolForm g_tool_form;
}

void set_tool_form(const ToolForm& form) { g_tool_form = form; }
const ToolForm& tool_form() { return g_tool_form; }

std::string tool_call_gbnf(const std::string& tools_json, const ToolGrammarOptions& opt, std::string& err) {
    const ToolForm& form = tool_form();
    if (form.call_open.empty()) {
        err = "tools: this model has no tool-call grammar";
        return "";
    }
    JsonValue tools;
    if (!read_json(tools_json, tools, err)) return "";
    if (!tools.is(Type::Array) || tools.items.empty()) {
        err = "tools: expected a non-empty array";
        return "";
    }
    SchemaConverter c;
    if (!form.json_args) c.set_excluded_string_tag(form.text_end);
    std::string text_rule, text_rule_strict, object_text_rule, object_text_rule_strict;
    std::vector<std::string> fns, fn_names;   // fn_names[i]: the name fns[i] calls
    for (size_t ti = 0; ti < tools.items.size(); ++ti) {
        const JsonValue* tool = &tools.items[ti];
        if (const JsonValue* f = tool->is(Type::Object) ? tool->get("function") : nullptr) tool = f;
        const JsonValue* nm = tool->is(Type::Object) ? tool->get("name") : nullptr;
        if (!nm || !nm->is(Type::String) || nm->s.empty()) {
            err = "tools: every tool needs a name";
            return "";
        }
        const JsonValue* params = tool->get("parameters");
        if (!params) params = tool->get("input_schema");
        JsonValue flat;
        if (flatten_union(params, flat)) params = &flat;
        JsonValue fixed;
        if (params && params->is(Type::Object)) {
            fixed = *params;
            replace_dangling_refs(fixed, fixed);
            params = &fixed;
        }
        const JsonValue* props = params && params->is(Type::Object) ? params->get("properties") : nullptr;
        std::set<std::string> required;
        if (const JsonValue* r = params && params->is(Type::Object) ? params->get("required") : nullptr) {
            for (const JsonValue& n : r->items) if (n.is(Type::String)) required.insert(n.s);
        }
        std::string fn_id = "fn" + std::to_string(ti);
        if (form.json_args) {   // one JSON object of the parameter schema (any object when the tool declares none)
            JsonValue any;
            any.type = Type::Object;
            any.set("type", json_string("object"));
            const JsonValue* schema = params && params->is(Type::Object) ? params : &any;
            std::string args;
            try {
                SchemaDocument d = build_schema_document(*schema, nullptr, true);
                if (form.sorted_args && d.root->kind == SchemaNode::Object) {
                    std::stable_sort(d.root->properties.begin(), d.root->properties.end(),
                                     [](const SchemaProperty& a, const SchemaProperty& b) { return a.name < b.name; });
                    d.root->keys_in_order = true;
                }
                // Unsorted tool objects (and nested objects inside sorted_args forms, which only sort top-level keys)
                // accept keys in any order; d.root keeps keys_in_order when sorted_args set it above.
                mark_any_order(d);
                args = c.add_schema(fn_id + "-args", *d.root);
            } catch (const std::exception& e) {
                err = "tools: " + nm->s + ": " + e.what();
                return "";
            }
            std::string mid = form.fn_mid;
            const std::string quoted = json_string(nm->s).dump();
            for (size_t p = mid.find("{name}"); p != std::string::npos; p = mid.find("{name}", p + quoted.size()))
                mid.replace(p, 6, quoted);
            fns.push_back(c.add_rule(fn_id, literal(form.fn_open + nm->s + mid) + " " + args + " " + literal(form.fn_close)));
            fn_names.push_back(nm->s);
            continue;
        }
        const bool split_mids = form.param_mid_text != form.param_mid_value;
        const std::string& tclose = form.param_close_text.empty() ? form.param_close : form.param_close_text;
        std::vector<std::string> req_items, opt_items, req_items_strict;
        struct ParamItem { std::string name, rule; bool req; };
        std::vector<ParamItem> all_items;
        if (props && props->is(Type::Object)) {
            for (const auto& m : props->members) {
                const JsonValue* ps = deref(params, &m.second);
                JsonValue any_schema;   // `true` and a missing target are the empty schema
                if (ps && ps->is(Type::Bool) && !ps->b) {   // `false`: no value is valid
                    if (required.count(m.first)) {
                        err = "tools: " + nm->s + "." + m.first + ": required parameter has the schema false, no value is valid";
                        return "";
                    }
                    continue;
                }
                if (!ps || ps->is(Type::Bool)) {
                    any_schema.type = Type::Object;
                    ps = &any_schema;
                }
                const JsonValue* ty = ps && ps->is(Type::Object) ? ps->get("type") : nullptr;
                const JsonValue* en = ps && ps->is(Type::Object) ? ps->get("enum") : nullptr;
                bool raw = false, mixed_split = false;
                std::string value;
                JsonValue json_rest;
                const JsonValue* json_schema = ps;
                bool typed = ps && ps->is(Type::Object) &&
                             (ps->get("anyOf") || ps->get("oneOf") || ps->get("allOf") || ps->get("const") ||
                              ps->get("properties") || ps->get("items"));
                const auto choices = ps->is(Type::Object) ? string_choice_union(*ps) : std::vector<std::string>{};
                if (en && en->is(Type::Array) && !en->items.empty()) {
                    bool all_str = std::all_of(en->items.begin(), en->items.end(),
                                               [](const JsonValue& v) { return v.is(Type::String); });
                    if (all_str) {
                        std::vector<std::string> vals;
                        for (const JsonValue& v : en->items) vals.push_back(literal(v.s));
                        value = c.add_rule(fn_id + "-" + m.first + "-enum", "(" + join(vals, " | ") + ")");
                        raw = true;
                    }
                } else if (!choices.empty()) {
                    value = c.add_rule(fn_id + "-" + m.first + "-choices", "(" + join(choices, " | ") + ")");
                    raw = true;
                } else if (split_mids) {
                    bool has_text = false;
                    std::set<const JsonValue*> visiting;
                    const bool has_rest = split_text_branches(ps, params, has_text, json_rest, visiting, 0);
                    if (has_text && !has_rest) {
                        raw = true;
                    } else if (has_text && has_rest) {
                        mixed_split = true;
                        json_schema = &json_rest;
                    } else if (!has_rest) {
                        if (required.count(m.first)) {
                            err = "tools: " + nm->s + "." + m.first + ": required parameter has the schema false, no value is valid";
                            return "";
                        }
                        continue;
                    } else if (!ty && !typed) {
                        raw = true;
                    }
                } else if (ty && is_text_type(*ty)) {
                    raw = true;
                } else if (text_union(ps, params) || bare_type_union(ps, params)) {
                    raw = true;
                } else if (!ty && !typed) {
                    raw = true;
                } else if (!ty) {
                    bool has_text = false;
                    std::set<const JsonValue*> visiting;
                    if (split_text_branches(ps, params, has_text, json_rest, visiting, 0) &&
                        has_text && only_objects(&json_rest, params)) {
                        mixed_split = true;
                        json_schema = &json_rest;
                    }
                }
                if ((raw || mixed_split) && value.empty()) {
                    if (mixed_split && !split_mids) {
                        if (object_text_rule.empty()) object_text_rule = free_text_rule(c, form.text_end, form.param_close,
                                                                                       form.param_open, form.fn_close, false, true);
                    } else if (text_rule.empty()) {
                        text_rule = free_text_rule(c, form.text_end, form.param_close, form.param_open, form.fn_close);
                    }
                    if (raw) value = text_rule;
                }
                if (!raw) {
                    try {
                        SchemaDocument d = build_schema_document(*json_schema, params);
                        mark_any_order(d);
                        value = c.add_schema(fn_id + "-" + m.first + (mixed_split ? "-json" : ""), *d.root);
                    } catch (const std::exception& e) {
                        err = "tools: " + nm->s + "." + m.first + ": " + e.what();
                        return "";
                    }
                }
                if (value.empty()) {
                    err = "tools: " + nm->s + "." + m.first + ": no rule";
                    return "";
                }
                const std::string& pclose = raw ? tclose : form.param_close;
                const std::string item_rule =
                    mixed_split
                        ? "(" + literal(form.param_open + m.first + form.param_mid_text) + " " +
                              (split_mids ? text_rule : object_text_rule) + " " + literal(tclose) +
                              " | " + literal(form.param_open + m.first + form.param_mid_value) + " " + value + " " +
                              literal(form.param_close) + ")"
                        : literal(form.param_open + m.first + (raw ? form.param_mid_text : form.param_mid_value)) + " " + value + " " +
                              literal(pclose);
                const bool is_req = required.count(m.first) != 0;
                if (is_req) {   // the same item with the strict text rule, used where more required parameters follow
                    std::string item_strict = item_rule;
                    if ((raw && value == text_rule) || mixed_split) {
                        const bool reserve_object = mixed_split && !split_mids;
                        std::string& strict_rule = reserve_object ? object_text_rule_strict : text_rule_strict;
                        if (strict_rule.empty()) strict_rule = free_text_rule(c, form.text_end, form.param_close,
                                                                            form.param_open, form.fn_close, true, reserve_object);
                        if (strict_rule.empty()) strict_rule = reserve_object ? object_text_rule : text_rule;
                        item_strict = mixed_split
                            ? "(" + literal(form.param_open + m.first + form.param_mid_text) + " " + strict_rule + " " + literal(tclose) +
                                  " | " + literal(form.param_open + m.first + form.param_mid_value) + " " + value + " " +
                                  literal(form.param_close) + ")"
                            : literal(form.param_open + m.first + form.param_mid_text) + " " + strict_rule + " " + literal(pclose);
                    }
                    req_items_strict.push_back(item_strict);
                }
                (is_req ? req_items : opt_items).push_back(item_rule);
                all_items.push_back({m.first, item_rule, is_req});
            }
        }
        // A tool whose parameter schema is open takes parameters it does not declare, as in the JSON-schema path: one
        // with no properties, or whose additionalProperties is true or a schema.  One that declares properties and does
        // not allow more rejects them (#995).
        const JsonValue* addl = params && params->is(Type::Object) ? params->get("additionalProperties") : nullptr;
        bool extra = false, extra_raw = true, extra_split = false;
        std::string extra_value;
        if (addl && addl->is(Type::Bool)) {
            extra = addl->b;
        } else if (addl && addl->is(Type::Object)) {
            extra = true;
            extra_raw = false;
            JsonValue extra_rest;
            const JsonValue* extra_schema = addl;
            if (split_mids) {
                bool has_text = false;
                std::set<const JsonValue*> visiting;
                const bool has_rest = split_text_branches(addl, params, has_text, extra_rest, visiting, 0);
                if (has_text && !has_rest) {
                    extra_raw = true;
                } else if (has_text && has_rest) {
                    extra_split = true;
                    extra_schema = &extra_rest;
                } else if (!has_rest) {
                    extra = false;
                }
            }
            if (extra && !extra_raw) {
                try {
                    SchemaDocument d = build_schema_document(*extra_schema, params);
                    mark_any_order(d);
                    extra_value = c.add_schema(fn_id + "-extra", *d.root);
                } catch (const std::exception& e) {
                    err = "tools: " + nm->s + ".additionalProperties: " + e.what();
                    return "";
                }
                if (extra_value.empty()) {
                    err = "tools: " + nm->s + ".additionalProperties: no rule";
                    return "";
                }
            }
        } else if (addl) {
            err = "tools: " + nm->s + ": additionalProperties must be a boolean or a schema";
            return "";
        } else if (!props) {
            extra = true;               // {"type":"object"} (or no parameters at all) accepts any parameter; as in
                                        // json_schema.cpp, a "properties" key (even {}) keeps it closed
        }
        if (extra && (extra_raw || extra_split)) {
            if (text_rule.empty()) text_rule = free_text_rule(c, form.text_end, form.param_close, form.param_open, form.fn_close);
            if (extra_raw) extra_value = text_rule;    // an untyped addition takes free text, like an untyped parameter
        }
        auto make_extra_param = [&]() {
            const std::string name = c.add_extra_parameter_name(fn_id + "-extra-name", props);
            if (extra_split) {
                return c.add_rule(fn_id + "-extra-param",
                                  literal(form.param_open) + " " + name + " (" + literal(form.param_mid_text) + " " +
                                      text_rule + " " + literal(tclose) + " | " + literal(form.param_mid_value) + " " +
                                      extra_value + " " + literal(form.param_close) + ")");
            }
            const std::string& pclose = extra_raw ? tclose : form.param_close;
            return c.add_rule(fn_id + "-extra-param",
                              literal(form.param_open) + " " + name + " " +
                                  literal(extra_raw ? form.param_mid_text : form.param_mid_value) + " " + extra_value + " " +
                                  literal(pclose));
        };
        // As llama.cpp's Qwen3-Coder parser (common/chat-peg-parser.cpp permute, parsers/qwen3-coder.cpp): the required
        // parameters in any order, each once (one rule per set still to write; past max_permute they keep the declared
        // order), then the optional ones in any order, repeatable.
        const std::string sep = form.param_sep.empty() ? "" : (literal(form.param_sep) + " ");
        std::string body;
        if (form.sorted_args && !all_items.empty()) {
            std::sort(all_items.begin(), all_items.end(), [](const ParamItem& a, const ParamItem& b) { return a.name < b.name; });
            size_t first_req = all_items.size();
            for (size_t i = 0; i < all_items.size(); ++i) {
                if (all_items[i].req) { first_req = i; break; }
            }
            if (first_req < all_items.size()) {
                for (size_t i = 0; i < first_req; ++i)
                    body += "(" + all_items[i].rule + " " + sep + ")? ";
                body += all_items[first_req].rule + " ";
                for (size_t i = first_req + 1; i < all_items.size(); ++i) {
                    if (all_items[i].req) body += sep + all_items[i].rule + " ";
                    else body += "(" + sep + all_items[i].rule + ")? ";
                }
            } else if (!form.param_sep.empty()) {
                std::vector<std::string> opts;
                for (const auto& it : all_items) opts.push_back(it.rule);
                const std::string opt_r = c.add_rule(fn_id + "-opt", join(opts, " | "));
                body = "(" + opt_r + " (" + sep + opt_r + ")*)? ";
            } else {
                for (const auto& it : all_items) body += "(" + it.rule + ")? ";
            }
            if (extra) {
                const std::string ep = make_extra_param();
                body += "(" + (first_req < all_items.size() ? sep : "") + ep + ")* ";
            }
        } else {
        const size_t n = req_items.size();
        if (n == 1 || n > opt.max_permute) {
            for (size_t i = 0; i < n; ++i) body += (i ? sep : "") + (i + 1 < n ? req_items_strict[i] : req_items[i]) + " ";
        } else if (n > 1) {
            std::vector<std::string> req_rule((size_t) 1 << n);
            for (size_t remaining = 1; remaining < ((size_t) 1 << n); ++remaining) {
                std::vector<std::string> alts;
                for (size_t i = 0; i < n; ++i) {
                    const size_t bit = (size_t) 1 << i;
                    if (!(remaining & bit)) continue;
                    alts.push_back(remaining & ~bit ? req_items_strict[i] + " " + sep + req_rule[remaining & ~bit] : req_items[i]);
                }
                req_rule[remaining] = c.add_rule(fn_id + "-req" + std::to_string(remaining), join(alts, " | "));
            }
            body = req_rule[((size_t) 1 << n) - 1] + " ";
        }
        if (extra) {
            const std::string ep = make_extra_param();
            // The optional parameters and the undeclared ones in any order, as with a separator: the undeclared name
            // excludes the declared names, so an optional parameter after an undeclared one had no rule left.
            opt_items.push_back(ep);
            if (form.param_sep.empty()) body += "(" + c.add_rule(fn_id + "-opt", join(opt_items, " | ")) + ")* ";
        } else if (!opt_items.empty() && form.param_sep.empty()) {
            body += "(" + c.add_rule(fn_id + "-opt", join(opt_items, " | ")) + ")* ";
        }
        if (!opt_items.empty() && !form.param_sep.empty()) {
            const std::string opt_r = c.add_rule(fn_id + "-opt", join(opt_items, " | "));
            if (n > 0) body += "(" + sep + opt_r + ")* ";
            else body += "(" + opt_r + " (" + sep + opt_r + ")*)? ";
        }
        }
        // A call that writes no parameter may also close as the form's template renders it (fn_close_empty), so the
        // grammar does not hold the model on a parameter line it would not write.
        std::string tail = body + literal(form.fn_close);
        const bool none_required =
            std::none_of(all_items.begin(), all_items.end(), [](const ParamItem& it) { return it.req; });
        if (!form.fn_close_empty.empty() && none_required)
            tail = "(" + literal(form.fn_close_empty) + " | " + tail + ")";
        fns.push_back(c.add_rule(fn_id, literal(form.fn_open + nm->s + form.fn_mid) + " " + tail));
        fn_names.push_back(nm->s);
    }
    const std::string one = "(" + join(fns, " | ") + ")";
    const bool shared_block = form.calls_share_block && opt.multiple_calls;
    const std::string call_rule =
        c.add_rule("call", literal(form.call_open) + " " + (shared_block ? one + " ([ \\t\\n]* " + one + ")*" : one) + " " + literal(form.call_close));
    std::string root = opt.multiple_calls && !form.calls_share_block ? call_rule + " ([ \\t\\n]* " + call_rule + ")*" : call_rule;
    if (opt.multiple_calls && !form.call_join.empty()) {
        // Each later call is its own message, opened by the join and the header naming its tool, then that tool's call.
        std::vector<std::string> firsts, laters;
        for (size_t i = 0; i < fns.size(); ++i) {
            const std::string call_i = c.add_rule("call" + std::to_string(i), literal(form.call_open) + " " + fns[i] + " " + literal(form.call_close));
            firsts.push_back(call_i);
            laters.push_back(c.add_rule("next" + std::to_string(i), literal(form.call_join + fn_names[i] + form.call_join_end) + " " + call_i));
        }
        root = "(" + join(firsts, " | ") + ") (" + join(laters, " | ") + ")*";
    }
    if (!opt.answer_schema.empty()) {
        c.set_excluded_string_tag("");   // answer JSON is not wrapped in a tool parameter closing tag
        JsonValue answer;
        if (!read_json(opt.answer_schema, answer, err)) return "";
        try {
            SchemaDocument d = build_schema_document(answer);
            root = "(" + root + ") | " + c.add_schema("answer", *d.root);
        } catch (const std::exception& e) {
            err = std::string("schema: ") + e.what();
            return "";
        }
    }
    c.add_rule("root", root);
    try {
        c.check_errors();
    } catch (const std::exception& e) {
        err = std::string("tools: ") + e.what();
        return "";
    }
    return c.format_grammar();
}

namespace {
void collect_names(const JsonValue& tools, std::vector<std::string>& names) {
    for (const JsonValue& t : tools.items) {
        const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
        const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
        if (nm && nm->is(Type::String)) names.push_back(nm->s);
    }
}

/// "parallel": false (parallel_tool_calls: false) limits a reply to one call
bool parallel_calls(const JsonValue& req) {
    const JsonValue* p = req.get("parallel");
    return !(p && p->is(Type::Bool) && !p->b);
}
}  // namespace

RequestGrammar grammar_from_request(const std::string& grammar_json, std::string& err) {
    err.clear();
    RequestGrammar out;
    JsonValue req;
    if (!read_json(grammar_json, req, err)) return out;
    const JsonValue* kind = req.is(Type::Object) ? req.get("kind") : nullptr;
    if (!kind || !kind->is(Type::String)) {
        err = "grammar: missing kind";
        return out;
    }
    if (const JsonValue* think = req.get("think"); think && think->is(Type::Bool)) out.think = think->b;
    std::string gbnf;
    if (kind->s == "text") {   // no grammar
        if (const JsonValue* calls = req.get("calls"); calls && calls->is(Type::Bool)) out.calls = calls->b;
        return out;
    }
    if (kind->s == "json_object" || kind->s == "json_schema") {
        std::string schema = R"({"type":"object"})";
        if (kind->s == "json_schema") {
            const JsonValue* sch = req.get("schema");
            if (!sch) {
                err = "grammar: json_schema needs a schema";
                return out;
            }
            schema = sch->dump();
        }
        if (const JsonValue* tools = req.get("tools")) {   // tool calls or the JSON answer, from the first answer token
            if (!tools->is(Type::Array)) {
                err = "grammar: tools needs an array";
                return out;
            }
            collect_names(*tools, out.call_names);
            ToolGrammarOptions opt;
            opt.answer_schema = schema;
            opt.multiple_calls = parallel_calls(req);
            gbnf = tool_call_gbnf(tools->dump(), opt, err);
        } else {
            gbnf = json_schema_to_gbnf(schema, err);
        }
    } else if (kind->s == "gbnf") {
        // a grammar written out: the raw-completion API's request field, held from the first generated token
        const JsonValue* text = req.get("bnf");
        if (!text || !text->is(Type::String)) {
            err = "grammar: gbnf needs a string";
            return out;
        }
        out.grammar = Grammar::parse(text->s, err);
        return out;
    } else if (kind->s == "tools") {
        const JsonValue* tools = req.get("tools");
        if (!tools || !tools->is(Type::Array)) {
            err = "grammar: tools needs an array";
            return out;
        }
        std::string only;   // a named choice
        if (const JsonValue* tc = req.get("tool_choice")) {
            if (tc->is(Type::String) && tc->s == "none") return out;
            if (tc->is(Type::String) && tc->s == "required") out.must_call = true;
            if (tc->is(Type::Object)) {
                const JsonValue* fn = tc->get("function");
                const JsonValue* nm = fn && fn->is(Type::Object) ? fn->get("name") : tc->get("name");
                if (nm && nm->is(Type::String)) only = nm->s;
            }
        }
        JsonValue list = *tools;
        if (!only.empty()) {
            list.items.clear();
            for (const JsonValue& t : tools->items) {
                const JsonValue* f = t.is(Type::Object) && t.get("function") ? t.get("function") : &t;
                const JsonValue* nm = f->is(Type::Object) ? f->get("name") : nullptr;
                if (nm && nm->is(Type::String) && nm->s == only) list.items.push_back(t);
            }
        }
        collect_names(list, out.call_names);
        ToolGrammarOptions opt;
        opt.multiple_calls = parallel_calls(req);
        gbnf = tool_call_gbnf(list.dump(), opt, err);
        if (!tool_form().trigger_pattern.empty()) out.triggers.patterns = {tool_form().trigger_pattern};
        else out.triggers.words = {tool_form().trigger};
        out.triggers.once = !opt.multiple_calls;   // parallel_tool_calls: false: the call is the last thing before the end
    } else {
        err = "grammar: unknown kind '" + kind->s + "'";
        return out;
    }
    if (gbnf.empty()) return out;
    out.grammar = Grammar::parse(gbnf, err);
    return out;
}

}  // namespace xolotl::program::grammar
