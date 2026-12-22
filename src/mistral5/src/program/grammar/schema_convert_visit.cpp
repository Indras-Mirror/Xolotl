// src/program/grammar/schema_convert_visit.cpp - object rules and the schema node visitor.
#include "schema_convert_internal.hpp"

namespace basalt::program::grammar {

std::string SchemaConverter::Impl::build_object_rule(const std::vector<std::pair<std::string, const SchemaNode*>>& properties,
                              const std::unordered_set<std::string>& required, const std::string& name,
                              const SchemaNode* additional_properties, bool in_order,
                              bool any_order) {
    struct OptProp {
        std::string name;
        std::string kv_rule;
        bool is_additional;
    };
    std::vector<std::string> required_kv_rules;
    std::vector<OptProp> optional_props;
    std::vector<std::string> prop_names;
    std::vector<std::pair<std::string, bool>> listed;   // kv rule, required: in the listed order
    for (const auto& kv : properties) {
        const auto& prop_name = kv.first;
        const auto& prop_schema = kv.second;

        std::string prop_rule_name = visit(*prop_schema, name + (name.empty() ? "" : "-") + prop_name);
        std::string kv_rule_name = add_rule(name + (name.empty() ? "" : "-") + prop_name + "-kv",
                                            gbnf_format_literal(JsonValue::quote(prop_name)) + " space \":\" space " + prop_rule_name);
        const bool is_required = required.find(prop_name) != required.end();
        if (is_required) {
            required_kv_rules.push_back(kv_rule_name);
        } else {
            optional_props.push_back({prop_name, kv_rule_name, false});
        }
        listed.emplace_back(kv_rule_name, is_required);
        prop_names.push_back(prop_name);
    }
    if (additional_properties) {
        std::string sub_name = name + (name.empty() ? "" : "-") + "additional";
        std::string value_rule = additional_properties->kind != SchemaNode::Any
                                     ? visit(*additional_properties, sub_name + "-value")
                                     : prim("value");

        auto key_rule = prop_names.empty() ? prim("string") : add_rule(sub_name + "-k", not_strings(prop_names));
        std::string kv_rule = add_rule(sub_name + "-kv", key_rule + " \":\" space " + value_rule);
        optional_props.push_back({"*", kv_rule, true});
    }

    if (required_kv_rules.empty() && optional_props.empty()) return "\"{\" space \"}\"";

    if (in_order) {
        // rest(i): the keys from i on after a written key; first(i): the first written key is i or a later one
        const std::string pre = name + (name.empty() ? "" : "-");
        const std::string extra = additional_properties ? optional_props.back().kv_rule : "";
        const size_t n = listed.size();
        size_t first_required = n;
        for (size_t i = 0; i < n && first_required == n; i++)
            if (listed[i].second) first_required = i;
        std::vector<std::string> rest(n + 1), first(n + 1);
        if (!extra.empty()) {
            rest[n] = add_rule(pre + "rest" + std::to_string(n), "( \",\" space " + extra + " )*");
            first[n] = extra + " " + rest[n];
        }
        for (size_t i = n; i-- > 0;) {
            const std::string& kv = listed[i].first;
            const std::string tail = rest[i + 1].empty() ? "" : " " + rest[i + 1];
            rest[i] = add_rule(pre + "rest" + std::to_string(i),
                               (listed[i].second ? "\",\" space " + kv : "( \",\" space " + kv + " )?") + tail);
            if (i > first_required) continue;
            const std::string open = kv + tail;
            first[i] = listed[i].second || first[i + 1].empty()
                           ? open
                           : add_rule(pre + "first" + std::to_string(i), open + " | " + first[i + 1]);
        }
        const std::string body = first_required < n ? first[0] : "( " + first[0] + " )?";
        return "\"{\" space " + body + " space \"}\"";
    }

    if (any_order) {
        // Tool-call JSON objects without a fixed key order: required keys in any order (up to 4, matching
        // schema.cpp's top-level parameter rule), with optional and additional keys allowed in any order around
        // them. Declared keys still match their typed rules while additional-k excludes prop_names.
        const std::string pre = name + (name.empty() ? "" : "-");
        std::vector<std::string> opt_rules;
        opt_rules.reserve(optional_props.size());
        for (const auto& p : optional_props) opt_rules.push_back(p.kv_rule);
        const std::string opt_union =
            opt_rules.empty() ? "" : add_rule(pre + "opt", join(opt_rules, " | "));
        if (required_kv_rules.empty()) {
            return "\"{\" space ( " + opt_union + " ( \",\" space " + opt_union + " )* )? space \"}\"";
        }
        const std::string opt_pre =
            opt_union.empty() ? "" : add_rule(pre + "opt-pre", "( " + opt_union + " \",\" space )*");
        const std::string opt_suf =
            opt_union.empty() ? "" : add_rule(pre + "opt-suf", "( \",\" space " + opt_union + " )*");
        const std::string pre_sp = opt_pre.empty() ? "" : (opt_pre + " ");
        const std::string suf_sp = opt_suf.empty() ? "" : (" " + opt_suf);
        const size_t n = required_kv_rules.size();
        std::string body;
        if (n == 1 || n > 4) {
            for (size_t i = 0; i < n; ++i) {
                if (i > 0) body += " \",\" space ";
                body += pre_sp + required_kv_rules[i];
            }
            body += suf_sp;
        } else {
            std::vector<std::string> req_rule((size_t) 1 << n);
            for (size_t rem = 1; rem < ((size_t) 1 << n); ++rem) {
                std::vector<std::string> alts;
                for (size_t i = 0; i < n; ++i) {
                    const size_t bit = (size_t) 1 << i;
                    if (!(rem & bit)) continue;
                    if (rem & ~bit) {
                        alts.push_back(pre_sp + required_kv_rules[i] + " \",\" space " + req_rule[rem & ~bit]);
                    } else {
                        alts.push_back(pre_sp + required_kv_rules[i] + suf_sp);
                    }
                }
                req_rule[rem] = add_rule(pre + "req" + std::to_string(rem), join(alts, " | "));
            }
            body = req_rule[((size_t) 1 << n) - 1];
        }
        return "\"{\" space " + body + " space \"}\"";
    }

    std::string rule = "\"{\" space ";
    for (size_t i = 0; i < required_kv_rules.size(); i++) {
        if (i > 0) rule += " \",\" space ";
        rule += required_kv_rules[i];
    }

    if (!optional_props.empty()) {
        rule += " (";
        if (!required_kv_rules.empty()) rule += " \",\" space ( ";

        std::function<std::string(size_t, bool)> get_recursive_refs = [&](size_t idx, bool first_is_optional) {
            std::string res;
            if (idx >= optional_props.size()) return res;
            const OptProp& p = optional_props[idx];
            std::string comma_ref = "( \",\" space " + p.kv_rule + " )";
            if (first_is_optional) {
                res = comma_ref + (p.is_additional ? "*" : "?");
            } else {
                res = p.kv_rule + (p.is_additional ? " " + comma_ref + "*" : "");
            }
            if (idx + 1 < optional_props.size()) {
                res += " " + add_rule(name + (name.empty() ? "" : "-") + p.name + "-rest",
                                      get_recursive_refs(idx + 1, true));
            }
            return res;
        };

        for (size_t i = 0; i < optional_props.size(); i++) {
            if (i > 0) rule += " | ";
            rule += get_recursive_refs(i, false);
        }
        if (!required_kv_rules.empty()) rule += " )";
        rule += " )?";
    }

    rule += " space \"}\"";
    return rule;
}

std::string SchemaConverter::Impl::visit_primitive(const std::string& rule_name, const std::string& type) {
    if (!excl_tag_pts.empty() && is_excl_prim_name(type)) {
        const std::string r = excl_prim(type);
        return rule_name == "root" ? add_rule("root", r) : r;
    }
    return add_primitive(rule_name == "root" ? "root" : type, primitive_rules().at(type));
}

std::string SchemaConverter::Impl::visit_all_of(const SchemaNode& schema, const std::string& name, const std::string& rule_name) {
    if (schema.children.size() == 1) {
        std::unordered_set<const SchemaNode*> seen{&schema};
        const SchemaNode* cur = schema.children[0].get();
        while (cur) {
            if (!seen.insert(cur).second) {
                errors.push_back("Cyclic $ref in allOf");
                return "";
            }
            if (cur->kind == SchemaNode::Ref) {
                if (!cur->target) {
                    errors.push_back("Unresolved $ref " + cur->ref);
                    return "";
                }
                cur = cur->target;
            } else if (cur->kind == SchemaNode::AllOf && cur->children.size() == 1) {
                cur = cur->children[0].get();
            } else {
                break;
            }
        }
        if (cur && cur->kind == SchemaNode::Enum) {
            std::vector<std::string> vals;
            std::set<std::string> uniq;
            for (const auto& v : cur->values) uniq.insert(generate_constant_rule(v));
            for (const auto& s : uniq) vals.push_back(s);
            return add_rule(rule_name, "(" + join(vals, " | ") + ")");
        }
        return visit(*schema.children[0], name);
    }

    std::unordered_set<const SchemaNode*> active{&schema};
    std::unordered_set<std::string> required;
    std::vector<std::pair<std::string, const SchemaNode*>> properties;
    std::unordered_map<std::string, size_t> prop_idx;
    std::map<std::string, size_t> enum_values;
    size_t enum_branches = 0;
    bool saw_object = false;
    bool saw_cycle = false;
    std::vector<const SchemaNode*> other_branches;

    std::function<void(const SchemaNode&, bool)> add_component = [&](const SchemaNode& comp, bool is_required) {
        if (!active.insert(&comp).second) {
            errors.push_back("Cyclic $ref in allOf");
            saw_cycle = true;
            return;
        }
        struct EraseGuard {
            std::unordered_set<const SchemaNode*>& s;
            const SchemaNode* p;
            ~EraseGuard() { s.erase(p); }
        } guard{active, &comp};

        if (comp.kind == SchemaNode::Ref) {
            if (!comp.target) {
                errors.push_back("Unresolved $ref " + comp.ref);
                return;
            }
            add_component(*comp.target, is_required);
        } else if (comp.kind == SchemaNode::AllOf) {
            for (const auto& c : comp.children) {
                if (c->kind == SchemaNode::AnyOf) {
                    for (const auto& alt : c->children) add_component(*alt, false);
                } else {
                    add_component(*c, is_required);
                }
            }
        } else if (comp.kind == SchemaNode::Object) {
            saw_object = true;
            for (const auto& prop : comp.properties) {
                auto it = prop_idx.find(prop.name);
                if (it == prop_idx.end()) {
                    prop_idx[prop.name] = properties.size();
                    properties.emplace_back(prop.name, prop.schema.get());
                } else if (properties[it->second].second->kind == SchemaNode::Any &&
                           prop.schema->kind != SchemaNode::Any) {
                    properties[it->second].second = prop.schema.get();
                }
                if (is_required && prop.required) required.insert(prop.name);
            }
        } else if (comp.kind == SchemaNode::Enum) {
            ++enum_branches;
            std::unordered_set<std::string> branch_vals;
            for (const auto& v : comp.values) {
                std::string r = generate_constant_rule(v);
                if (branch_vals.insert(r).second) enum_values[r] += 1;
            }
        } else if (comp.kind != SchemaNode::Any) {
            other_branches.push_back(&comp);
        }
    };
    for (const auto& child : schema.children) {
        if (child->kind == SchemaNode::AnyOf) {
            for (const auto& alt : child->children) add_component(*alt, false);
        } else {
            add_component(*child, true);
        }
    }
    if (saw_cycle) return "";
    if (enum_branches > 0) {
        std::vector<std::string> enum_intersection;
        for (const auto& p : enum_values) {
            if (p.second == enum_branches) enum_intersection.push_back(p.first);
        }
        if (!enum_intersection.empty()) {
            return add_rule(rule_name, "(" + join(enum_intersection, " | ") + ")");
        }
        if (!saw_object) {
            errors.push_back("allOf enum branches have empty intersection");
            return "";
        }
    }
    if (saw_object) {
        return add_rule(rule_name, build_object_rule(properties, required, name, nullptr,
                                                     schema.keys_in_order, schema.keys_any_order));
    }
    if (other_branches.empty()) {
        return add_rule(rule_name, prim("value"));
    }
    if (other_branches.size() == 1) {
        return visit(*other_branches[0], name);
    }
    for (const SchemaNode* b : other_branches) {
        if (b->kind == SchemaNode::Const) return visit(*b, name);
    }
    // integer and number branches intersect to an integer under the tightest bounds
    bool numeric = true, any_int = false;
    for (const SchemaNode* b : other_branches) {
        numeric = numeric && (b->kind == SchemaNode::Integer || b->kind == SchemaNode::Number);
        any_int = any_int || b->kind == SchemaNode::Integer;
    }
    if (numeric && any_int) {
        SchemaNode merged;
        merged.kind = SchemaNode::Integer;
        for (const SchemaNode* b : other_branches) {
            if (b->has_minimum && (!merged.has_minimum || b->minimum > merged.minimum)) {
                merged.has_minimum = true;
                merged.minimum = b->minimum;
            }
            if (b->has_maximum && (!merged.has_maximum || b->maximum < merged.maximum)) {
                merged.has_maximum = true;
                merged.maximum = b->maximum;
            }
            merged.no_integer = merged.no_integer || b->no_integer;
        }
        return visit(merged, name);
    }
    const SchemaNode::Kind first_kind = other_branches[0]->kind;
    bool same_kind = true;
    for (const SchemaNode* b : other_branches) {
        if (b->kind != first_kind) { same_kind = false; break; }
    }
    if (same_kind) {
        if (first_kind == SchemaNode::String) {
            SchemaNode merged;
            merged.kind = SchemaNode::String;
            for (const SchemaNode* b : other_branches) {
                if (b->min_length > merged.min_length) merged.min_length = b->min_length;
                if (b->max_length >= 0 && (merged.max_length < 0 || b->max_length < merged.max_length)) {
                    merged.max_length = b->max_length;
                }
                if (!b->pattern.empty() && merged.pattern.empty()) merged.pattern = b->pattern;
                if (b->format != SchemaNode::FormatNone && merged.format == SchemaNode::FormatNone) {
                    merged.format = b->format;
                }
            }
            return visit(merged, name);
        }
        if (first_kind == SchemaNode::Array) {
            int min_it = 0;
            int max_it = -1;
            const SchemaNode* item_schema = other_branches[0]->items.get();
            for (const SchemaNode* b : other_branches) {
                if (b->min_items > min_it) min_it = b->min_items;
                if (b->max_items >= 0 && (max_it < 0 || b->max_items < max_it)) max_it = b->max_items;
                if (b->items && b->items->kind != SchemaNode::Any &&
                    (!item_schema || item_schema->kind == SchemaNode::Any)) {
                    item_schema = b->items.get();
                }
            }
            if (max_it >= 0 && min_it > max_it) {
                errors.push_back("minItems exceeds maxItems");
                return "";
            }
            if ((!item_schema || item_schema->kind == SchemaNode::Any) && min_it == 0 && max_it < 0) {
                return visit_primitive(rule_name, "array");
            }
            const std::string sub_name = name + (name.empty() ? "" : "-");
            std::string item_rule_name = item_schema ? visit(*item_schema, sub_name + "item") : prim("value");
            int eff_max = max_it < 0 ? (std::numeric_limits<int>::max)() : max_it;
            return add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, min_it, eff_max, "\",\" space") + " space \"]\"");
        }
        if (first_kind == SchemaNode::Number || first_kind == SchemaNode::Boolean || first_kind == SchemaNode::Null) {
            return visit(*other_branches[0], name);
        }
    }
    errors.push_back("Unsupported non-object allOf combination");
    return "";
}

std::string SchemaConverter::Impl::visit(const SchemaNode& schema, const std::string& name) {
    std::string rule_name = is_reserved_name(name) ? name + "-" : name.empty() ? "root" : name;
    std::string sub_name = name + (name.empty() ? "" : "-");

    switch (schema.kind) {
        case SchemaNode::Ref:
            return add_rule(rule_name, resolve_ref(schema));
        case SchemaNode::AnyOf:
            return add_rule(rule_name, generate_union_rule(name, schema.children));
        case SchemaNode::AllOf:
            return visit_all_of(schema, name, rule_name);
        case SchemaNode::Const:
            return add_rule(rule_name, generate_constant_rule(schema.values.at(0)));
        case SchemaNode::Enum: {
            std::vector<std::string> enum_values;
            for (const auto& v : schema.values) enum_values.push_back(generate_constant_rule(v));
            return add_rule(rule_name, "(" + join(enum_values, " | ") + ")");
        }
        case SchemaNode::Object: {
            if (schema.properties.empty() && schema.additional_properties &&
                schema.additional_properties->kind == SchemaNode::Any) {
                return add_rule(rule_name, prim("object"));
            }
            std::vector<std::pair<std::string, const SchemaNode*>> properties;
            std::unordered_set<std::string> required;
            for (const auto& prop : schema.properties) {
                properties.emplace_back(prop.name, prop.schema.get());
                if (prop.required) required.insert(prop.name);
            }
            return add_rule(rule_name, build_object_rule(properties, required, name, schema.additional_properties.get(),
                                                         schema.keys_in_order, schema.keys_any_order));
        }
        case SchemaNode::Tuple: {
            const auto& items = schema.children;
            std::string rule = "\"[\" space ";
            for (size_t i = 0; i < items.size(); i++) {
                if (i > 0) rule += " \",\" space ";
                rule += visit(*items[i], sub_name + "tuple-" + std::to_string(i));
            }
            rule += " space \"]\"";
            return add_rule(rule_name, rule);
        }
        case SchemaNode::Array: {
            if (schema.max_items >= 0 && schema.min_items > schema.max_items) {
                errors.push_back("minItems exceeds maxItems");
                return "";
            }
            if (schema.items->kind == SchemaNode::Any && schema.min_items == 0 && schema.max_items < 0) {
                return visit_primitive(rule_name, "array");
            }
            std::string item_rule_name = visit(*schema.items, sub_name + "item");
            int max_items = schema.max_items < 0 ? (std::numeric_limits<int>::max)() : schema.max_items;
            return add_rule(rule_name, "\"[\" space " + build_repetition(item_rule_name, schema.min_items, max_items, "\",\" space") + " space \"]\"");
        }
        case SchemaNode::String: {
            if (!schema.pattern.empty()) return visit_pattern(schema.pattern, rule_name);
            if (schema.format == SchemaNode::FormatUuid) return visit_primitive(rule_name, "uuid");
            if (schema.format != SchemaNode::FormatNone) {
                std::string prim_name = std::string(schema.format == SchemaNode::FormatDate   ? "date"
                                                    : schema.format == SchemaNode::FormatTime ? "time"
                                                                                              : "date-time") + "-string";
                return add_rule(rule_name, add_primitive(prim_name, string_format_rules().at(prim_name)));
            }
            if (schema.min_length > 0 || schema.max_length >= 0) {
                if (schema.max_length >= 0 && schema.min_length > schema.max_length) {
                    errors.push_back("minLength exceeds maxLength");
                    return "";
                }
                if (!excl_tag_pts.empty() && schema.min_length == 1 && schema.max_length < 0) {
                    const std::string r = ensure_excl_string(true);
                    return rule_name == "root" ? add_rule("root", r) : r;
                }
                std::string char_rule = prim("char");
                int max_len = schema.max_length < 0 ? (std::numeric_limits<int>::max)() : schema.max_length;
                return add_rule(rule_name, "\"\\\"\" " + build_repetition(char_rule, schema.min_length, max_len) + " \"\\\"\"");
            }
            return visit_primitive(rule_name, "string");
        }
        case SchemaNode::Integer: {
            if (schema.no_integer) {
                errors.push_back("no int64 value satisfies the bounds");
                return "";
            }
            if (!schema.has_minimum && !schema.has_maximum) {
                return visit_primitive(rule_name, "integer");
            }
            if (schema.has_minimum && schema.has_maximum && schema.minimum > schema.maximum) {
                errors.push_back("minimum exceeds maximum");
                return "";
            }
            std::stringstream out;
            out << "(";
            build_min_max_int(schema.has_minimum, schema.minimum, schema.has_maximum, schema.maximum, out);
            out << ")";
            return add_rule(rule_name, out.str());
        }
        case SchemaNode::Number:
            return visit_primitive(rule_name, "number");
        case SchemaNode::Boolean:
            return visit_primitive(rule_name, "boolean");
        case SchemaNode::Null:
            return visit_primitive(rule_name, "null");
        case SchemaNode::Any:
            return add_rule(rule_name, prim("value"));
    }
    return "";
}

}  // namespace basalt::program::grammar
