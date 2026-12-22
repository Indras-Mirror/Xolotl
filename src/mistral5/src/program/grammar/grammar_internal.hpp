// src/program/grammar/grammar_internal.hpp - the grammar engine's helper that more than one of its files uses.
#pragma once

#include "basalt/program/grammar/grammar.hpp"

namespace basalt::program::grammar {

namespace grammar_detail {

inline bool end_of_seq(const Element& e) { return e.type == ElemType::End || e.type == ElemType::Alt; }

}  // namespace grammar_detail
using namespace grammar_detail;

}  // namespace basalt::program::grammar
