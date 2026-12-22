// src/program/grammar/grammar_internal.hpp - the grammar engine's helper that more than one of its files uses.
#pragma once

#include "xolotl/program/grammar/grammar.hpp"

namespace xolotl::program::grammar {

namespace grammar_detail {

inline bool end_of_seq(const Element& e) { return e.type == ElemType::End || e.type == ElemType::Alt; }

}  // namespace grammar_detail
using namespace grammar_detail;

}  // namespace xolotl::program::grammar
