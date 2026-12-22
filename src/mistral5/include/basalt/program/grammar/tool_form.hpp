// basalt/program/grammar/tool_form.hpp - how a model writes a tool call, for the tool-call grammar.
#pragma once

#include <string>

namespace basalt::program::grammar {

struct ToolForm {
    std::string call_open, call_close;
    std::string fn_open, fn_mid, fn_close;            ///< fn_open NAME fn_mid PARAMETERS fn_close
    /// Optional: how the template closes a call that writes no parameter, when that is not fn_mid + fn_close
    /// (a template that joins an empty parameter list between two newlines). Taken beside fn_close when no
    /// parameter is required.
    std::string fn_close_empty;
    std::string param_open, param_mid_text, param_mid_value, param_close;   ///< param_open NAME param_mid_* VALUE param_close
    std::string param_close_text;                     ///< optional close for text/string parameters (defaults to param_close)
    std::string param_sep;                            ///< optional separator between parameters (e.g. "," for Gemma 4)
    std::string text_end;                             ///< what ends a parameter's free text
    /// Optional, for a model that writes each call as a message of its own: what ends one call's message and opens the next
    /// up to the tool's name (call_join NAME call_join_end, then the call). The header of the first call is no part of the
    /// grammar, which starts at the trigger.
    std::string call_join, call_join_end;
    bool calls_share_block = false;                   ///< several calls in one call_open .. call_close, joined by a newline
    std::string trigger;                              ///< the text that starts a call: the lazy trigger
    /// A regex in place of `trigger`, for a call whose start is told apart only by what follows a shared opening; the
    /// grammar then runs from where the match starts.
    std::string trigger_pattern;
    /// The arguments as one JSON object of the tool's parameter schema (the param_* fields unused): fn_open NAME fn_mid
    /// ARGUMENTS fn_close, "{name}" in fn_mid standing for the name as a JSON string.
    bool json_args = false;
    /// With json_args: the model writes the argument keys sorted, so they come in that order, the required ones in place.
    bool sorted_args = false;
};

/// The running model's form; a tool grammar is refused until a model set it.
void set_tool_form(const ToolForm& form);
const ToolForm& tool_form();

}  // namespace basalt::program::grammar
