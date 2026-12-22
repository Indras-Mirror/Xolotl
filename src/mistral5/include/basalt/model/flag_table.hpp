// include/basalt/model/flag_table.hpp - the engine's flags as data/flags.toml declares them.
//
// The table names each flag once: its spelling, how its value is read and the models that take it. tools/flags/gen.py
// writes its rows (flag_table.inc) and the command line is read through them: whether a flag is known to the model,
// the kind of its value and the words a refused value is answered with are the table's. What a flag then does is its
// owner's code: the program's for a flag every model takes (src/program/cli/arguments.cpp), else the model's
// ModelAdapter::apply_flag.
#pragma once

#include "basalt/model/flags.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

enum class Flag : int {
#define BASALT_FLAG(id, ...) id,
#define BASALT_FLAG_SHORT(...)
#define BASALT_FLAG_COMMAND(id, name) id,
#include "basalt/model/flag_table.inc"
#undef BASALT_FLAG
#undef BASALT_FLAG_SHORT
#undef BASALT_FLAG_COMMAND
};

/// How a flag's value is read. Int and I64 are decimal digits with an optional '-', within an int or an int64; F64 is
/// a finite number as strtod reads it; the whole word in each ("12x" is refused). A Count is digits only, at most
/// INT32_MAX or the most MiB an int64 of bytes holds; a Choice is one of the row's words; a Custom flag's owner reads
/// its own.
enum class FlagKind { Switch, String, Int, I64, F64, CountI32, CountMib, Choice, Custom };

struct FlagRow {
    Flag id;
    const char* name;      // "--max-new"
    FlagKind kind;
    bool common;           // every model takes it except `models`; false: only `models` take it
    bool eq;               // "--name=VALUE" is this flag too
    uint32_t models;       // a bit per model, in the order of BASALT_KNOWN_MODELS
    uint32_t min_models;   // the models on which a value under `min` is raised to it
    long long min;
    const char* choices;   // a Choice's words, '|' between them
    const char* error;     // what a refused value is answered with; {value} stands for it
    const char* area;      // the log tag of that answer
};

struct FlagValue {
    const char* text = nullptr;   // String, Choice: the value as typed
    long long number = 0;         // Int, I64, Count
    double real = 0;              // F64
};

/// The flag's spelling: "--max-new".
const char* flag_name(Flag id);

/// The row of the argument `word` ("--name", its short form, or "--name=VALUE" where the flag reads that) when the
/// model `arch` takes the flag, else null. A null `arch` is a start with no model open: the flags every model takes.
const FlagRow* find_flag(const std::string& word, const char* arch);

/// Reads `text`, the value of flag `name`, as a number of `kind` (Int, I64 or F64) into `value`. False when it is not
/// one: the table's error line is logged ("--x needs an integer within range", "--x needs a finite number") and
/// `code` is 2. A Custom flag that reads a number reads it here.
bool read_number(const char* name, const char* text, FlagKind kind, FlagValue& value, int& code);

/// Reads the value the row's kind asks for (a flag without its value ends the program, FlagArgs::next). False when
/// the value is refused: the error is logged and `code` is the exit code.
bool read_flag(const FlagRow& row, const char* arch, FlagArgs& args, FlagValue& value, int& code);

/// The names of the flags this build can take, in the order of their names: the ones every model takes and the ones
/// of the models built in.
std::vector<const char*> built_flag_names();

}  // namespace basalt::model
