// src/program/serve/sleep_order.hpp - the steps of a SLEEP and of a WAKE in their order, apart from what each step
// does, so the order can be tested without an engine.
//
// The server answers a SLEEP's reply by having the driver move the process's GPU state to host memory (the process
// checkpoint, serve/engine/suspend.py), and puts it back before it sends the WAKE. Between that reply and the WAKE the
// GPU is not the engine's to call: a call made then fails, and the context keeps the error. So everything of a SLEEP
// that reads the GPU comes before its reply, the reply is the last thing it does, and an engine asleep starts no GPU
// work of its own.
#pragma once

#include <string>

namespace basalt::program::serve {

/// Runs a SLEEP (`down`) or a WAKE on the steps `S` gives, and returns whether the engine is asleep after it:
///   bool decoding()               batch slots decode: the command is refused
///   void write_conversations()    what the disk tier still wants is captured (a GPU read) and written
///   void model(bool down, std::string& err, std::string& reply)
///                                 the model gives its VRAM back or takes it again; `reply` is the VRAM line, `err`
///                                 why it could not
///   void pause_ram_guard(bool)    the RAM guard judges no reading while asleep
///   void send_facts()             the lines the server keeps (their figures read the GPU)
///   void answer(const std::string& line)
///                                 the one line that answers the command
template <class S>
bool sleep_or_wake(S& s, bool down) {
    std::string err, reply;
    if (s.decoding()) {
        err = std::string(down ? "SLEEP" : "WAKE") + ": not while batch slots are decoding";
    } else {
        if (down) s.write_conversations();
        s.model(down, err, reply);
    }
    const bool asleep = down && err.empty();
    s.pause_ram_guard(asleep);
    s.send_facts();
    s.answer(err.empty() ? reply : "ERR " + err + "\n");
    return asleep;
}

}  // namespace basalt::program::serve
