// xol-nomic - nomic-embed-text-v1.5 on the CPU (ggml-cpu row kernels, no graph), with a drop-in llama-server
// compatible embeddings endpoint.  CLI only, no MCP.
//
//   xol-nomic serve    -m nomic.gguf [--host 127.0.0.1] [--port 9086] [-t 2] [--wtype SPEC] [--max-tokens 2048]
//   xol-nomic embed    -m nomic.gguf [-t N] [--wtype SPEC] TEXT...          one JSON vector per line
//   xol-nomic tokenize -m nomic.gguf TEXT...                                   token ids per line
//   xol-nomic bench    -m nomic.gguf [-t N] [--wtype SPEC] [--reps 50]          query / document latency
//
// HTTP: POST /v1/embeddings {"input": "text" | ["a","b",...]} -> OpenAI list (data[i].embedding, index, usage);
//       GET /health -> {"status":"ok"};  GET /v1/models.
// SPEC: weight type per tensor, default + name-substring overrides, e.g. "q8_0,attn_qkv=f16" (see nomic_engine.hpp).
#include "nomic_engine.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <memory>

namespace {

// ------------------------------------------------------------------ minimal JSON: find "input" -------------
struct JsonIn {
    const char* p; const char* e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    bool str(std::string* out) {
        ws(); if (p >= e || *p != '"') return false; p++;
        while (p < e && *p != '"') {
            char c = *p++;
            if (c != '\\') { if (out) *out += c; continue; }
            if (p >= e) return false;
            char x = *p++;
            switch (x) {
                case 'n': if (out) *out += '\n'; break; case 't': if (out) *out += '\t'; break;
                case 'r': if (out) *out += '\r'; break; case 'b': if (out) *out += '\b'; break;
                case 'f': if (out) *out += '\f'; break;
                case 'u': {
                    auto hex4 = [&](uint32_t& v) {
                        if (e - p < 4) return false; v = 0;
                        for (int i = 0; i < 4; i++) {
                            char h = *p++; v <<= 4;
                            if (h >= '0' && h <= '9') v |= h - '0'; else if (h >= 'a' && h <= 'f') v |= h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') v |= h - 'A' + 10; else return false;
                        }
                        return true;
                    };
                    uint32_t cp; if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char* save = p; p += 2; uint32_t lo;
                        if (hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { p = save; cp = 0xFFFD; }
                    } else if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
                    if (out) nomic_tok::emit_utf8(*out, cp);
                    break;
                }
                default: if (out) *out += x;
            }
        }
        if (p >= e) return false; p++; return true;
    }
    bool skip() {
        ws(); if (p >= e) return false;
        if (*p == '"') return str(nullptr);
        if (*p == '{' || *p == '[') {
            char close = *p == '{' ? '}' : ']'; p++; ws();
            if (p < e && *p == close) { p++; return true; }
            for (;;) {
                if (close == '}') { if (!str(nullptr)) return false; ws(); if (p >= e || *p != ':') return false; p++; }
                if (!skip()) return false; ws();
                if (p < e && *p == ',') { p++; continue; }
                if (p < e && *p == close) { p++; return true; }
                return false;
            }
        }
        while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n') p++;
        return true;
    }
    // top-level object; returns false on malformed JSON or a missing/invalid "input"
    bool inputs(std::vector<std::string>& out) {
        ws(); if (p >= e || *p != '{') return false; p++;
        bool found = false;
        for (;;) {
            ws(); if (p < e && *p == '}') { p++; break; }
            std::string key; if (!str(&key)) return false;
            ws(); if (p >= e || *p != ':') return false; p++; ws();
            if (key == "input" || key == "content") {
                if (p < e && *p == '"') { std::string s; if (!str(&s)) return false; out.push_back(std::move(s)); }
                else if (p < e && *p == '[') {
                    p++; ws();
                    if (p < e && *p == ']') p++;
                    else for (;;) {
                        std::string s; if (!str(&s)) return false; out.push_back(std::move(s)); ws();
                        if (p < e && *p == ',') { p++; continue; }
                        if (p < e && *p == ']') { p++; break; }
                        return false;
                    }
                } else return false;
                found = true;
            } else if (!skip()) return false;
            ws(); if (p < e && *p == ',') { p++; continue; }
            if (p < e && *p == '}') { p++; break; }
            return false;
        }
        return found;
    }
};

void vec_json(std::string& o, const std::vector<float>& v) {
    char b[32]; o += '[';
    for (size_t i = 0; i < v.size(); i++) { int n = snprintf(b, sizeof b, i ? ",%.8g" : "%.8g", v[i]); o.append(b, n); }
    o += ']';
}

struct Args {
    std::string cmd, model, host = "127.0.0.1"; int port = 9086, reps = 50;
    nomic::Options opt; std::vector<std::string> texts;
};

Args parse(int argc, char** argv) {
    Args a;
    if (argc < 2) throw std::runtime_error("usage: xol-nomic serve|embed|tokenize|bench -m MODEL.gguf [...]");
    a.cmd = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string s = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(s + " needs a value"); return argv[++i]; };
        if (s == "-m" || s == "--model") a.model = val();
        else if (s == "--host") a.host = val();
        else if (s == "--port") a.port = std::stoi(val());
        else if (s == "-t" || s == "--threads") a.opt.threads = std::stoi(val());
        else if (s == "--wtype") a.opt.wtype = val();
        else if (s == "--max-tokens") a.opt.max_tokens = std::stoul(val());
        else if (s == "--reps") a.reps = std::stoi(val());
        else a.texts.push_back(s);
    }
    if (a.model.empty()) throw std::runtime_error("-m MODEL.gguf is required");
    return a;
}

// ------------------------------------------------------------------ server ----------------------------------
// One encoder (all threads per request).  Requests take the encoder one TEXT at a time and short texts go first,
// so a query never waits behind a whole document batch.
struct Server {
    nomic::Model& model; nomic::Encoder enc; size_t max_tokens;
    std::mutex m; std::condition_variable cv; bool busy = false; int short_waiting = 0;
    Server(nomic::Model& md, const nomic::Options& o) : model(md), enc(md, o.threads), max_tokens(o.max_tokens) {}

    std::vector<float> embed_one(const std::vector<int>& ids) {
        const bool is_short = ids.size() <= 64;
        std::unique_lock<std::mutex> l(m);
        if (is_short) short_waiting++;
        cv.wait(l, [&] { return !busy && (is_short || short_waiting == 0); });
        if (is_short) short_waiting--;
        busy = true; l.unlock();
        std::vector<float> v;
        try { v = enc.embed(ids); } catch (...) { l.lock(); busy = false; cv.notify_all(); throw; }
        l.lock(); busy = false; cv.notify_all();
        return v;
    }

    static void send_all(int fd, const std::string& s) {
        size_t off = 0;
        while (off < s.size()) { ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL); if (n <= 0) return; off += size_t(n); }
    }
    static void reply(int fd, int code, const std::string& body, bool keep) {
        const char* st = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Internal Server Error";
        std::string h = "HTTP/1.1 " + std::to_string(code) + " " + st + "\r\nContent-Type: application/json\r\nContent-Length: " +
                        std::to_string(body.size()) + (keep ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n");
        send_all(fd, h + body);
    }
    static std::string err(const std::string& msg) {
        std::string o = "{\"error\":{\"message\":\"";
        for (char c : msg) { if (c == '"' || c == '\\') o += '\\'; o += c; }
        return o + "\",\"type\":\"invalid_request_error\"}}";
    }

    void handle(int fd) {
        std::string buf;
        char tmp[65536];
        for (;;) {
            size_t he;
            while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
                if (n <= 0) { ::close(fd); return; }
                buf.append(tmp, size_t(n));
                if (buf.size() > (1u << 20) && buf.find("\r\n\r\n") == std::string::npos) { ::close(fd); return; }
            }
            std::string head = buf.substr(0, he);
            std::string lower = head; for (char& c : lower) c = char(tolower((unsigned char) c));
            size_t cl = 0, p = lower.find("\r\ncontent-length:");
            if (p != std::string::npos) cl = std::stoul(lower.substr(p + 17));
            bool keep = lower.find("\r\nconnection: close") == std::string::npos && lower.find("http/1.0") == std::string::npos;
            if (cl > (256u << 20)) { reply(fd, 400, err("body too large"), false); ::close(fd); return; }
            while (buf.size() < he + 4 + cl) {
                ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
                if (n <= 0) { ::close(fd); return; }
                buf.append(tmp, size_t(n));
            }
            std::string body = buf.substr(he + 4, cl);
            buf.erase(0, he + 4 + cl);
            std::string method = head.substr(0, head.find(' '));
            size_t ps = head.find(' ') + 1;
            std::string path = head.substr(ps, head.find(' ', ps) - ps);
            if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);
            if (method == "GET" && path == "/health") reply(fd, 200, "{\"status\":\"ok\"}", keep);
            else if (method == "GET" && path == "/v1/models")
                reply(fd, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"nomic-embed-text-v1.5\",\"object\":\"model\",\"owned_by\":\"xolotl\"}]}", keep);
            else if (method == "POST" && (path == "/v1/embeddings" || path == "/embeddings" || path == "/embedding")) {
                std::vector<std::string> in;
                JsonIn j{body.data(), body.data() + body.size()};
                if (!j.inputs(in) || in.empty()) { reply(fd, 400, err("expected {\"input\": string | [string, ...]}"), keep); }
                else {
                    try {
                        std::string o = "{\"object\":\"list\",\"model\":\"nomic-embed-text-v1.5\",\"data\":[";
                        size_t ntok = 0;
                        for (size_t i = 0; i < in.size(); i++) {
                            std::vector<int> ids = model.tok.encode(in[i], max_tokens);
                            ntok += ids.size();
                            std::vector<float> v = embed_one(ids);
                            if (i) o += ',';
                            o += "{\"object\":\"embedding\",\"index\":" + std::to_string(i) + ",\"embedding\":";
                            vec_json(o, v); o += '}';
                        }
                        o += "],\"usage\":{\"prompt_tokens\":" + std::to_string(ntok) + ",\"total_tokens\":" + std::to_string(ntok) + "}}";
                        reply(fd, 200, o, keep);
                    } catch (const std::exception& ex) { reply(fd, 500, err(ex.what()), keep); }
                }
            } else reply(fd, 404, err("not found"), keep);
            if (!keep) { ::close(fd); return; }
        }
    }

    int serve(const std::string& host, int port) {
        int s = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
        if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) { fprintf(stderr, "bad --host %s\n", host.c_str()); return 1; }
        if (::bind(s, (sockaddr*) &a, sizeof a) < 0 || ::listen(s, 64) < 0) { perror("bind/listen"); return 1; }
        fprintf(stderr, "xol-nomic: listening on http://%s:%d (%s)\n", host.c_str(), port, model.wtype_desc.c_str());
        for (;;) {
            int fd = ::accept(s, nullptr, nullptr);
            if (fd < 0) continue;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            std::thread([this, fd] { handle(fd); }).detach();
        }
    }
};

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    try {
        Args a = parse(argc, argv);
        nomic::Model model;
        double t0 = now_ms();
        model.load(a.model, a.opt);
        fprintf(stderr, "xol-nomic: loaded %s in %.0f ms, %d layers, wtype %s, %d threads\n", a.model.c_str(), now_ms() - t0,
                model.n_layer, model.wtype_desc.c_str(), a.opt.threads);
        if (a.cmd == "serve") { Server srv(model, a.opt); return srv.serve(a.host, a.port); }
        if (a.cmd == "tokenize") {
            for (auto& t : a.texts) { auto ids = model.tok.encode(t, a.opt.max_tokens); for (size_t i = 0; i < ids.size(); i++) printf(i ? " %d" : "%d", ids[i]); printf("\n"); }
            return 0;
        }
        nomic::Encoder enc(model, a.opt.threads);
        if (a.cmd == "embed") {
            for (auto& t : a.texts) { std::string o; vec_json(o, enc.embed(model.tok.encode(t, a.opt.max_tokens))); printf("%s\n", o.c_str()); }
            return 0;
        }
        if (a.cmd == "bench") {
            const std::string q = "search_query: how does speculative decoding acceptance rate work";
            std::string d = "search_document: ";
            for (int i = 0; i < 40; i++) d += "The quick brown fox jumps over the lazy dog while the engine measures latency. ";
            for (const std::string* txt : {&q, (const std::string*) &d}) {
                auto ids = model.tok.encode(*txt, a.opt.max_tokens);
                for (int i = 0; i < 3; i++) enc.embed(ids);
                std::vector<double> ts;
                int reps = txt == &q ? a.reps : std::max(3, a.reps / 10);
                for (int i = 0; i < reps; i++) { double s = now_ms(); enc.embed(ids); ts.push_back(now_ms() - s); }
                std::sort(ts.begin(), ts.end());
                printf("%-9s %4zu tokens: median %.2f ms  p10 %.2f  p90 %.2f  (%d reps)\n", txt == &q ? "query" : "document",
                       ids.size(), ts[ts.size() / 2], ts[ts.size() / 10], ts[ts.size() * 9 / 10], reps);
            }
            return 0;
        }
        throw std::runtime_error("unknown command " + a.cmd);
    } catch (const std::exception& e) {
        fprintf(stderr, "xol-nomic: %s\n", e.what());
        return 1;
    }
}
