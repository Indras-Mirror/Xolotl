// test_tok: read vocab.txt + a length-prefixed text file ("<n>\n<bytes>\n" repeated), print ids per text.
#include "nomic_tok.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_tok vocab.txt texts.lp\n"); return 2; }
    std::vector<std::string> toks; std::ifstream v(argv[1]); std::string line;
    while (std::getline(v, line)) toks.push_back(line);
    nomic_tok::Tokenizer t; t.set_vocab(toks);
    std::ifstream f(argv[2], std::ios::binary);
    while (std::getline(f, line)) {
        size_t n = std::stoul(line); std::string s(n, '\0'); f.read(&s[0], n); f.get();
        auto ids = t.encode(s, 2048);
        for (size_t i = 0; i < ids.size(); i++) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
    }
}
