# xol-nomic

nomic-embed-text-v1.5 on the CPU, as a small standalone binary with a drop-in llama-server compatible embeddings
endpoint. No graph and no GPU: it calls ggml-cpu's row kernels directly, with its own AVX2 attention, a register-tiled
Q8_0 GEMM and an f16 tile GEMM for the matrices that stay f16. Tokenizer bit-exact against Hugging Face's.

```
cmake -S tools/nomic -B build-nomic -DNOMIC_GGML_DIR=/path/to/llama.cpp && cmake --build build-nomic -j4

xol-nomic serve    -m nomic-embed-text-v1.5.f16.gguf --wtype q8_0,attn_qkv=f16 -t 2 --port 9086
xol-nomic embed    -m ... "search_query: some text" ...
xol-nomic tokenize -m ... "text"
xol-nomic bench    -m ... -t 2
```

HTTP: `POST /v1/embeddings {"input": "text" | ["a", "b", ...]}` returns the OpenAI list (`data[i].embedding`, mean
pooled, L2 normalised); `GET /health`, `GET /v1/models`. Keep the nomic task prefixes (`search_query: `,
`search_document: `) in the text, as with any nomic server.

`--wtype` picks the in-memory weight type at load from an f16/f32 GGUF: `q8_0,attn_qkv=f16` is the recommended mix
(the attention QKV matrix carries almost all of Q8_0's loss).

## Quality and speed (30 Nov 2026, Ryzen 7 5700X, 2 threads)

Cosine similarity to the f32 PyTorch reference (`nomic_ref.py`, which matches llama.cpp's f16 path at 0.999999), on 40
mixed queries and documents (`cmp_cli.py` / `cmp_server.py`):

| encoder | cos mean | cos min |
| --- | ---: | ---: |
| xol-nomic f16 | 1.000000 | |
| xol-nomic `q8_0,attn_qkv=f16` | 0.99978 | 0.99968 |
| xol-nomic Q8_0 everywhere | 0.9984 | |
| llama-server, Q6_K GGUF | 0.982 | |

Latency, `q8_0,attn_qkv=f16`: a 14-token query 35-37 ms (llama-server Q6_K 39.5 ms), a 646-token document 1.41 s
(llama-server 1.90 s), measured on an otherwise idle CPU.

## Files

- `xol_nomic.cpp` - CLI and HTTP server; `nomic_engine.hpp` - weights, encoder, thread pool
- `nomic_tok.hpp`, `nomic_unicode.inc` (`gen_unicode.py`) - the WordPiece tokenizer, tables probed from HF tokenizers
- `nomic_attn.hpp` - AVX2 attention (head dim 64); `nomic_gemm.hpp` - Q8_0 and f16 tile GEMMs
- `nomic_ref.py`, `cmp_cli.py`, `cmp_server.py`, `check_tok.py`, `test_tok.cpp` - reference and parity checks
- `quant_study.py`, `sens_study.py` - the weight-type study behind the recommended mix
