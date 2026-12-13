// #665 (13.12): dump hidden states of chosen layers for many prompts.
// env: QS_IN = prompts file (one per line, "\n" escaped as \n), QS_OUT = output binary, QS_LAYERS = "8,16,24,32,39"
// output per prompt: int32 n_tok, int32 ids[n], int32 piece_len[n], bytes pieces, then for each layer + final norm: fp16 [n][n_embd]
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string unescape(const std::string & s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[++i];
            if (c == 'n') o += '\n'; else if (c == '\\') o += '\\'; else { o += '\\'; o += c; }
        } else o += s[i];
    }
    return o;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const bool use_emb = !getenv("QS_NOEMB");
    params.embedding = use_emb;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.warmup = false;
    const char * in_p = getenv("QS_IN"); const char * out_p = getenv("QS_OUT");
    std::string lay_s = getenv("QS_LAYERS") ? getenv("QS_LAYERS") : "8,16,24,32,39";
    if (!in_p || !out_p) { fprintf(stderr, "need QS_IN QS_OUT\n"); return 1; }
    std::vector<int> layers; { std::stringstream ss(lay_s); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::stoi(t)); }

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model(); llama_context * ctx = init->context();
    if (!model || !ctx) { fprintf(stderr, "init failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);
    for (int l : layers) llama_set_embeddings_layer_inp(ctx, (uint32_t) l, true);

    std::ifstream fin(in_p); FILE * fo = fopen(out_p, "wb");
    std::string line; int k = 0;
    std::vector<ggml_fp16_t> buf;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::string text = unescape(line);
        std::vector<llama_token> toks = common_tokenize(ctx, text, false, true);
        const int n = (int) toks.size();
        if (n > (int) params.n_batch) { fprintf(stderr, "prompt %d too long %d\n", k, n); return 1; }
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch b(ctx);
        for (int i = 0; i < n; ++i) b.add(toks[i], i, 0, use_emb || i == n - 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "decode failed %d\n", k); return 1; }
        int32_t n32 = n; fwrite(&n32, 4, 1, fo); fwrite(toks.data(), 4, n, fo);
        std::vector<std::string> pcs(n);
        for (int i = 0; i < n; ++i) { char pb[256]; int L = llama_token_to_piece(vocab, toks[i], pb, sizeof(pb), 0, true); pcs[i] = std::string(pb, L < 0 ? 0 : L); int32_t L32 = (int32_t) pcs[i].size(); fwrite(&L32, 4, 1, fo); }
        for (int i = 0; i < n; ++i) fwrite(pcs[i].data(), 1, pcs[i].size(), fo);
        buf.resize((size_t) n * n_embd);
        for (int l : layers) {
            const float * e = llama_get_embeddings_layer_inp(ctx, (uint32_t) l);
            for (size_t j = 0; j < buf.size(); ++j) buf[j] = ggml_fp32_to_fp16(e[j]);
            fwrite(buf.data(), 2, buf.size(), fo);
        }
        if (use_emb) for (int i = 0; i < n; ++i) {
            const float * e = llama_get_embeddings_ith(ctx, i);
            for (int j = 0; j < n_embd; ++j) buf[(size_t) i * n_embd + j] = ggml_fp32_to_fp16(e[j]);
        }
        if (use_emb) fwrite(buf.data(), 2, buf.size(), fo);
        if (++k % 50 == 0) { fprintf(stderr, "done %d\n", k); fflush(fo); }
    }
    fclose(fo);
    fprintf(stderr, "ALL %d prompts, layers=%s +final, n_embd=%d\n", k, lay_s.c_str(), n_embd);
    llama_backend_free();
    return 0;
}
