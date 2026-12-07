// ple_sim: Flash-Next's n-gram table reads for a replayed token stream (replay.py stream), through caches.
//   ple_sim DIR OUTDIR [TRAIN_DIR]
// Reads DIR/params.txt, DIR/stream.bin and DIR/traces.tsv (and DIR/check_rows.txt, if replay.py check wrote it);
// TRAIN_DIR/stream.bin, if given, is a second set of sessions that the hot-row sidecar is also learned on.
// Each processed token reads 16 table rows, hashed from it and its two predecessors as llama.cpp's qwen4exp does
// (llm_graph_input_qwen4exp_ple::set_input), and one token-embedding row. Three access streams:
//   pages  the 4 KiB pages of the table rows (a row that crosses a page boundary reads both): the page cache
//   rows   the table rows themselves: a row cache that reads rows directly
//   pages+embd  the table pages and the token-embedding pages in one page cache
// LRU is computed exactly for every cache size at once from stack distances (the number of distinct items used since
// an item's previous use; a cache of C items hits when it is below C). Three scopes: the cache starts cold at every
// session, at every run (a run's sessions in the order they ran), or once for all runs. Belady's optimal policy and
// CLOCK give bounds at a few sizes, and a static hot-row sidecar is learned on half of the tasks and tested on the
// other half (and learned on TRAIN_DIR and tested on all). Writes TSV tables to OUTDIR.
//
//   ple_sim --hot CONFIG OUTDIR
// Hot sets kept apart from the page cache (Q1977: the table's most-used rows on a card): a static set of the K rows
// ranked highest on learning text never reaches the page cache or the disk, and every other row goes through an LRU
// page cache of a fixed size, cold at each run. Each test session uses a set learned without its exercise (the
// test's exercises fall in two halves; a learning session of an exercise in the tested half is left out). CONFIG lines:
//   test DIR                      the test sessions (replay.py stream output)
//   source NAME DIR...            learning text: one or more stream folders; the DIR "test" is the test set itself
//   set NAME RANK SOURCE[+...]    a hot set: RANK count (row reads) or df (sessions that read the row) on the sources;
//                                 RANK random (no learning: a fixed shuffle of all rows), oracle-count or oracle-df
//                                 (learned on all test sessions, both halves: the best any static set could do)
//   sizes GB...                   hot-set sizes in GB of 90-byte rows (10^9 bytes); 0 is the baseline
//   caches MiB...                 page-cache sizes
//   threads N                     sets evaluated in parallel
// Writes OUTDIR/hot_reads.tsv, hot_sets.tsv and halves.tsv.
#include <algorithm>
#include <atomic>
#include <random>
#include <thread>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
static const u32 INF = UINT32_MAX;

struct Rec { int32_t trace, req, kind, t0, t1, t2; };

struct Params {
    int ngram = 0, per = 0;
    int64_t eos = 0;
    std::vector<u64> mult, offs, voc;
    u64 table_rows = 0, table_rb = 0, table_off = 0, embd_rows = 0, embd_rb = 0, embd_off = 0, page = 4096;
};

static Params read_params(const std::string & path) {
    Params p;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string k;
        is >> k;
        std::vector<u64> v;
        for (u64 x; is >> x;) v.push_back(x);
        if (v.empty()) continue;
        if (k == "ngram_size") p.ngram = (int) v[0];
        else if (k == "heads_per_ngram") p.per = (int) v[0];
        else if (k == "eos") p.eos = (int64_t) v[0];
        else if (k == "multipliers") p.mult = v;
        else if (k == "offsets") p.offs = v;
        else if (k == "vocab") p.voc = v;
        else if (k == "table_rows") p.table_rows = v[0];
        else if (k == "table_row_bytes") p.table_rb = v[0];
        else if (k == "table_offset") p.table_off = v[0];
        else if (k == "embd_rows") p.embd_rows = v[0];
        else if (k == "embd_row_bytes") p.embd_rb = v[0];
        else if (k == "embd_offset") p.embd_off = v[0];
        else if (k == "page") p.page = v[0];
    }
    if (p.ngram < 2 || p.per < 1 || p.offs.size() != (size_t) (p.ngram - 1) * p.per || p.voc.size() != p.offs.size()) {
        fprintf(stderr, "bad params in %s\n", path.c_str());
        exit(1);
    }
    return p;
}

// the 16 rows of one token, exactly as set_input() computes them
static void hash_rows(const Params & p, const Rec & r, u32 * out) {
    int64_t ctx[8];
    ctx[0] = r.t0;
    const int32_t prev[2] = { r.t1, r.t2 };
    bool cut = false;
    for (int s = 1; s < p.ngram; ++s) {
        const int64_t t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == p.eos;
        ctx[s] = cut ? p.eos : t;
    }
    for (int n = 2; n <= p.ngram; ++n) {
        u64 mixed = (u64) ctx[0] * p.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (u64) ctx[j] * p.mult[j];
        const int base = (n - 2) * p.per;
        for (int g = 0; g < p.per; ++g) {
            const int h = base + g;
            out[h] = (u32) (mixed % p.voc[h] + p.offs[h]);
        }
    }
}

struct Fenwick {
    std::vector<int32_t> t;
    void reset(size_t n) { t.assign(n + 1, 0); }
    void add(size_t i, int32_t v) { for (; i < t.size(); i += i & (0 - i)) t[i] += v; }
    int64_t sum(size_t i) const { int64_t s = 0; for (; i > 0; i -= i & (0 - i)) s += t[i]; return s; }
};

// LRU stack distance of every access; segments start at the given access indices (the cache is cold there)
static std::vector<u32> lru_distances(const std::vector<u32> & ids, const std::vector<size_t> & seg, u64 space) {
    std::vector<u32> dist(ids.size());
    std::vector<int32_t> last_t(space, 0), last_s(space, -1);
    Fenwick fw;
    for (size_t s = 0; s < seg.size(); ++s) {
        const size_t a = seg[s], b = s + 1 < seg.size() ? seg[s + 1] : ids.size();
        fw.reset(b - a);
        for (size_t i = a; i < b; ++i) {
            const u32 id = ids[i];
            const size_t t = i - a + 1;
            if (last_s[id] == (int32_t) s) {
                const size_t tp = (size_t) last_t[id];
                dist[i] = (u32) (fw.sum(t - 1) - fw.sum(tp));
                fw.add(tp, -1);
            } else {
                dist[i] = INF;
            }
            fw.add(t, 1);
            last_s[id] = (int32_t) s;
            last_t[id] = (int32_t) t;
        }
    }
    return dist;
}

// misses of Belady's optimal policy (evict the item used furthest in the future) at a capacity of C items
static std::vector<uint8_t> opt_misses(const std::vector<u32> & ids, const std::vector<size_t> & seg, u64 space, u64 C) {
    std::vector<uint8_t> miss(ids.size(), 0);
    std::vector<u32> next(ids.size(), INF);
    std::vector<u32> cur(space, INF);
    std::vector<uint8_t> in(space, 0);
    for (size_t s = 0; s < seg.size(); ++s) {
        const size_t a = seg[s], b = s + 1 < seg.size() ? seg[s + 1] : ids.size();
        {
            std::unordered_map<u32, u32> seen;
            for (size_t i = b; i-- > a;) {
                auto it = seen.find(ids[i]);
                next[i] = it == seen.end() ? INF : it->second;
                seen[ids[i]] = (u32) i;
            }
        }
        std::priority_queue<std::pair<u32, u32>> heap;  // (next use, id); stale entries skipped
        u64 size = 0;
        for (size_t i = a; i < b; ++i) {
            const u32 id = ids[i];
            if (in[id]) {
                cur[id] = next[i];
                heap.push({ next[i], id });
                continue;
            }
            miss[i] = 1;
            if (size == C) {
                while (true) {
                    auto [n, x] = heap.top();
                    heap.pop();
                    if (in[x] && cur[x] == n) { in[x] = 0; --size; break; }
                }
            }
            in[id] = 1;
            cur[id] = next[i];
            heap.push({ next[i], id });
            ++size;
        }
        for (size_t i = a; i < b; ++i) { in[ids[i]] = 0; cur[ids[i]] = INF; }
    }
    return miss;
}

// misses of a CLOCK cache (second chance, the reference bit set on insert) of C items
static std::vector<uint8_t> clock_misses(const std::vector<u32> & ids, const std::vector<size_t> & seg, u64 space, u64 C) {
    std::vector<uint8_t> miss(ids.size(), 0);
    std::vector<u32> where(space, INF);
    std::vector<u32> slot(C, INF);
    std::vector<uint8_t> ref(C, 0);
    for (size_t s = 0; s < seg.size(); ++s) {
        const size_t a = seg[s], b = s + 1 < seg.size() ? seg[s + 1] : ids.size();
        size_t hand = 0, used = 0;
        for (size_t i = a; i < b; ++i) {
            const u32 id = ids[i];
            if (where[id] != INF) { ref[where[id]] = 1; continue; }
            miss[i] = 1;
            size_t k;
            if (used < C) {
                k = used++;
            } else {
                while (ref[hand]) { ref[hand] = 0; hand = (hand + 1) % C; }
                k = hand;
                where[slot[k]] = INF;
                hand = (hand + 1) % C;
            }
            slot[k] = id;
            ref[k] = 1;
            where[id] = (u32) k;
        }
        for (size_t k = 0; k < std::min<size_t>(used, C); ++k) { where[slot[k]] = INF; slot[k] = INF; ref[k] = 0; }
    }
    return miss;
}

struct Stream {
    std::string name;
    std::vector<u32> ids;   // item per access
    std::vector<u32> tok;   // token (record) index per access
    u64 space = 0;          // ids are below this
    u64 item_bytes = 0;     // bytes one cached item takes
};

static std::vector<size_t> segments(const Stream & st, const std::vector<int> & key_of_tok) {
    std::vector<size_t> seg;
    int last = -2;
    for (size_t i = 0; i < st.tok.size(); ++i) {
        const int k = key_of_tok[st.tok[i]];
        if (k != last) { seg.push_back(i); last = k; }
    }
    return seg;
}

static std::string fmt_bytes(u64 b) {
    char buf[64];
    if (b == 95000000) return "95 MB";
    if (b >= (1ull << 30)) snprintf(buf, sizeof buf, "%g GiB", (double) b / (1ull << 30));
    else snprintf(buf, sizeof buf, "%g MiB", (double) b / (1ull << 20));
    return buf;
}

// ---- hot sets (ple_sim --hot) ----

static std::vector<Rec> read_stream_file(const std::string & d) {
    std::vector<Rec> v;
    FILE * f = fopen((d + "/stream.bin").c_str(), "rb");
    if (!f) { fprintf(stderr, "no %s/stream.bin\n", d.c_str()); exit(1); }
    Rec r;
    while (fread(&r, sizeof r, 1, f) == 1) v.push_back(r);
    fclose(f);
    return v;
}

static std::vector<std::string> split_tabs(const std::string & s) {
    std::vector<std::string> v;
    size_t a = 0;
    while (true) {
        const size_t b = s.find('\t', a);
        v.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return v;
}

struct TraceInfo { int run = 0, task = 0; std::string task_name; };

// traces.tsv: trace, run, task, tag, n_requests[, task_name]
static std::map<int, TraceInfo> read_traces(const std::string & dir) {
    std::map<int, TraceInfo> m;
    std::ifstream f(dir + "/traces.tsv");
    if (!f) { fprintf(stderr, "no %s/traces.tsv\n", dir.c_str()); exit(1); }
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        const auto v = split_tabs(line);
        if (v.size() < 3) continue;
        TraceInfo t;
        t.run = atoi(v[1].c_str());
        t.task = atoi(v[2].c_str());
        t.task_name = v.size() >= 6 ? v[5] : std::to_string(t.task);
        m[atoi(v[0].c_str())] = t;
    }
    return m;
}

// an agent-check task's exercise ("bugfix-python-phone-number" -> "phone-number"): the same exercise in two languages
// shares its description, so both land in one half
static std::string exercise_of(const std::string & task) {
    if (task.rfind("bugfix-", 0) == 0) {
        const size_t p = task.find('-', 7);
        if (p != std::string::npos) return task.substr(p + 1);
    }
    return task;
}

// a learning or test set: every token's rows, its global session id, and each session's half (-1: no test exercise)
struct RowSet {
    std::string name;
    std::vector<u32> rows;      // H per token
    std::vector<u32> trace;     // global session id per token
    size_t tokens = 0, sessions = 0;
};

// the first K rows by score, highest first; ties (and rows never read) in the order of the fixed shuffle perm
static std::vector<u32> top_rows(const std::vector<u32> & score, const std::vector<u32> & perm, u64 K) {
    const u32 CAP = 1u << 20;
    std::vector<u64> hist(CAP, 0);
    for (u32 s : score) hist[std::min(s, CAP - 1)]++;
    u64 acc = 0;
    u32 thr = 0;
    for (u32 b = CAP; b-- > 0;) {
        if (acc + hist[b] >= K) { thr = b; break; }
        acc += hist[b];
    }
    std::vector<u64> off(CAP, 0);
    u64 pos = 0;
    for (u32 b = CAP; b-- > thr + 1;) { off[b] = pos; pos += hist[b]; }
    off[thr] = pos;
    const u64 need = K - pos;
    std::vector<u32> out(K);
    u64 taken = 0;
    for (u32 r : perm) {
        const u32 b = std::min(score[r], CAP - 1);
        if (b > thr) out[off[b]++] = r;
        else if (b == thr && taken < need) { out[off[b]++] = r; ++taken; }
    }
    return out;
}

static int hot_main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s --hot CONFIG OUTDIR\n", argv[0]);
        return 1;
    }
    const std::string out = argv[3];
    std::string test_dir;
    std::vector<std::pair<std::string, std::vector<std::string>>> src_cfg;
    struct SetCfg { std::string name, rank; std::vector<std::string> sources; };
    std::vector<SetCfg> sets;
    std::vector<double> sizes_gb;
    std::vector<u64> caches;
    int n_threads = 4;
    {
        std::ifstream f(argv[2]);
        if (!f) { fprintf(stderr, "no config %s\n", argv[2]); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.find('#') != std::string::npos) line = line.substr(0, line.find('#'));
            std::istringstream is(line);
            std::string k;
            if (!(is >> k)) continue;
            std::vector<std::string> v;
            for (std::string x; is >> x;) v.push_back(x);
            if (k == "test" && v.size() == 1) test_dir = v[0];
            else if (k == "source" && v.size() >= 2) src_cfg.push_back({ v[0], std::vector<std::string>(v.begin() + 1, v.end()) });
            else if (k == "set" && v.size() >= 2) {
                SetCfg s{ v[0], v[1], {} };
                if (v.size() > 2) {
                    std::string x = v[2];
                    for (size_t a = 0;;) {
                        const size_t b = x.find('+', a);
                        s.sources.push_back(x.substr(a, b == std::string::npos ? std::string::npos : b - a));
                        if (b == std::string::npos) break;
                        a = b + 1;
                    }
                }
                sets.push_back(s);
            } else if (k == "sizes") for (auto & x : v) sizes_gb.push_back(atof(x.c_str()));
            else if (k == "caches") for (auto & x : v) caches.push_back((u64) atoll(x.c_str()) << 20);
            else if (k == "threads" && v.size() == 1) n_threads = std::max(1, atoi(v[0].c_str()));
            else { fprintf(stderr, "bad config line: %s\n", line.c_str()); return 1; }
        }
    }
    if (test_dir.empty() || sets.empty() || sizes_gb.empty() || caches.empty()) {
        fprintf(stderr, "the config needs test, set, sizes and caches\n");
        return 1;
    }
    std::sort(sizes_gb.begin(), sizes_gb.end());
    const Params P = read_params(test_dir + "/params.txt");
    const int H = (int) P.offs.size();
    const u64 N = P.table_rows, PG = P.page;
    const u64 table_pages = (P.table_off + P.table_rows * P.table_rb + PG - 1) / PG;
    std::vector<u64> Ks;
    for (double g : sizes_gb) Ks.push_back(std::min<u64>(N, (u64) (g * 1e9 / (double) P.table_rb)));
    const u64 Kmax = Ks.back();

    // the test set
    const std::vector<Rec> trec = read_stream_file(test_dir);
    const auto ttr = read_traces(test_dir);
    const size_t T = trec.size();
    std::map<std::string, int> half_of_ex;  // the test's exercises, sorted, alternate between the halves
    {
        std::set<std::string> ex;
        for (auto & kv : ttr) ex.insert(exercise_of(kv.second.task_name));
        int i = 0;
        for (auto & e : ex) half_of_ex[e] = i++ % 2;
    }
    std::vector<int8_t> half_of_trace;  // by global session id
    auto half_of = [&](const std::string & task) {
        auto it = half_of_ex.find(exercise_of(task));
        return (int8_t) (it == half_of_ex.end() ? -1 : it->second);
    };
    RowSet test{ "test" };
    {
        std::map<int, u32> gid;
        test.rows.resize(T * H);
        test.trace.resize(T);
        for (size_t i = 0; i < T; ++i) {
            hash_rows(P, trec[i], &test.rows[i * H]);
            auto it = gid.find(trec[i].trace);
            if (it == gid.end()) {
                it = gid.emplace(trec[i].trace, (u32) half_of_trace.size()).first;
                half_of_trace.push_back(half_of(ttr.at(trec[i].trace).task_name));
            }
            test.trace[i] = it->second;
        }
        test.tokens = T;
        test.sessions = gid.size();
    }
    for (u32 r : test.rows) if (r >= N) { fprintf(stderr, "row %u out of range\n", r); return 1; }
    std::vector<int> run_of(T), kind_of(T), cls_of(T), thalf(T);
    {
        std::map<int, int> first_req_run, first_req_trace;
        for (size_t i = 0; i < T; ++i) {
            run_of[i] = ttr.at(trec[i].trace).run;
            kind_of[i] = trec[i].kind;
            thalf[i] = half_of_trace[test.trace[i]];
            if (!first_req_run.count(run_of[i])) first_req_run[run_of[i]] = trec[i].req;
            if (!first_req_trace.count(trec[i].trace)) first_req_trace[trec[i].trace] = trec[i].req;
        }
        for (size_t i = 0; i < T; ++i)
            cls_of[i] = trec[i].req == first_req_run[run_of[i]] ? 0 : trec[i].req == first_req_trace[trec[i].trace] ? 1 : 2;
    }

    // learning sources
    std::vector<RowSet> sources;
    for (auto & sc : src_cfg) {
        RowSet s{ sc.first };
        for (auto & d : sc.second) {
            if (d == "test") {
                s.rows.insert(s.rows.end(), test.rows.begin(), test.rows.end());
                s.trace.insert(s.trace.end(), test.trace.begin(), test.trace.end());
                s.tokens += test.tokens;
                s.sessions += test.sessions;
                continue;
            }
            const std::vector<Rec> rec = read_stream_file(d);
            const auto tr = read_traces(d);
            std::map<int, u32> gid;
            const size_t base = s.rows.size();
            s.rows.resize(base + rec.size() * H);
            for (size_t i = 0; i < rec.size(); ++i) {
                hash_rows(P, rec[i], &s.rows[base + i * H]);
                auto it = gid.find(rec[i].trace);
                if (it == gid.end()) {
                    it = gid.emplace(rec[i].trace, (u32) half_of_trace.size()).first;
                    half_of_trace.push_back(half_of(tr.at(rec[i].trace).task_name));
                }
                s.trace.push_back(it->second);
            }
            s.tokens += rec.size();
            s.sessions += gid.size();
        }
        printf("source %s: %zu tokens, %zu sessions\n", s.name.c_str(), s.tokens, s.sessions);
        fflush(stdout);
        sources.push_back(std::move(s));
    }
    auto source_index = [&](const std::string & n) {
        for (size_t i = 0; i < sources.size(); ++i) if (sources[i].name == n) return (int) i;
        fprintf(stderr, "no source %s\n", n.c_str());
        exit(1);
    };
    for (auto & s : sets) {
        for (auto & n : s.sources) source_index(n);
        if ((s.rank == "count" || s.rank == "df") && s.sources.empty()) { fprintf(stderr, "set %s has no sources\n", s.name.c_str()); return 1; }
    }

    // a fixed shuffle of all rows: the order of ties, and the random set
    std::vector<u32> perm(N);
    std::iota(perm.begin(), perm.end(), 0u);
    {
        std::mt19937_64 rng(1977);
        for (u64 i = N - 1; i > 0; --i) std::swap(perm[i], perm[rng() % (i + 1)]);
    }

    {
        FILE * f = fopen((out + "/halves.tsv").c_str(), "w");
        fprintf(f, "exercise\thalf\ttest_sessions\ttest_tokens\n");
        std::map<std::string, std::pair<std::set<int>, size_t>> per;  // exercise -> (sessions, tokens)
        for (size_t i = 0; i < T; ++i) {
            if (i && trec[i].trace == trec[i - 1].trace) { per[exercise_of(ttr.at(trec[i].trace).task_name)].second++; continue; }
            auto & e = per[exercise_of(ttr.at(trec[i].trace).task_name)];
            e.first.insert(trec[i].trace);
            e.second++;
        }
        for (auto & kv : half_of_ex)
            fprintf(f, "%s\t%s\t%zu\t%zu\n", kv.first.c_str(), kv.second ? "B" : "A", per[kv.first].first.size(), per[kv.first].second);
        fclose(f);
    }

    const char * cls_name[4] = { "all", "run_first", "session_first", "later" };
    std::vector<std::string> reads_out(sets.size()), sets_out(sets.size());
    std::atomic<size_t> next{ 0 };
    auto work = [&]() {
        for (size_t si; (si = next++) < sets.size();) {
            const SetCfg & sc = sets[si];
            std::string so;
            // the ranking for each half (0, 1), or one for both
            std::vector<u32> ord[2];
            const bool oracle = sc.rank.rfind("oracle-", 0) == 0;
            const std::string rank = oracle ? sc.rank.substr(7) : sc.rank;
            if (rank == "random") {
                ord[0].assign(perm.begin(), perm.begin() + Kmax);
            } else if (rank == "count" || rank == "df") {
                for (int h = 0; h < (oracle ? 1 : 2); ++h) {
                    std::vector<u32> score(N, 0), last;
                    if (rank == "df") last.assign(N, INF);
                    std::vector<const RowSet *> use;
                    if (oracle) use.push_back(&test);
                    else for (auto & n : sc.sources) use.push_back(&sources[source_index(n)]);
                    u64 ltok = 0, nsess = 0;
                    std::vector<uint8_t> seen(half_of_trace.size(), 0);
                    for (const RowSet * s : use) {
                        for (size_t t = 0; t < s->trace.size(); ++t) {
                            const u32 tr = s->trace[t];
                            if (!oracle && half_of_trace[tr] == h) continue;
                            ++ltok;
                            nsess += !seen[tr];
                            seen[tr] = 1;
                            const u32 * rr = &s->rows[t * H];
                            for (int k = 0; k < H; ++k) {
                                const u32 r = rr[k];
                                if (rank == "count") score[r] += score[r] != UINT32_MAX;
                                else if (last[r] != tr) { last[r] = tr; ++score[r]; }
                            }
                        }
                    }
                    u64 nz = 0;
                    for (u32 x : score) nz += x != 0;
                    char buf[256];
                    snprintf(buf, sizeof buf, "%s\t%s\t%s\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n", sc.name.c_str(), sc.rank.c_str(),
                             oracle ? "both" : h ? "B" : "A", ltok, nsess, nz);
                    so += buf;
                    ord[h] = top_rows(score, perm, Kmax);
                }
            } else {
                fprintf(stderr, "unknown rank %s\n", sc.rank.c_str());
                exit(1);
            }
            if (ord[1].empty()) ord[1] = ord[0];
            sets_out[si] = so;

            std::string ro, src_join;
            for (size_t q = 0; q < sc.sources.size(); ++q) src_join += (q ? "+" : "") + sc.sources[q];
            if (src_join.empty()) src_join = "-";
            std::vector<uint8_t> hot(N, 0);
            u64 prevK = 0;
            for (size_t ki = 0; ki < Ks.size(); ++ki) {
                const u64 K = Ks[ki];
                for (u64 i = prevK; i < K; ++i) { hot[ord[0][i]] |= 1; hot[ord[1][i]] |= 2; }
                prevK = K;
                Stream rest{ "rest" };
                rest.space = table_pages;
                u64 rows_n[4][2] = {}, hits[4][2] = {}, ntok[4][2] = {};
                for (size_t i = 0; i < T; ++i) { ntok[0][kind_of[i]]++; ntok[1 + cls_of[i]][kind_of[i]]++; }
                for (size_t i = 0; i < T; ++i) {
                    const uint8_t hb = (uint8_t) (1u << (thalf[i] < 0 ? 0 : thalf[i]));
                    const int kd = kind_of[i], c = 1 + cls_of[i];
                    for (int k = 0; k < H; ++k) {
                        const u32 r = test.rows[i * H + k];
                        rows_n[0][kd]++; rows_n[c][kd]++;
                        if (hot[r] & hb) { hits[0][kd]++; hits[c][kd]++; continue; }
                        const u64 o = P.table_off + (u64) r * P.table_rb;
                        for (u64 p = o / PG; p <= (o + P.table_rb - 1) / PG; ++p) { rest.ids.push_back((u32) p); rest.tok.push_back((u32) i); }
                    }
                }
                const std::vector<u32> d = lru_distances(rest.ids, segments(rest, run_of), rest.space);
                for (u64 C : caches) {
                    const u64 items = C / PG;
                    u64 rd[4][2] = {}, pa[4][2] = {};
                    for (size_t a = 0; a < d.size(); ++a) {
                        const size_t i = rest.tok[a];
                        const int kd = kind_of[i], c = 1 + cls_of[i];
                        const bool miss = d[a] >= items;
                        pa[0][kd]++; pa[c][kd]++;
                        rd[0][kd] += miss; rd[c][kd] += miss;
                    }
                    for (int c = 0; c < 4; ++c)
                        for (int kd = 0; kd < 2; ++kd) {
                            char buf[512];
                            snprintf(buf, sizeof buf,
                                     "%s\t%s\t%s\t%g\t%" PRIu64 "\t%" PRIu64 "\t%s\t%" PRIu64 "\t%s\t%s\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%.4f\n",
                                     sc.name.c_str(), sc.rank.c_str(), src_join.c_str(),
                                     sizes_gb[ki], K, K * P.table_rb, fmt_bytes(C).c_str(), C, kd ? "decode" : "prefill", cls_name[c],
                                     ntok[c][kd], rows_n[c][kd], hits[c][kd], pa[c][kd], rd[c][kd],
                                     ntok[c][kd] ? (double) rd[c][kd] / ntok[c][kd] : 0.0);
                            ro += buf;
                        }
                }
            }
            reads_out[si] = ro;
            printf("set %s done\n", sc.name.c_str());
            fflush(stdout);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(work);
    for (auto & th : pool) th.join();

    FILE * f = fopen((out + "/hot_reads.tsv").c_str(), "w");
    fprintf(f, "set\trank\tsources\tsize_gb\thot_rows\thot_bytes\tcache\tcache_bytes\tkind\tclass\ttokens\trow_reads\thot_row_hits\tpage_accesses\tpage_reads\treads_per_token\n");
    for (auto & s : reads_out) fputs(s.c_str(), f);
    fclose(f);
    f = fopen((out + "/hot_sets.tsv").c_str(), "w");
    fprintf(f, "set\trank\thalf\tlearning_tokens\tlearning_sessions\trows_read\n");
    for (auto & s : sets_out) fputs(s.c_str(), f);
    fclose(f);
    printf("done: %zu test tokens, %zu sessions, %zu sets, %zu sizes\n", T, test.sessions, sets.size(), Ks.size());
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--hot") return hot_main(argc, argv);
    if (argc < 3) {
        fprintf(stderr, "usage: %s DIR OUTDIR [TRAIN_DIR]\n       %s --hot CONFIG OUTDIR\n", argv[0], argv[0]);
        return 1;
    }
    const std::string dir = argv[1], out = argv[2];
    const Params P = read_params(dir + "/params.txt");

    auto read_stream = [](const std::string & d) {
        std::vector<Rec> v;
        FILE * f = fopen((d + "/stream.bin").c_str(), "rb");
        if (!f) { fprintf(stderr, "no %s/stream.bin\n", d.c_str()); exit(1); }
        Rec r;
        while (fread(&r, sizeof r, 1, f) == 1) v.push_back(r);
        fclose(f);
        return v;
    };
    std::vector<Rec> recs = read_stream(dir);
    std::vector<u32> train_rows;  // the rows of another set of sessions, for the sidecar
    if (argc > 3) {
        for (const Rec & r : read_stream(argv[3])) {
            u32 rr[64];
            hash_rows(P, r, rr);
            train_rows.insert(train_rows.end(), rr, rr + P.offs.size());
        }
    }
    std::map<int, std::pair<int, int>> trace_run_task;  // trace -> (run, task)
    {
        std::ifstream f(dir + "/traces.tsv");
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            std::istringstream is(line);
            int tr, run, task;
            is >> tr >> run >> task;
            trace_run_task[tr] = { run, task };
        }
    }
    const size_t T = recs.size();
    const int H = (int) P.offs.size();
    std::vector<int> run_of(T), trace_of(T), task_of(T), kind_of(T);
    for (size_t i = 0; i < T; ++i) {
        trace_of[i] = recs[i].trace;
        run_of[i] = trace_run_task.at(recs[i].trace).first;
        task_of[i] = trace_run_task.at(recs[i].trace).second;
        kind_of[i] = recs[i].kind;
    }

    std::vector<u32> rows(T * H);
    for (size_t i = 0; i < T; ++i) hash_rows(P, recs[i], &rows[i * H]);
    for (u32 r : rows) if (r >= P.table_rows) { fprintf(stderr, "row %u out of range\n", r); return 1; }

    // the Python implementation's rows of the first records, if present
    {
        std::ifstream f(dir + "/check_rows.txt");
        if (f) {
            std::string line;
            size_t n = 0, bad = 0;
            while (std::getline(f, line) && n < T) {
                std::istringstream is(line);
                for (int h = 0; h < H; ++h) { u64 x; is >> x; bad += x != rows[n * H + h]; }
                ++n;
            }
            printf("check_rows: %zu tokens compared, %zu rows differ\n", n, bad);
            if (bad) return 1;
        }
    }

    const u64 PG = P.page;
    const u64 table_pages = (P.table_off + P.table_rows * P.table_rb + PG - 1) / PG;
    const u64 embd_first = P.embd_off / PG, embd_pages = (P.embd_off + P.embd_rows * P.embd_rb + PG - 1) / PG - embd_first;

    Stream pages{ "pages" }, rowst{ "rows" }, both{ "pages+embd" };
    pages.space = table_pages; pages.item_bytes = PG;
    rowst.space = P.table_rows; rowst.item_bytes = P.table_rb;
    both.space = table_pages + embd_pages; both.item_bytes = PG;
    std::vector<uint8_t> acc_group;  // per rows-stream access: 0 bigram head, 1 trigram head
    u64 straddle = 0;
    for (size_t i = 0; i < T; ++i) {
        for (int h = 0; h < H; ++h) {
            const u32 r = rows[i * H + h];
            rowst.ids.push_back(r);
            rowst.tok.push_back((u32) i);
            acc_group.push_back(h < P.per ? 0 : 1);
            const u64 o = P.table_off + (u64) r * P.table_rb;
            const u64 p1 = o / PG, p2 = (o + P.table_rb - 1) / PG;
            for (u64 p = p1; p <= p2; ++p) {
                pages.ids.push_back((u32) p); pages.tok.push_back((u32) i);
                both.ids.push_back((u32) p); both.tok.push_back((u32) i);
            }
            straddle += p2 != p1;
        }
        const u64 e = P.embd_off + (u64) recs[i].t0 * P.embd_rb;
        for (u64 p = e / PG; p <= (e + P.embd_rb - 1) / PG; ++p) {
            both.ids.push_back((u32) (table_pages + p - embd_first)); both.tok.push_back((u32) i);
        }
    }

    u64 n_kind[2] = { 0, 0 };
    for (size_t i = 0; i < T; ++i) n_kind[kind_of[i]]++;
    std::set<int> runs_set, traces_set;
    for (size_t i = 0; i < T; ++i) { runs_set.insert(run_of[i]); traces_set.insert(trace_of[i]); }

    FILE * sm = fopen((out + "/summary.tsv").c_str(), "w");
    fprintf(sm, "key\tvalue\n");
    fprintf(sm, "runs\t%zu\nsessions\t%zu\ntokens\t%zu\nprefill_tokens\t%" PRIu64 "\ndecode_tokens\t%" PRIu64 "\n",
            runs_set.size(), traces_set.size(), T, n_kind[0], n_kind[1]);
    fprintf(sm, "rows_per_token\t%d\ntable_row_bytes\t%" PRIu64 "\ntable_bytes\t%" PRIu64 "\ntable_pages\t%" PRIu64 "\n",
            H, P.table_rb, P.table_rows * P.table_rb, table_pages);
    fprintf(sm, "page_reads_per_token_uncached\t%.4f\nrows_crossing_a_page_boundary\t%.4f\n",
            (double) pages.ids.size() / T, (double) straddle / rowst.ids.size());
    fprintf(sm, "embd_row_bytes\t%" PRIu64 "\nembd_bytes\t%" PRIu64 "\n", P.embd_rb, P.embd_rows * P.embd_rb);

    // distinct table pages per 512-token prefill micro-batch (the rows of a micro-batch are prefetched together)
    {
        std::vector<u32> seen(table_pages, INF);
        std::vector<u32> ub_pages;
        size_t i = 0;
        u32 ub_id = 0;
        while (i < T) {
            if (kind_of[i] != 0) { ++i; continue; }
            size_t j = i;
            while (j < T && kind_of[j] == 0 && recs[j].req == recs[i].req && j - i < 512) ++j;
            if (j - i == 512) {
                u32 d = 0;
                for (size_t k = i; k < j; ++k)
                    for (int h = 0; h < H; ++h) {
                        const u64 o = P.table_off + (u64) rows[k * H + h] * P.table_rb;
                        for (u64 p = o / PG; p <= (o + P.table_rb - 1) / PG; ++p)
                            if (seen[p] != ub_id) { seen[p] = ub_id; ++d; }
                    }
                ub_pages.push_back(d);
                ++ub_id;
            }
            i = j;
        }
        if (!ub_pages.empty()) {
            std::sort(ub_pages.begin(), ub_pages.end());
            const double mean = std::accumulate(ub_pages.begin(), ub_pages.end(), 0.0) / ub_pages.size();
            fprintf(sm, "full_prefill_microbatches\t%zu\ndistinct_pages_per_512_microbatch_mean\t%.1f\n"
                        "distinct_pages_per_512_microbatch_median\t%u\ndistinct_pages_per_512_microbatch_min\t%u\n",
                    ub_pages.size(), mean, ub_pages[ub_pages.size() / 2], ub_pages.front());
        }
    }

    // working sets: distinct rows and pages per session, per run and in all
    {
        FILE * f = fopen((out + "/working_set.tsv").c_str(), "w");
        fprintf(f, "scope\tunits\trows_median\trows_max\tpages_median\tpages_max\tGiB_of_pages_median\tGiB_of_pages_max\ttable_share_max\n");
        for (int sc = 0; sc < 3; ++sc) {
            const std::vector<int> & key = sc == 0 ? trace_of : run_of;
            std::map<int, std::pair<u64, u64>> per;  // key -> (distinct rows, distinct pages)
            std::vector<int32_t> rseen(P.table_rows, -1), pseen(table_pages, -1);
            for (size_t a = 0; a < rowst.ids.size(); ++a) {
                const int k = sc == 2 ? 0 : key[rowst.tok[a]];
                if (rseen[rowst.ids[a]] != k) { rseen[rowst.ids[a]] = k; per[k].first++; }
            }
            for (size_t a = 0; a < pages.ids.size(); ++a) {
                const int k = sc == 2 ? 0 : key[pages.tok[a]];
                if (pseen[pages.ids[a]] != k) { pseen[pages.ids[a]] = k; per[k].second++; }
            }
            std::vector<u64> r, p;
            for (auto & kv : per) { r.push_back(kv.second.first); p.push_back(kv.second.second); }
            std::sort(r.begin(), r.end());
            std::sort(p.begin(), p.end());
            const char * name = sc == 0 ? "session" : sc == 1 ? "run" : "all";
            fprintf(f, "%s\t%zu\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%.3f\t%.3f\t%.4f\n", name, r.size(),
                    r[r.size() / 2], r.back(), p[p.size() / 2], p.back(), p[p.size() / 2] * (double) PG / (1ull << 30),
                    p.back() * (double) PG / (1ull << 30), (double) p.back() / table_pages);
        }
        fclose(f);
    }

    const std::vector<u64> caps = { 16ull << 20, 32ull << 20, 64ull << 20, 95000000ull, 128ull << 20, 256ull << 20,
                                    384ull << 20, 512ull << 20, 768ull << 20, 1ull << 30, 3ull << 29, 2ull << 30,
                                    5ull << 29, 3ull << 30, 4ull << 30, 6ull << 30, 8ull << 30, 12ull << 30,
                                    16ull << 30, 24ull << 30, 32ull << 30 };
    const char * scope_name[3] = { "session", "run", "all" };
    std::vector<int> zero(T, 0);

    FILE * cv = fopen((out + "/lru_curve.tsv").c_str(), "w");
    fprintf(cv, "stream\tscope\tkind\tpart\tcache\tcache_bytes\tcache_items\taccesses\ttokens\thit_rate\tmisses_per_token\n");
    std::vector<u32> pages_run_dist, rows_run_dist, both_run_dist;
    for (Stream * st : { &pages, &rowst, &both }) {
        for (int sc = 0; sc < 3; ++sc) {
            if (st != &pages && sc == 0) continue;
            const std::vector<size_t> seg = segments(*st, sc == 0 ? trace_of : sc == 1 ? run_of : zero);
            std::vector<u32> d = lru_distances(st->ids, seg, st->space);
            const int nparts = st == &rowst ? 3 : 1;
            for (int kind = 0; kind < 2; ++kind)
                for (int part = 0; part < nparts; ++part) {
                    std::vector<u32> v;
                    for (size_t a = 0; a < d.size(); ++a) {
                        if (kind_of[st->tok[a]] != kind) continue;
                        if (part > 0 && acc_group[a] != part - 1) continue;
                        v.push_back(d[a]);
                    }
                    std::sort(v.begin(), v.end());
                    const char * pname = part == 0 ? "all" : part == 1 ? "bigram" : "trigram";
                    for (u64 c : caps) {
                        const u64 items = c / st->item_bytes;
                        const u64 hits = std::lower_bound(v.begin(), v.end(), (u32) std::min<u64>(items, INF - 1)) - v.begin();
                        fprintf(cv, "%s\t%s\t%s\t%s\t%s\t%" PRIu64 "\t%" PRIu64 "\t%zu\t%" PRIu64 "\t%.4f\t%.3f\n",
                                st->name.c_str(), scope_name[sc], kind ? "decode" : "prefill", pname, fmt_bytes(c).c_str(),
                                c, items, v.size(), n_kind[kind], v.empty() ? 0.0 : (double) hits / v.size(),
                                (double) (v.size() - hits) / n_kind[kind]);
                    }
                }
            if (sc == 1) (st == &pages ? pages_run_dist : st == &rowst ? rows_run_dist : both_run_dist) = std::move(d);
            fflush(cv);
        }
    }
    fclose(cv);

    // per decoded token: the distribution of page reads at a few page-cache sizes (scope run)
    const std::vector<u64> tcaps = { 256ull << 20, 512ull << 20, 1ull << 30, 3ull << 29, 2ull << 30, 4ull << 30 };
    {
        FILE * f = fopen((out + "/token_reads.tsv").c_str(), "w");
        fprintf(f, "stream\tcache\tkind\tmean\tp50\tp90\tp99\tmax");
        for (int m = 0; m <= 20; ++m) fprintf(f, "\tshare_%d", m);
        fprintf(f, "\n");
        for (Stream * st : { &pages, &both }) {
            const std::vector<u32> & d = st == &pages ? pages_run_dist : both_run_dist;
            for (u64 c : tcaps) {
                const u64 items = c / PG;
                std::vector<u32> m(T, 0);
                for (size_t a = 0; a < d.size(); ++a) m[st->tok[a]] += d[a] >= items;
                for (int kind = 0; kind < 2; ++kind) {
                    std::vector<u32> v;
                    for (size_t i = 0; i < T; ++i) if (kind_of[i] == kind) v.push_back(m[i]);
                    std::sort(v.begin(), v.end());
                    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
                    fprintf(f, "%s\t%s\t%s\t%.3f\t%u\t%u\t%u\t%u", st->name.c_str(), fmt_bytes(c).c_str(),
                            kind ? "decode" : "prefill", mean, v[v.size() / 2], v[v.size() * 9 / 10], v[v.size() * 99 / 100], v.back());
                    for (u32 k = 0; k <= 20; ++k) {
                        const size_t n = std::upper_bound(v.begin(), v.end(), k) - std::lower_bound(v.begin(), v.end(), k);
                        fprintf(f, "\t%.4f", (double) n / v.size());
                    }
                    fprintf(f, "\n");
                }
            }
        }
        fclose(f);
    }

    // per request: prompt tokens processed, decoded tokens, and table page reads at a few sizes (scope run)
    {
        FILE * f = fopen((out + "/request_reads.tsv").c_str(), "w");
        fprintf(f, "trace\treq\tprefill_tokens\tdecode_tokens");
        for (u64 c : tcaps) fprintf(f, "\tprefill_reads_%s\tdecode_reads_%s", fmt_bytes(c).c_str(), fmt_bytes(c).c_str());
        fprintf(f, "\n");
        std::map<int, std::vector<u64>> acc;  // req -> counters
        std::map<int, int> req_trace;
        const size_t K = 2 + 2 * tcaps.size();
        for (size_t i = 0; i < T; ++i) {
            auto & v = acc[recs[i].req];
            if (v.empty()) v.assign(K, 0);
            v[kind_of[i]]++;
            req_trace[recs[i].req] = recs[i].trace;
        }
        for (size_t a = 0; a < pages_run_dist.size(); ++a) {
            const size_t i = pages.tok[a];
            auto & v = acc[recs[i].req];
            for (size_t c = 0; c < tcaps.size(); ++c)
                v[2 + 2 * c + kind_of[i]] += pages_run_dist[a] >= tcaps[c] / PG;
        }
        for (auto & kv : acc) {
            fprintf(f, "%d\t%d", req_trace[kv.first], kv.first);
            for (u64 x : kv.second) fprintf(f, "\t%" PRIu64, x);
            fprintf(f, "\n");
        }
        fclose(f);
    }

    // Belady's optimal policy and CLOCK at a few sizes (scope run), beside LRU
    {
        FILE * f = fopen((out + "/policies.tsv").c_str(), "w");
        fprintf(f, "stream\tpolicy\tcache\tcache_bytes\tprefill_hit_rate\tdecode_hit_rate\tprefill_misses_per_token\tdecode_misses_per_token\n");
        const std::vector<u64> pcaps = { 95000000ull, 256ull << 20, 512ull << 20, 1ull << 30, 2ull << 30, 4ull << 30 };
        for (Stream * st : { &pages, &rowst }) {
            const std::vector<size_t> seg = segments(*st, run_of);
            const std::vector<u32> & d = st == &pages ? pages_run_dist : rows_run_dist;
            for (u64 c : pcaps) {
                const u64 items = c / st->item_bytes;
                for (int pol = 0; pol < 3; ++pol) {
                    if (pol == 2 && st != &rowst) continue;
                    std::vector<uint8_t> miss;
                    if (pol == 1) miss = opt_misses(st->ids, seg, st->space, items);
                    if (pol == 2) miss = clock_misses(st->ids, seg, st->space, items);
                    u64 acc[2] = { 0, 0 }, mis[2] = { 0, 0 };
                    for (size_t a = 0; a < st->ids.size(); ++a) {
                        const int k = kind_of[st->tok[a]];
                        acc[k]++;
                        mis[k] += pol == 0 ? d[a] >= items : miss[a];
                    }
                    fprintf(f, "%s\t%s\t%s\t%" PRIu64 "\t%.4f\t%.4f\t%.3f\t%.3f\n", st->name.c_str(),
                            pol == 0 ? "LRU" : pol == 1 ? "OPT" : "CLOCK", fmt_bytes(c).c_str(), c,
                            1.0 - (double) mis[0] / acc[0], 1.0 - (double) mis[1] / acc[1],
                            (double) mis[0] / n_kind[0], (double) mis[1] / n_kind[1]);
                    fflush(f);
                }
            }
        }
        fclose(f);
    }

    // a static hot-row sidecar: the K rows used most in one half of the tasks, packed densely and kept resident;
    // tested on the sessions of the other half, whose other rows go through an LRU page cache of the rest of the budget
    {
        FILE * f = fopen((out + "/sidecar.tsv").c_str(), "w");
        fprintf(f, "split\tsidecar_rows\tsidecar_bytes\tbudget\tbudget_bytes\tkind\ttest_tokens\tsidecar_hit_share\tpage_hits_share\treads_per_token\n");
        const std::vector<u64> ks = { 0, 1ull << 20, 2ull << 20, 4ull << 20, 8ull << 20, 16ull << 20 };
        const std::vector<u64> budgets = { 512ull << 20, 1ull << 30, 2ull << 30, 4ull << 30 };
        for (int split = 0; split < 4; ++split) {
            // split 0: train on even tasks, test on odd; 1: the reverse; 2: train and test on all (an upper bound);
            // 3: train on another set of sessions (TRAIN_DIR), test on all
            if (split == 3 && train_rows.empty()) break;
            auto is_train = [&](size_t i) { return split == 2 || (task_of[i] % 2) == split; };
            auto is_test = [&](size_t i) { return split >= 2 || (task_of[i] % 2) != split; };
            std::vector<u32> freq(P.table_rows, 0);
            if (split == 3) {
                for (u32 r : train_rows) freq[r]++;
            } else {
                for (size_t a = 0; a < rowst.ids.size(); ++a) if (is_train(rowst.tok[a])) freq[rowst.ids[a]]++;
            }
            std::vector<u32> order;
            for (u32 r = 0; r < P.table_rows; ++r) if (freq[r]) order.push_back(r);
            std::sort(order.begin(), order.end(), [&](u32 x, u32 y) { return freq[x] > freq[y]; });
            std::vector<uint8_t> hot(P.table_rows, 0);
            u64 n_test[2] = { 0, 0 };
            for (size_t i = 0; i < T; ++i) if (is_test(i)) n_test[kind_of[i]]++;
            size_t marked = 0;
            for (u64 K : ks) {
                for (; marked < std::min<size_t>(K, order.size()); ++marked) hot[order[marked]] = 1;
                Stream rest{ "rest" };
                rest.space = table_pages;
                u64 side_hits[2] = { 0, 0 }, row_acc[2] = { 0, 0 };
                for (size_t a = 0; a < rowst.ids.size(); ++a) {
                    const size_t i = rowst.tok[a];
                    if (!is_test(i)) continue;
                    row_acc[kind_of[i]]++;
                    if (hot[rowst.ids[a]]) { side_hits[kind_of[i]]++; continue; }
                    const u64 o = P.table_off + (u64) rowst.ids[a] * P.table_rb;
                    for (u64 p = o / PG; p <= (o + P.table_rb - 1) / PG; ++p) { rest.ids.push_back((u32) p); rest.tok.push_back((u32) i); }
                }
                const std::vector<u32> d = lru_distances(rest.ids, segments(rest, run_of), rest.space);
                const u64 side_bytes = (K * P.table_rb + PG - 1) / PG * PG;
                for (u64 B : budgets) {
                    if (side_bytes >= B) continue;
                    const u64 items = (B - side_bytes) / PG;
                    u64 reads[2] = { 0, 0 }, pacc[2] = { 0, 0 };
                    for (size_t a = 0; a < d.size(); ++a) {
                        const int k = kind_of[rest.tok[a]];
                        pacc[k]++;
                        reads[k] += d[a] >= items;
                    }
                    for (int k = 0; k < 2; ++k)
                        fprintf(f, "%s\t%" PRIu64 "\t%" PRIu64 "\t%s\t%" PRIu64 "\t%s\t%" PRIu64 "\t%.4f\t%.4f\t%.3f\n",
                                split == 0 ? "even->odd" : split == 1 ? "odd->even" : split == 2 ? "all->all" : "other->all",
                                K, side_bytes,
                                fmt_bytes(B).c_str(), B, k ? "decode" : "prefill", n_test[k],
                                (double) side_hits[k] / row_acc[k], pacc[k] ? 1.0 - (double) reads[k] / pacc[k] : 1.0,
                                (double) reads[k] / n_test[k]);
                }
                fflush(f);
            }
        }
        fclose(f);
    }
    fclose(sm);
    printf("done: %zu tokens, %zu page accesses, %zu row accesses\n", T, pages.ids.size(), rowst.ids.size());
    return 0;
}
