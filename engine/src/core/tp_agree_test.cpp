// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/tp_agree_test.cpp - core/tp_agree.hpp: the two GPUs' prompt threads agree on the draft K/V branch (no GPU).
//
// Two threads stand for GPU 0's and GPU 1's prompt paths, each meeting at the end of every chunk as generate.cpp's
// on_chunk callbacks do.  Checks: both get the same answer, the AND of the two words, for every chunk, whichever
// thread arrives first; a lone thread times out instead of hanging; nothing is left behind for the next request.
#include "strata/core/tp_agree.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using strata::core::TpAgree;
using namespace std::chrono_literals;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "tp_agree_test:%d: CHECK(%s) failed\n", __LINE__, #c); \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

// chunks of a 4,840-token prompt at 4096 (the stall's own) and of a long one at 1024; each GPU's word per chunk
static void pair_run(const std::vector<int64_t>& keys, const std::vector<bool>& w0, const std::vector<bool>& w1,
                     bool delay_gpu1) {
    TpAgree a;
    std::vector<int> got0(keys.size(), -1), got1(keys.size(), -1);
    auto side = [&](int gpu, const std::vector<bool>& words, std::vector<int>& got) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (gpu == 1 && delay_gpu1) std::this_thread::sleep_for(2ms);   // one host behind the other
            bool both = false, theirs = false;
            if (a.meet(gpu, keys[i], words[i], both, theirs, 5s) == TpAgree::Result::kAgreed) got[i] = both ? 1 : 0;
        }
    };
    std::thread t1(side, 1, std::cref(w1), std::ref(got1));
    side(0, w0, got0);
    t1.join();
    for (size_t i = 0; i < keys.size(); ++i) {
        const int want = (w0[i] && w1[i]) ? 1 : 0;
        CHECK(got0[i] == want);
        CHECK(got1[i] == want);
    }
    CHECK(a.held() == 0);
}

int main() {
    // 1. agreement: both can (E-9 on both), both cannot (the drafter's own pass on both)
    pair_run({0, 4096}, {true, true}, {true, true}, false);
    pair_run({0, 4096}, {false, false}, {false, false}, true);
    // 2. the stall's case: the GPUs' words differ at the second chunk -> both get false (both run the own pass)
    pair_run({0, 4096}, {true, true}, {true, false}, false);
    pair_run({0, 4096}, {true, false}, {true, true}, true);
    // 3. many chunks, words differing here and there, either thread first
    {
        std::vector<int64_t> keys;
        std::vector<bool> w0, w1;
        for (int i = 0; i < 64; ++i) {
            keys.push_back((int64_t) i * 1024);
            w0.push_back(i % 5 != 3);
            w1.push_back(i % 7 != 4);
        }
        pair_run(keys, w0, w1, false);
        pair_run(keys, w0, w1, true);
    }
    // 4. a lone GPU (the other's prompt path failed): a bounded wait, then kTimedOut, and no entry left behind
    {
        TpAgree a;
        bool both = true, theirs = true;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(a.meet(0, 4096, true, both, theirs, 50ms) == TpAgree::Result::kTimedOut);
        CHECK(std::chrono::steady_clock::now() - t0 < 2s);
        CHECK(a.held() == 0);
        // the next request reuses the key: a clean pair still agrees
        pair_run({4096}, {true}, {true}, false);
    }
    if (g_fail == 0) std::printf("tp_agree_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
