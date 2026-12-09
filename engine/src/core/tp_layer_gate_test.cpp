// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tp_layer_gate_test - the tensor-parallel layer gate (include/strata/core/tp_layer_gate.hpp) on host threads alone:
// two threads walk the same chunks' layers at their own pace, as the two GPUs' prompt threads do.  Checked: the windows
// run only with GPU 1's thread parked at the same layer and both sides drained; as many windows as due layers; an
// error on either side (GPU 1's run, GPU 0's drain, the windows) ends the other side's wait.

#include "strata/core/tp_layer_gate.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

// One read: `chunks` x `layers`; `due_every` decides; `fail_at` (GPU, step) makes that side fail there (-1: none);
// `windows_fail`: the windows report an error.  Returns both sides' results.
struct Run {
    bool ok0 = false, ok1 = false;
    int64_t windows = 0, expected = 0;
    bool bad_window = false;
};

Run run(int chunks, int layers, int due_every, int fail_gpu, int fail_step, bool windows_fail, unsigned seed) {
    strata::core::TpLayerGate gate;
    std::atomic<int64_t> at1{-1};          // GPU 1's thread: the step it is at
    std::atomic<int64_t> drained1{-1};     // GPU 1's last drain, by step
    std::atomic<int64_t> at0{-1};
    Run r;
    gate.due = [&](int64_t, int64_t) { return at0.load() % due_every == 0; };
    gate.windows = [&](std::string& e) {
        // GPU 1 is parked here: at the same step, drained there, and it stays put while the windows run
        const int64_t s = at0.load();
        if (at1.load() != s || drained1.load() != s) r.bad_window = true;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        if (at1.load() != s) r.bad_window = true;
        if (windows_fail) { e = "windows failed"; return false; }
        return true;
    };
    gate.arm();
    auto side = [&](int gpu) {
        std::mt19937 rng(seed + (unsigned) gpu);
        std::uniform_int_distribution<int> us(0, 60);
        std::string err;
        int64_t step = 0;
        for (int c = 0; c < chunks; ++c)
            for (int l = 0; l < layers; ++l, ++step) {
                if (gpu == fail_gpu && step == fail_step) { gate.abort(); return false; }   // its run failed here
                (gpu == 0 ? at0 : at1).store(step);
                auto drain = [&] {
                    if (gpu == 0 && fail_gpu == 2 && step == fail_step) return false;     // GPU 0's drain fails
                    if (gpu == 1) drained1.store(step);
                    return true;
                };
                if (!gate.at_layer(gpu, (int64_t) c * 4096, l, drain, err)) return false;
                std::this_thread::sleep_for(std::chrono::microseconds(us(rng)));   // the layer's submission
            }
        return true;
    };
    std::thread t1([&] { r.ok1 = side(1); });
    r.ok0 = side(0);
    t1.join();
    r.windows = gate.windows_run();
    r.expected = (int64_t) chunks * layers / due_every + ((int64_t) chunks * layers % due_every != 0 ? 1 : 0);
    return r;
}

// a run that does not finish within `s` seconds is a hang: the test fails instead of waiting for good
template <class F> bool within(int s, F f) {
    std::atomic<bool> done{false};
    std::thread t([&] { f(); done = true; });
    for (int i = 0; i < s * 100 && !done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!done) { std::fprintf(stderr, "FAIL: hung\n"); std::_Exit(1); }
    t.join();
    return true;
}

}  // namespace

int main() {
    for (unsigned seed = 1; seed <= 6; ++seed)
        for (int every : {1, 3, 7, 40})
            within(30, [&] {
                const Run r = run(3, 40, every, -1, -1, false, seed);
                check(r.ok0 && r.ok1, "a clean read succeeds on both sides");
                check(!r.bad_window, "the windows run only with GPU 1 parked at the same layer, drained");
                check(r.windows == r.expected, "one window turn per due layer");
            });
    within(30, [] {
        const Run r = run(3, 40, 5, 1, 57, false, 11);
        check(!r.ok0 && !r.ok1, "GPU 1's failure ends GPU 0's read");
    });
    within(30, [] {
        const Run r = run(3, 40, 5, 0, 33, false, 12);
        check(!r.ok0 && !r.ok1, "GPU 0's failure ends GPU 1's read");
    });
    within(30, [] {
        const Run r = run(3, 40, 5, 2, 35, false, 13);   // step 35 is due (every 5): GPU 0's drain fails there
        check(!r.ok0 && !r.ok1, "GPU 0's failed drain ends GPU 1's wait");
    });
    within(30, [] {
        const Run r = run(3, 40, 5, -1, -1, true, 14);
        check(!r.ok0 && !r.ok1, "a failed window ends both sides' reads");
    });
    std::printf("tp_layer_gate_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
