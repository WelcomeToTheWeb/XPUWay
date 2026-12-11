// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/tp_agree.hpp - the tensor-parallel layout: both GPUs take the same branch at a chunk's end.
//
// Each GPU's prompt thread chooses how its drafter's half of the prompt K/V is made after every chunk: E-9
// (Prefill::draft_kv: no exchanges) or the drafter's own pass (MtpDrafter::prefill: two ring exchanges per row
// group).  Each chooses from its own state, so the two could differ, and then one GPU queues exchanges the other
// never queues: its stream spins on a peer flag, its host waits on that stream, and the watchdog ends the engine
// (the "finishing the chunk from token 4096" stall, .out/findings-2026.12.09.md item 1).  Here each GPU says what it
// would do; both get the AND, so either both batch or both run the drafter's own pass.
//
// Keyed by the chunk's first cell: within one request the keys differ, and an entry is removed once both have read it
// (or the waiter timed out alone), so the next request starts clean.  Header only, no GPU: tp_agree_test.cpp.
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>

namespace strata::core {

class TpAgree {
public:
    enum class Result { kAgreed, kTimedOut };

    /// GPU `gpu` (0 or 1) says `mine` for the chunk at `key`; waits for the other GPU's word (at most `timeout`).
    /// kAgreed: `both` = mine AND theirs, `theirs` = the other GPU's word.  kTimedOut: the other GPU never came (its
    /// prompt path failed or stopped); the caller fails the chunk.
    Result meet(int gpu, int64_t key, bool mine, bool& both, bool& theirs, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> l(m_);
        Entry& e = at_[key];
        e.word[(size_t) gpu] = mine ? 1 : 0;
        cv_.notify_all();
        const bool came = cv_.wait_for(l, timeout, [&] { return at_[key].word[(size_t) (1 - gpu)] >= 0; });
        Entry& f = at_[key];
        if (!came) {
            at_.erase(key);   // alone: nobody else reads it; a late peer waits out its own timeout
            return Result::kTimedOut;
        }
        theirs = f.word[(size_t) (1 - gpu)] != 0;
        both = mine && theirs;
        if (++f.read == 2) at_.erase(key);
        return Result::kAgreed;
    }

    /// Entries still held (tests: 0 after every matched pair).
    size_t held() {
        std::lock_guard<std::mutex> l(m_);
        return at_.size();
    }

private:
    struct Entry {
        std::array<int8_t, 2> word{{-1, -1}};
        int read = 0;
    };
    std::mutex m_;
    std::condition_variable cv_;
    std::map<int64_t, Entry> at_;
};

}  // namespace strata::core
