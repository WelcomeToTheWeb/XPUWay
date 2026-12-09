// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/tp_layer_gate.hpp - the tensor-parallel layout's meeting point between a prompt read's layers
// and the decoding slots' windows (XeWay, item 3 of the 2026-12-08 list).
//
// A tensor-parallel exchange is a kernel that spins on its GPU until the other GPU's half arrives (tp_exchange.hpp), and
// a GPU does not run two queues' spinning kernels side by side: a prompt read on a thread of its own, beside the
// windows, puts the two rings' exchanges on each GPU in different orders and the pair waits for each other for good
// (measured 2026-12-08, STRATA_PROMPT_BESIDE=1 on the tensor layout).  So the windows run between the prompt's layers
// instead, with no prompt work queued on either GPU while they do.
//
// Both GPUs' prompt threads call at_layer before each layer of each chunk, in the same order.  GPU 0's thread decides
// (`due`) whether the windows run before this layer and publishes the decision; GPU 1's thread waits for that decision
// at the same layer, so neither may queue the layer before both know.  At a due layer each side waits for its own GPU's
// queued prompt work (`drain`: up to the previous layer's exchange, which needs only work both sides queued already),
// GPU 1's side parks, and GPU 0's side runs `windows` (which launch on both GPUs from that thread) and lets GPU 1 go on.
// An error on either side aborts the gate, so the other side never waits for good.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

namespace strata::core {

class TpLayerGate {
public:
    /// GPU 0's thread: whether the windows run before this layer (the prompt's queued work is not waited for yet).
    std::function<bool(int64_t p0, int64_t layer)> due;
    /// GPU 0's thread, both GPUs drained of prompt work: the slots' windows.  false: an error in `err`.
    std::function<bool(std::string& err)> windows;

    /// Arms the gate for one read: the decisions start again.
    void arm() {
        std::lock_guard<std::mutex> l(m_);
        seq_ = decided_ = peer_seq_ = parked_ = released_ = 0;
        aborted_ = false;
    }
    /// Either side's error: the other side stops waiting (and fails).
    void abort() {
        { std::lock_guard<std::mutex> l(m_); aborted_ = true; }
        cv_.notify_all();
    }
    int64_t windows_run() const { return n_windows_; }

    /// Before layer `layer` of the chunk at `p0`, on GPU `gpu`'s prompt thread.  `drain` waits for that thread's GPU.
    /// Every flag is the decision's number, never a value set back: a side that wakes late still sees its own.
    bool at_layer(int gpu, int64_t p0, int64_t layer, const std::function<bool()>& drain, std::string& err) {
        if (gpu == 0) {
            const bool d = due && due(p0, layer);
            int64_t mine = 0;
            {
                std::lock_guard<std::mutex> l(m_);
                if (aborted_) return fail(err);
                mine = ++seq_;
                if (d) decided_ = mine;
            }
            cv_.notify_all();
            if (!d) return true;
            if (!drain()) { abort(); err = "the tensor-parallel layer gate: waiting for GPU 0's prompt work"; return false; }
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return aborted_ || parked_ == mine; });
            if (aborted_) return fail(err);
            l.unlock();
            const bool ok = windows ? windows(err) : true;
            if (ok) ++n_windows_;
            l.lock();
            released_ = mine;
            if (!ok) aborted_ = true;
            l.unlock();
            cv_.notify_all();
            return ok;
        }
        std::unique_lock<std::mutex> l(m_);
        const int64_t mine = ++peer_seq_;
        cv_.wait(l, [&] { return aborted_ || seq_ >= mine; });
        if (aborted_) return fail(err);
        // a due layer holds GPU 0 there until GPU 1 parks, so decided_ == mine exactly when this layer is due (GPU 0
        // may be layers ahead past ones that are not)
        if (decided_ != mine) return true;
        l.unlock();
        if (!drain()) { abort(); err = "the tensor-parallel layer gate: waiting for GPU 1's prompt work"; return false; }
        l.lock();
        parked_ = mine;
        l.unlock();
        cv_.notify_all();
        l.lock();
        cv_.wait(l, [&] { return aborted_ || released_ >= mine; });
        if (aborted_) return fail(err);
        return true;
    }

private:
    bool fail(std::string& err) {
        if (err.empty()) err = "the tensor-parallel layer gate was aborted (the other GPU's prompt thread failed)";
        return false;
    }
    std::mutex m_;
    std::condition_variable cv_;
    int64_t seq_ = 0;        // GPU 0's layers decided so far
    int64_t decided_ = 0;    // the last of them that runs the windows
    int64_t peer_seq_ = 0;   // GPU 1's layers reached so far
    int64_t parked_ = 0;     // the decision GPU 1 is parked at (drained)
    int64_t released_ = 0;   // the last decision whose windows ran
    bool aborted_ = false;
    int64_t n_windows_ = 0;
};

}  // namespace strata::core
