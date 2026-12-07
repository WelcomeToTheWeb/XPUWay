// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/tp_worker.hpp - the tensor-parallel layout's second host thread.
//
// GPU 0's objects (the drafter) call their GPU 1 twin's same method on this thread while they run their own: each side
// may launch and then wait for its GPU, and the two GPUs' kernels wait for each other's exchanges (tp_exchange.hpp),
// so neither call may wait before the other's work is queued.  One call at a time; `join` returns its result.
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace strata::core {

class TpWorker {
public:
    TpWorker() : th_([this] { loop(); }) {}
    ~TpWorker() {
        {
            std::lock_guard<std::mutex> l(m_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    TpWorker(const TpWorker&) = delete;
    TpWorker& operator=(const TpWorker&) = delete;

    /// Starts `f` on the worker (the previous call must have been joined).
    void start(std::function<bool(std::string&)> f) {
        {
            std::lock_guard<std::mutex> l(m_);
            task_ = std::move(f);
            done_ = false;
        }
        cv_.notify_all();
    }
    /// Waits for the started call: `own` (the caller's own result) and the worker's, the first error in `err`.
    bool join(bool own, std::string& err) {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return done_; });
        if (!ok_ && own) err = "tensor parallel, GPU 1: " + err_;
        return own && ok_;
    }

private:
    void loop() {
        std::unique_lock<std::mutex> l(m_);
        for (;;) {
            cv_.wait(l, [this] { return quit_ || task_ != nullptr; });
            if (quit_) return;
            auto f = std::move(task_);
            task_ = nullptr;
            l.unlock();
            std::string e;
            const bool ok = f(e);
            l.lock();
            ok_ = ok;
            err_ = e;
            done_ = true;
            cv_.notify_all();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::function<bool(std::string&)> task_;
    bool done_ = true, ok_ = true, quit_ = false;
    std::string err_;
    std::thread th_;
};

}  // namespace strata::core
