/*
 * Copyright 2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace svs_test {

/// Concurrent callers each submit one task and receive its original exception.
/// A worker waiting for another task on this pool can deadlock when all workers wait.
class TestThreadPool {
  public:
    explicit TestThreadPool(size_t num_threads) {
        if (num_threads == 0) {
            throw std::invalid_argument("TestThreadPool needs at least 1 worker, got 0");
        }
        threads_.reserve(num_threads);
        try {
            for (size_t i = 0; i < num_threads; ++i) {
                threads_.emplace_back([this]() { run(); });
            }
        } catch (...) {
            // Destroying a joinable std::thread terminates the process.
            shutdown_and_join();
            throw;
        }
    }

    TestThreadPool(TestThreadPool&&) = delete;
    TestThreadPool(const TestThreadPool&) = delete;
    TestThreadPool& operator=(TestThreadPool&&) = delete;
    TestThreadPool& operator=(const TestThreadPool&) = delete;

    ~TestThreadPool() { shutdown_and_join(); }

    // SVS uses size() to partition a single call. Extra workers serve other callers.
    size_t size() const noexcept { return 1; }

    size_t outstanding() const noexcept { return outstanding_.load(); }

    void parallel_for(std::function<void(size_t)> f, size_t n) {
        if (n != 1) {
            throw std::invalid_argument(
                "TestThreadPool requires n == 1, got " + std::to_string(n)
            );
        }
        std::packaged_task<void()> task{[this, &f] {
            // Finish counting before the future wakes the caller, even on failure.
            struct Completion {
                std::atomic<size_t>& count;
                ~Completion() { --count; }
            } completion{outstanding_};
            f(0);
        }};
        auto future = task.get_future();
        {
            std::scoped_lock lock(mtx_);
            queue_.push(std::move(task));
            ++outstanding_;
        }
        cv_.notify_one();
        future.get();
    }

  private:
    void run() {
        while (true) {
            std::packaged_task<void()> task;
            {
                std::unique_lock lock(mtx_);
                cv_.wait(lock, [this]() { return stop_ || !queue_.empty(); });
                if (queue_.empty()) {
                    return;
                }
                task = std::move(queue_.front());
                queue_.pop();
            }
            task();
        }
    }

    void shutdown_and_join() {
        {
            std::scoped_lock lock(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            t.join();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mtx_;
    std::condition_variable cv_;

    bool stop_{false};
    std::queue<std::packaged_task<void()>> queue_;
    std::atomic<size_t> outstanding_{0};
};

} // namespace svs_test
