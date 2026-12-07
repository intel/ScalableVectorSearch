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

#include "index.hpp"

#include <memory>
#include <utility>

namespace svs::c_runtime {

struct Task {
  protected:
    using IndexPtrT = std::shared_ptr<Index>;
    using TaskPtrT = std::shared_ptr<Task>;
    IndexPtrT index_;

  public:
    explicit Task(IndexPtrT index)
        : index_(std::move(index)) {}

    virtual ~Task() = default;

    virtual TaskPtrT execute() const = 0;

    virtual bool is_empty() const { return false; }
};

class EmptyTask : public Task {
  public:
    EmptyTask()
        : Task(nullptr) {}

    TaskPtrT execute() const override { return std::make_shared<EmptyTask>(); }

    bool is_empty() const override { return true; }
};

class ConsolidateTask : public Task {
    DeleteResponse response_;

  public:
    explicit ConsolidateTask(IndexPtrT index)
        : Task(std::move(index)) {}

    TaskPtrT execute() const override {
        auto dynamic_index = std::dynamic_pointer_cast<DynamicIndex>(index_);
        if (dynamic_index == nullptr) {
            throw ANNEXCEPTION("Index does not support dynamic updates.");
        }
        dynamic_index->consolidate_edges_of(response_);
        return std::make_shared<EmptyTask>();
    }

    DeleteResponse& get_response() { return response_; }
};

} // namespace svs::c_runtime
