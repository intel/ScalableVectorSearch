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
    using IndexPtrT = std::shared_ptr<DynamicIndex>;
    IndexPtrT index_;

  public:
    explicit Task(IndexPtrT index)
        : index_(std::move(index)) {}

    virtual ~Task() = default;

    virtual void execute() const = 0;
};

class RepairTask : public Task {
    DeleteResponse response_;

  public:
    explicit RepairTask(Task::IndexPtrT index)
        : Task(std::move(index)) {}

    void execute() const override { index_->repair(response_); }

    DeleteResponse& get_response() { return response_; }
};

} // namespace svs::c_runtime
