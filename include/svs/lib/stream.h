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

// saveload
#include "svs/lib/saveload/core.h"

// svs
#include "svs/lib/archiver.h"
#include "svs/lib/exception.h"

// stl
#include <cstdint>
#include <ios>
#include <sstream>

namespace svs::lib::detail {
template <typename T> auto get_buffer_size(T& ss) {
    if constexpr (requires { ss.rdbuf()->view(); }) {
        return ss.rdbuf()->view().size();
    } else {
        return ss.str().size();
    }
}
} // namespace svs::lib::detail

namespace svs::lib {

///
/// @brief While it lives, every failure of `stream` throws.
///
/// A stream catches what its buffer throws and only sets an error bit, unless that bit is
/// in its exception mask. With both bits in the mask, a failed allocation in the buffer
/// reaches the caller unchanged, and any other failed read or write throws
/// `std::ios_base::failure`. The stream's own mask is restored on exit.
///
/// libc++'s `std::stringbuf` catches its own failed allocation and reports a failed write
/// instead, so with that buffer the caller gets `std::ios_base::failure`.
///
class ThrowingStreamScope {
  public:
    explicit ThrowingStreamScope(std::ios& stream)
        : stream_{stream}
        , mask_{stream.exceptions()} {
        // On a failed stream, exceptions() changes the mask and then throws.
        if ((stream_.rdstate() & (mask_ | std::ios::badbit | std::ios::failbit)) !=
            std::ios::goodbit) {
            throw std::ios_base::failure("Stream is already in a failed state");
        }
        stream_.exceptions(mask_ | std::ios::badbit | std::ios::failbit);
    }

    ThrowingStreamScope(const ThrowingStreamScope&) = delete;
    ThrowingStreamScope& operator=(const ThrowingStreamScope&) = delete;

    ~ThrowingStreamScope() noexcept {
        if (stream_.exceptions() == mask_) {
            return;
        }
        // exceptions() restores the mask before reporting a matching error bit.
        // Even constructing ios_base::failure can throw bad_alloc during unwinding.
        try {
            stream_.exceptions(mask_);
        } catch (...) {}
    }

  private:
    std::ios& stream_;
    std::ios::iostate mask_;
};

struct StreamArchiver : Archiver<StreamArchiver> {
    // SVS_STRM
    static constexpr size_type magic_number = 0x5356535f5354524d;

    static auto read_table(std::istream& is) {
        std::uint64_t tablesize = 0;
        read_size(is, tablesize);

        std::stringstream ss;
        // Rethrow a failed allocation: by default the stream only sets badbit.
        ss.exceptions(std::ios::badbit);
        read_from_istream(is, ss, tablesize);

        return toml::parse(ss);
    }

    static void write_table(std::ostream& os, const toml::table& table) {
        std::stringstream ss;
        // As in read_table().
        ss.exceptions(std::ios::badbit);
        ss << table << "\n";

        // The best way to get the table size is a c++20 feature:
        // ss.rdbuf()->view().size(),
        // but Apple's Clang 15 doesn't support std::stringbuf::view()
        lib::StreamArchiver::size_type tablesize = detail::get_buffer_size(ss);

        // Get the current position in the stream and compute the padding characters needed
        // to align the (table + tablesize values) to a cache line boundary.
        auto pos = os.tellp();
        // check if position is valid before using it. If it's not valid, we can assume that
        // the stream is at the beginning and thus doesn't need padding.
        pos = std::max(pos, decltype(pos)(0));

        auto padding = (lib::StreamArchiver::CACHELINE_BYTES -
                        (static_cast<size_t>(pos) + sizeof(tablesize) + tablesize) %
                            lib::StreamArchiver::CACHELINE_BYTES) %
                       lib::StreamArchiver::CACHELINE_BYTES;

        ss << std::string(padding, ' ');
        // recompute tablesize after adding padding.
        tablesize = detail::get_buffer_size(ss);

        lib::StreamArchiver::write_size(os, tablesize);
        os << ss.rdbuf();
        if (!os) {
            throw ANNEXCEPTION("Error writing to stream!");
        }
    }
};

} // namespace svs::lib
