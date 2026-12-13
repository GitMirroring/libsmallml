/*
    Random implementation of libsmallml.
    Copyright (C) 2025-2026  axrien

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU Affero General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Affero General Public License for more details.

    You should have received a copy of the GNU Affero General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/
#pragma once
#include <cstdint>
#include <random>
//! Random Rng Generator, which is determinstic and pesudo random.
namespace libsmallml {
    /// A Random RNG generator.
    class Rng {
    private:
        /// State of the RNG.
        std::mt19937_64 state;
        /// A cache for Optimizations for the RNG.
        std::normal_distribution<float> spare;

    public:
        /// Create a new RNG with a seed of 0x9E3779B97F4A7C15, if it is
        /// created with default seed 0, else with the seed supplied.
        explicit Rng(std::uint64_t seed)
            : state(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}

        /// Calculate the next std::uint64_t pesudo number based on current state.
        std::uint64_t next_u64() {
            return state();
        }

        /// Generates a uniformly distributed pseudo random number in $[0, 1)$.
        float uniform() {
            return std::uniform_real_distribution<float>(0.0f, 1.0f)(state);
        }
        /// Generates a uniformly distributed pseudo random number,
        /// based on the bound supplied.
        float uniform_range(float low, float high) {
            return std::uniform_real_distribution<float>(low, high)(state);
        }

        /// The probability distribution method to be used only in Xavier.
        float normal() {
            return spare(state);
        }
    };
}
