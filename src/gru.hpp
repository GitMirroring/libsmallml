/*
    Copyright (C) 2025-2026 axrien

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

#include "linear.hpp"
#include "matrix.hpp"
#include "rng.hpp"
#include <cstddef>
#include <utility>
namespace libsmallml{
    /// Computes the combined linear transformation of an input and a previous hidden
    /// state. It is the basic for the Gated Recurrent Unit.
    struct GateController {
        /// Linear Transformation for current Input.
        libsmallml::Linear input_transform;
        /// Linear Transformation for Previous Hidden State.
        libsmallml::Linear hidden_transform;

        GateController(std::size_t d_input, std::size_t d_output, bool bias, Rng& rng);

        libsmallml::Matrix<float> gate_product(
            const libsmallml::Matrix<float>& input,
            const libsmallml::Matrix<float>& hidden
        ) const;

        void zero_grad();
    };

    /// Cache for Gated Recurrent Unit  computations. Will be used for backwards.
    struct GruCache {
        /// Input.
        libsmallml::Matrix<float> input;
        /// Hidden State from $t-1$.
        libsmallml::Matrix<float> hidden;
        /// Computed Update Gate Activations.
        libsmallml::Matrix<float> update;
        /// Computed Reset Gate Activations.
        libsmallml::Matrix<float> reset;
        /// Computed Candidate Hidden State.
        libsmallml::Matrix<float> candidate;
    };

    /// Gated Recurrent Unit.
    struct Gru {
        /// Update Gate.
        GateController update_gate;
        /// Reset Gate.
        GateController reset_gate;
        /// Pre-activation of Candidate Hidden State.
        GateController new_gate;
        /// Number of features in the hidden state.
        std::size_t d_hidden;

        Gru(std::size_t d_input, std::size_t d_hidden, bool bias, Rng& rng);

        std::pair<libsmallml::Matrix<float>, GruCache> forward_step(
            const libsmallml::Matrix<float>& input,
            const libsmallml::Matrix<float>& hidden
        ) const;

        std::pair<libsmallml::Matrix<float>, libsmallml::Matrix<float>> backward_step(
            const GruCache& cache,
            const libsmallml::Matrix<float>& grad_hidden
        );

        void zero_grad();
    };
}
