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
#include "param.hpp"
#include "rng.hpp"
#include <optional>
namespace libsmallml {
    /// A Linear weights and bias storage.
    struct Linear {
        /// The weight of the Linear, $W$.
        Parameter weight;
        /// The bias, $b$.
        std::optional<Parameter> bias;

        static Linear kaming_uniform(
            std::size_t d_input,
            std::size_t d_output,
            bool bias,
            Rng& rng
        );

        static Linear xavier_normal(
            std::size_t d_input,
            std::size_t d_output,
            bool bias,
            Rng& rng
        );

        libsmallml::Matrix<float> forward(const libsmallml::Matrix<float>& input) const;
        libsmallml::Matrix<float> backward(
            const libsmallml::Matrix<float>& input,
            const libsmallml::Matrix<float>& grad_output
        );

        void zero_grad();
    };
}
