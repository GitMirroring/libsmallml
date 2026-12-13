/*
    Parameters of libsmallml.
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
#include "param.hpp"
#include "ops.hpp"
#include <algorithm>
#include <utility>
//! Parameters used by the Adam Optimizer.
namespace libsmallml {
    /// Create a new Adam Optimizer config, based on the supplied weights.
    Parameter::Parameter(Matrix<float> value)
        : value(std::move(value)),
        grad(zeros(this->value.rows(), this->value.cols())),
        moment_1(zeros(this->value.rows(), this->value.cols())),
        moment_2(zeros(this->value.rows(), this->value.cols())) {}

    /// Clear the Gradient Matrix for the next pass.
    void Parameter::zero_grad() {
        std::ranges::fill(this->grad.as_mut_slice(), 0.0f);
    }
}
