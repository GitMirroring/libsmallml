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
//! Parameters used by the Adam Optimizer.
#pragma once

#include "matrix.hpp"
namespace libsmallml {
    /// Parameters used by the Adam Optimizer.
    struct Parameter {
        /// Weights.
        libsmallml::Matrix<float> value;
        /// Gradients of losses respected to the weights.
        libsmallml::Matrix<float> grad;
        /// The first Moment.
        libsmallml::Matrix<float> moment_1;
        /// The second Moment.
        libsmallml::Matrix<float> moment_2;
        
        explicit Parameter(libsmallml::Matrix<float> value);
        void zero_grad();
    };
}
