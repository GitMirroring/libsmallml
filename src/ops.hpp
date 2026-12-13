/*
    Matrix operations and basic math operations of libsmallml.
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

#include "matrix.hpp"
#include <cstddef>
#include <span>
namespace libsmallml {
    Matrix<float> fill(std::size_t rows, std::size_t cols, float value);

    Matrix<float> zeros(std::size_t rows, std::size_t cols);

    void add_inplace(Matrix<float>& a, const Matrix<float>& b);

    void scale_inplace(Matrix<float>& a, float value);

    void copy_into(const Matrix<float>& src, Matrix<float>& dst);

    Matrix<float> matmul(const Matrix<float>& a, const Matrix<float>& b);

    void add_bias_inplace(Matrix<float>& a, const Matrix<float>& bias);

    void sigmoid_inplace(Matrix<float>& a);

    void tanh_inplace(Matrix<float>& a);

    void relu_inplace(Matrix<float>& a);

    /// Applied softmax for the action probability, with $\sum P = 1$.
    Matrix<float> softmax_row(
        const Matrix<float>& input,
        std::span<const std::size_t> legal_idx = {}
    );

    Matrix<float> log_softmax_row(
        const Matrix<float>& input,
        std::span<const std::size_t> legal_idx = {}
    );

    float entropy_from_probs(const Matrix<float>& probs);

    std::size_t sample_categorical(const Matrix<float>& probs, float random);

    float squared_norm(const Matrix<float>& a);
}
