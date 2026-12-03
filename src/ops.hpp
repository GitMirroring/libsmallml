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

#include "matrix.hpp"
#include <cstddef>
namespace libsmallml {
    libsmallml::Matrix<float> fill(std::size_t rows, std::size_t cols, float value);

    libsmallml::Matrix<float> zeros(std::size_t rows, std::size_t cols);

    void add_inplace(libsmallml::Matrix<float>& a, const libsmallml::Matrix<float>& b);

    void scale_inplace(libsmallml::Matrix<float>& a, float value);

    void copy_into(const libsmallml::Matrix<float>& src, libsmallml::Matrix<float>& dst);

    libsmallml::Matrix<float> matmul(const libsmallml::Matrix<float>& a, const libsmallml::Matrix<float>& b);

    void add_bias_inplace(libsmallml::Matrix<float>& a, const libsmallml::Matrix<float>& bias);

    void sigmoid_inplace(libsmallml::Matrix<float>& a);

    void tanh_inplace(libsmallml::Matrix<float>& a);

    libsmallml::Matrix<float> softmax_row(const libsmallml::Matrix<float>& input);

    float log_softmax_value(const libsmallml::Matrix<float>& input, std::size_t index);

    float entropy_from_probs(const libsmallml::Matrix<float>& probs);

    std::size_t sample_categorical(const libsmallml::Matrix<float>& probs, float random);

    float squared_norm(const libsmallml::Matrix<float>& a);
}
