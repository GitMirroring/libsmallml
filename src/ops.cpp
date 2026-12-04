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
#include "ops.hpp"
#include <ranges>
#include <cstddef>
#include <algorithm>
#include <span>
#include <stdexcept>
#include <cmath>
#include "matrix.hpp"
//! Operations for Matrix, as helpers for other files.
namespace libsmallml {
    /// Fill a number among all the places in a matrix.
    /// This is a wrapper for the Matrix::from_iter.
    Matrix<float> fill(std::size_t rows, std::size_t cols, float value) {
        return Matrix<float>::from_iter(
            rows, cols, std::views::repeat(value)
        );
    }
    /// Fill all values in a matrix with zero. This function is used
    /// to create an initial Matrix quickly.
    Matrix<float> zeros(std::size_t rows, std::size_t cols) {
        return fill(rows, cols, 0.0);
    }

    /// Add 2 matrix in place.
    ///
    /// # Panics
    /// When the shape of 2 matrix mismatches.
    void add_inplace(Matrix<float>& a, const Matrix<float>& b) {
        if (a.rows() != b.rows() || a.cols() != b.cols()) {
            throw std::runtime_error("matrix shape mismatch");
        }

        for (auto&& [x, y] : std::views::zip(a.as_mut_slice(), b.as_slice())) {
            x += y;
        }
    }
    /// Multiply a Matrix with a scale, which is $\lambda \vec{v}$.
    void scale_inplace(Matrix<float>& a, float value) {
        for (auto& x : a.as_mut_slice()) {
            x *= value;
        }
    }

    /// Overwrite a matrix against new values. This does not allocate
    /// more memory.
    ///
    /// # Panics
    /// If the matrix shape mismatch, and we do not know how to copy.
    void copy_into(const Matrix<float>& src, Matrix<float>& dst) {
        if (src.rows() != dst.rows() || src.cols() != dst.cols()) {
            throw std::runtime_error("matrix shape mismatch");
        }
        std::ranges::copy(src.as_slice(), dst.as_mut_slice().begin());
    }

    /// Matrix multiplication. Consider matrix $a$ and $b$. We calculate
    /// $ab$ and there is $ab{ij}=\sum_k a_{ik}b_{kj}$.
    ///
    /// # Panics
    /// If a illegal matrix multiplication happens. We denote matrix $A$ as
    /// $\mathbb{R}^{m \cdot p}$ and B as $\mathbb{R}^{p \cdot n}$.
    /// The $p$ must the same as $p$.
    Matrix<float> matmul(const Matrix<float>& a, const Matrix<float>& b) {
        // check if m*p and p*n where p = p
        if (a.cols() != b.rows()) {
            throw std::runtime_error("matrix shape mismatch");
        }
        const auto m = a.rows();
        const auto p = a.cols();
        const auto n = b.cols();
        const auto* ad = a.as_slice().data();
        const auto* bd = b.as_slice().data();
        auto out = zeros(m, n);
        auto* od = out.as_mut_slice().data();
        // this makes the memory less.
        for (std::size_t i = 0; i < m; ++i) {
            auto* dst = od + i * n;
            for (std::size_t k = 0; k < p; ++k) {
                // access directly via this
                auto tmp = ad[i * p + k];
                const auto* brow = bd + k * n;
                for (std::size_t j = 0; j < n; ++j) {
                    dst[j] += tmp * brow[j];
                }
            }
        }
        return out;
    }

    /// Add a bias matrix to a matrix, while for each row, add the bias matrix to the
    /// matrix row.
    ///
    /// # Panics
    /// Bias Matrix has multiple rows, or the Matrix multiplication rule does
    /// not satisfy or invalid.
    void add_bias_inplace(Matrix<float>& a, const Matrix<float>& bias) {
        // we restrict bias row to 1 because 1. impossible 2. hard
        // cols must match note
        if (bias.rows() != 1 || bias.cols() != a.cols()) {
            throw std::runtime_error("bias shape mismatch");
        }

        for (std::size_t i = 0; i < a.rows(); ++i) {
            for (std::size_t j = 0; j < a.cols(); ++j) {
                a[i, j] += bias[0, j];
            }
        }
    }
    /// Apply Sigmoid to Matrix.
    ///
    /// $$\sigma(x)=\frac{1}{1+e^{-x}}$$
    /// This is to map values $o \in (0, 1)$
    void sigmoid_inplace(Matrix<float>& a) {
        for (auto& x : a.as_mut_slice()) {
            x = 1.0f / (1.0f + std::exp(-x));
        }
    }

    /// This is $\tanh()$ operation, which is defined via
    /// $$\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}.$$
    /// It maps values to $o \in(-1,1)$
    void tanh_inplace(Matrix<float>& a) {
        for (auto& x : a.as_mut_slice()) {
            x = std::tanh(x);
        }
    }
    /// Softmax.
    /// $$\frac{e^{x_j}}{\sum_k e^{x_k}}$$.
    /// This is used in training for data things (i.e. loss, etc).
    ///
    /// # Panics
    /// Softmax has multiple rows matrix input.
    Matrix<float> softmax_row(const Matrix<float>& input) {
        if (input.rows() != 1) {
            throw std::runtime_error("softmax_row requires one row, by name");
        }

        auto max = input[0, 0];
        // largest input value
        for (std::size_t j = 1; j < input.cols(); ++j) {
            max = std::max(max, input[0, j]);
        }
        auto out = zeros(1, input.cols());
        auto sum = 0.0;
        // note here we subtract the maximum. Imagine you have a big number and
        // and the program just overflow
        // (even tho we use float) so largest exponent is just 1 and the remeaning are
        // less or eq to 1.
        for (std::size_t j = 0; j < input.cols(); ++j) {
            auto value = std::exp((input[0, j] - max));
            out[0, j] = value;
            sum += value;
        }
        // and divide, by the fomular.
        for (std::size_t j = 0; j < input.cols(); ++j) {
            out[0, j] /= sum;
        }
        return out;
    }
    /// Log Softmax.
    /// $$\log(p_i) = x_i - \log (\sum_j e^{x_j})$$
    ///
    /// # Panics
    /// Input matrix has more rows, or the Index requested more rows
    /// than the matrix.
    float log_softmax_value(const Matrix<float>& input, std::size_t index) {
        if (input.rows() != 1 || index >= input.cols()) {
            throw std::runtime_error("log_softmax_value shape/index mismatch");
        }

        auto max = input[0, 0];
        for (std::size_t j = 1; j < input.cols(); ++j) {
            max = std::max(max, input[0, j]);
        }

        auto sum = 0.0;
        for (std::size_t j = 0; j < input.cols(); ++j) {
            sum += std::exp(input[0, j] - max);
        }

        return input[0, index] - max - std::log(sum);
    }

    /// Return entropy given a probability.
    /// In order to provide a positive contribution to the entropy, we need to minus it.
    /// We calculate the distribution of probability.
    ///
    /// # Panics
    /// Input Matrix must be only one row.
    float entropy_from_probs(const Matrix<float>& probs) {
        if (probs.rows() != 1) {
            throw std::runtime_error("entropy requires one row");
        }

        auto entropy = 0.0;
        for (std::size_t j = 0; j < probs.cols(); ++j) {
            auto p = probs[0, j];
            // DEF: log(0) is not finite
            if (p > 0.0) {
                entropy -= p * log(p);
            }
        }
        return entropy;
    }
    /// Categorical Sampling.
    ///
    /// # Panics
    /// When the probability matrix does not only have one row.
    std::size_t sample_categorical(const Matrix<float>& probs, float random) {
        if (probs.rows() != 1) {
            throw std::runtime_error("categorical prob requires one row");
        }

        auto sum = 0.0;
        for (std::size_t j = 0; j < probs.cols(); ++j) {
            sum += probs[0, j];
            if (random < sum) {
                return j;
            }
        }
        // A function cannot have no return so we give the last thing.
        return probs.cols() - 1;
    }
    /// Calculates the squared norm of a matrix.
    /// It squares every element in the matrix and adds the results together.
    float squared_norm(const Matrix<float>& a) {
        float sum = 0.0f;
        for (float x : a.as_slice()) {
            sum += x * x;
        }
        return sum;
    }
}
