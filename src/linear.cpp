/*
    Linear Neural Network Layer of libsmallml.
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
#include "ops.hpp"
#include "param.hpp"
#include <cstddef>
#include <cmath>
#include <optional>
#include <stdexcept>
#include "matrix.hpp"
#include "rng.hpp"
#include "linear.hpp"
#include <ranges>
#include <utility>
//! A fully connected Linear Neural Network layer.
//!
//! ```tex
//! \subsection{Fully Connected Linear Neural Network}
//! We compute $Y = XW + b$. We suppose $W \in \mathbb{R}^{m \times n}$, $X \in \mathbb{R}^{B \times m}$,
//! and denote the batch size as $B$,
//! therefore $XW \in \mathbb{R}^{B \times n}$. That means, $b \in \mathbb{R}^{1 \times n}$ also
//! $Y \in \mathbb{R}^{B \times n}$
//! ```
namespace libsmallml {

    /// ```tex
    /// \subsection{Kaiming Uniform}
    /// We compute the bound $a = \frac{1}{\sqrt{m}}$ and sample every matrix, thus the distribution is
    /// $$W_{ij} \sim U(-\frac{1}{\sqrt{m}}, \frac{1}{\sqrt{m}})$$
    /// For an uniform and continous distribution on $(-a, a)$, the Expectation of the Matrix $W_{ij}$ is $0$,
    /// The standard initialization that we have used gives rise to variance with the following property:
    /// $$m \cdot Var[W] = \frac{1}{3}$$ where $m$ is the number of input features.
    /// we can have then:
    /// $$Var[W] = \frac{1}{3m}$$
    /// ```
    auto Linear::kaiming_uniform(
        std::size_t d_input,
        std::size_t d_output,
        bool bias,
        Rng& rng
    ) -> Linear {
        auto bound = 1.0 / std::sqrt(static_cast<float>(d_input));
        auto weight = Matrix<float>::from_iter(
            d_input,
            d_output,
            std::views::iota(std::size_t{0}, d_input * d_output)
                | std::views::transform([&](auto) {
                    return rng.uniform_range(-bound, bound);
                })
        );
        std::optional<Parameter> bias_param;

        if (bias) {
            bias_param.emplace(Matrix<float>::from_iter(
                1,
                d_output,
                std::views::iota(std::size_t{0}, d_output)
                    | std::views::transform([&](auto) {
                        return rng.uniform_range(-bound, bound);
                    })
            ));
        }
        return Linear {
            Parameter(std::move(weight)),
            std::move(bias_param),
        };
    }
    /// ```tex
    /// \subsection{Xavier (Glorot) initialization}
    /// Initialize the weights using a normal distribution:
    /// $W_{ij}, b_j \sim \mathcal{N}(0,\sigma^2)$, where $\sigma^2=\frac{2}{m+n}$.
    /// $m$ is neurons in previous layer, and $n$ is the neurons for output.
    /// We should notice that this is widely used instead of a new introduced formula.
    ///
    /// $\forall i, Var[W^i]=\frac{2}{n_i+n_{i+1}}$ gives variance, but we need the standard deviation
    /// to take random numbers from a distribution. We know that $Var[W]=\sigma^2$, therefore
    /// $\sigma=\sqrt{Var[W]}$. So we rewrite it:
    /// $$\sigma^2=\frac{2}{n_i+n_{i+1}}$$
    /// This is the same as $\sigma=\sqrt{\frac{2}{n_i+n_{i+1}}}$.
    /// ```
    auto Linear::xavier_normal(
        std::size_t d_input,
        std::size_t d_output,
        bool bias,
        Rng& rng
    ) -> Linear {
        auto std = std::sqrt((2.0 / static_cast<float>((d_input + d_output))));
        auto weight = Matrix<float>::from_iter(
            d_input,
            d_output,
            std::views::iota(std::size_t{0}, d_input * d_output)
                | std::views::transform([&](auto) {
                    return rng.normal() * std;
                })
        );
        std::optional<Parameter> bias_param;

        if (bias) {
            bias_param.emplace(Matrix<float>::from_iter(
                1,
                d_output,
                std::views::iota(std::size_t{0}, d_output)
                    | std::views::transform([&](auto) {
                        return rng.normal() * std;
                    })
            ));
        }
        return Linear {
            Parameter(std::move(weight)),
            std::move(bias_param),
        };
    }
    /// Computes the forward pass $Y = XW + b$.
    ///
    /// # Panics
    /// If the input cols is not the same as the weight's row count.
    /// This is invalid Matrix Multiplication.
    auto Linear::forward(
        const Matrix<float>& input
    ) const -> Matrix<float> {
        if (input.cols() != this->weight.value.rows()) {
            throw std::runtime_error("linear input shape mismatch");
        }

        auto output = matmul(input, this->weight.value);
        if (this->bias) {
            const auto& bias = *this->bias;
            add_bias_inplace(output, bias.value);
        }
        return output;
    }
    /// ```tex
    /// $Y_{rj} = \sum_{i = 1}^{m} X_{ri} W_{ij} + b_j$ where $m$ is the number of input features.
    /// And the loss $L: \mathbb{R}^{B \times n}$.
    ///
    /// We consider the partial derivative $\frac{\partial L}{\partial Y_{rj}}$.
    /// Since there is one partial derivative for each of $Y$, the resulting gradient has the same shape as $Y$:
    /// $G = \frac{\partial L}{\partial Y} \in \mathbb R^{B \times n}$
    ///
    /// By the chain rule we have
    /// $$\frac{\partial L}{\partial W_{ij}} = \sum_{r=1}^{B} \frac{\partial L}{\partial Y_{rj}} \frac{\partial Y_{rj}}{\partial W_{ij}}$$
    /// Because we know $Y_{rj} = \sum_{k=1}^{m} X_{rk} W_{kj} + b_j$ there is $\frac{\partial Y_{rj}}{\partial W_{ij}} = X_{ri}$
    /// while substite back gives:
    /// $$\frac{\partial L}{\partial W_{ij}} = \sum_{r = 1}^{B} X_{ri} G_{rj} $$
    /// which is $\frac{\partial L}{\partial W} = X^\intercal G$.
    ///
    /// Similarly there are
    /// $$\frac{\partial L}{\partial X} = GW^\intercal,
    /// \frac{\partial L}{\partial b_j} = \sum_{r=1}^{B}G_{rj}$$
    /// ```
    /// # Panics
    /// Any invalid matrix operation will be done.
    /// The input rows must be same amount as gradient rows; the input
    /// columns must be same amount as the weight's rows;
    /// The Gradient column must be same amount as the weight's columns.
    auto Linear::backward(
        const Matrix<float>& input, 
        const Matrix<float>& grad_output
    ) -> Matrix<float> {
        if (input.rows() != grad_output.rows()
            || input.cols() != this->weight.value.rows()
            || grad_output.cols() != this->weight.value.cols()) {
            throw std::runtime_error("linear backward shape mismatch");
        }

        auto grad_input = zeros(input.rows(), input.cols());
        // Move them all outside of this loop so easier and quicker
        auto input_data = input.as_slice();
        auto grad_output_data = grad_output.as_slice();
        auto grad_input_data = grad_input.as_mut_slice();
        auto weight_grad_data = this->weight.grad.as_mut_slice();
        auto weight_value_data = this->weight.value.as_slice();
        const auto input_cols = input.cols();
        const auto output_cols = grad_output.cols();

        for (std::size_t row = 0; row < input.rows(); ++row) {
            for (std::size_t i = 0; i < input.cols(); ++i) {
                auto x = input_data[row * input_cols + i];
                auto grad_input_sum = grad_input_data[row * input_cols + i];
                for (std::size_t j = 0; j < grad_output.cols(); ++j) {
                    auto grad = grad_output_data[row * output_cols + j];
                    auto index = i * output_cols + j;

                    weight_grad_data[index] += x * grad;
                    grad_input_sum += weight_value_data[index] * grad;
                }

                grad_input_data[row * input_cols + i] = grad_input_sum;
            }
        }

        if (this->bias) {
            auto& bias = *this->bias;
            for (std::size_t row = 0; row < grad_output.rows(); ++row) {
                for (std::size_t j = 0; j < grad_output.cols(); ++j) {
                    bias.grad[0, j] += grad_output[row, j];
                }
            }
        }

        return grad_input;
    }

    /// Resets the weight and bias gradients to zero.
    void Linear::zero_grad() {
        this->weight.zero_grad();
        if (this->bias) {
            auto& bias = *this->bias;
            bias.zero_grad();
        }
    }
}
