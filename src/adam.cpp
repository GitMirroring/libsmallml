/*
    Adam of libsmallml.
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

#include <cstddef>
#include <cmath>
#include <span>
#include <stdexcept>
#include "adam.hpp"
namespace libsmallml {
    //! Adam Optimizer.
    /// ```tex
    /// \subsection{Optimized Adam Optimizer}
    /// We suppose that gradient is already given and we use $g_t$ as the gradient at timestamp t.
    ///
    /// Require $\alpha$: Step size (which is commonly called learning rate, lr in a intuition way) \\
    /// Require $\beta_1, \beta_2 \in [0, 1)$: Exponential decay rates for the moment estimates \\
    /// Require $f(\theta)$: Stochastic objective function with parameters $\theta$ \\
    /// Require $g_t$: The gradient w.r.t. stochastic objective at timestep t \\
    /// Require $\theta_0$: Initial parameter vector \\
    /// \hspace*{1em} $m_0 \gets 0$ (Initialize 1st moment vector) \\
    /// \hspace*{1em} $v_0 \gets 0$ (Initialize 2nd moment vector) \\
    /// \hspace*{1em} $t \gets 0$ (Initialize timestep) \\
    /// \hspace*{1em} while $\theta_t$ not converged do \\
    /// \hspace*{2em} $t \gets t + 1$ \\
    /// \hspace*{2em} $m_t \gets \beta_1 \cdot m_(t - 1) + (1 - \beta_1) \cdot g_t$ (Update biased first moment estimate) \\
    /// \hspace*{2em} $v_t \gets \beta_2 \cdot v_(t - 1) + (1 - \beta_2) \cdot g_t^2$ (Update biased second raw moment estimate) \\
    /// \hspace*{2em} $\hat{m_t} \gets m_t / (1 - \beta_1^t)$ (Compute bias-corrected first moment estimate) \\
    /// \hspace*{2em} $\hat{v_t} \gets v_t / (1 - \beta_2^t)$ (Compute bias-corrected second raw moment estimate) \\
    /// \hspace*{2em} $\theta_t \gets \theta_{t - 1} - \alpha \cdot \hat{m_t}/(\sqrt{\hat{v_t}} + \epsilon)$ (Update parameters) \\
    /// \hspace*{1em} end while \\
    /// return $\theta_t$ (Resulting parameters) \\
    /// We now want to round out all of the variables or thing that is \texttt{irrelevant} to the loop. \\
    /// And note that the $\hat{m_t}$ and $\hat{v_t}$ should be removed and use their corresponding terms:
    /// \begin{align*}
    /// \alpha \cdot \frac{\frac{m_t}{1 - \beta_1^t}}{\sqrt{\frac{v_t}{1 - \beta_2^t}} + \epsilon}
    /// &= \alpha m_t \cdot \frac{\frac{1}{1 - \beta_1^t}}{\sqrt{v_t}\frac{1}{\sqrt{1 - \beta_2^t}} + \epsilon} \\
    /// &= \alpha m_t \cdot \frac{\frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}}{\sqrt{v_t} + \epsilon \cdot \sqrt{1 - \beta_2^t}}
    /// \end{align*}
    /// So we could calculate them before the loop: \\
    /// $\frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$, $\sqrt{1 - \beta_2^t}$, $1 - \beta_1$, $1 - \beta_2$. \\
    /// ```
    Adam::Adam(float beta_1, float beta_2, float epsilon)
        : beta_1(beta_1),
        beta_2(beta_2),
        epsilon(epsilon),
        t(0) {}

    /// Adam Optimizer that it is ready to start and can call the
    /// `step()` function.
    void Adam::begin_step() {
        this->t += 1;
    }

    /// The Adam Step.
    ///
    /// # Panics
    /// The begin step is not called, not properly initialized.
    void Adam::step(float lr, Parameter& parameter) const {
        if (this->t == 0) {
            throw std::runtime_error("begin_step must be called");
        }

        auto times = this->t;
        auto second_unbias_sqrt = std::sqrt((1.0f - std::pow(this->beta_2, times)));
        auto combined_factor = second_unbias_sqrt / (1.0f - std::pow(this->beta_1, times));
        auto minusb1 = 1.0f - this->beta_1;
        auto minusb2 = 1.0f - this->beta_2;
        auto value = parameter.value.as_mut_slice();
        auto moment_1 = parameter.moment_1.as_mut_slice();
        auto moment_2 = parameter.moment_2.as_mut_slice();
        auto num_interations = value.size();

        for (std::size_t i = 0; i < num_interations; ++i) {
            const auto dx = parameter.grad.as_slice()[i];
            moment_1[i] = moment_1[i] * this->beta_1 + dx * minusb1; // Momentum 1
            // $dx \cdot dx$
            moment_2[i] = moment_2[i] * this->beta_2 + dx * dx * minusb2; // Momentum 2
            auto transformed = moment_1[i] * combined_factor
                / (std::sqrt(moment_2[i]) + this->epsilon * second_unbias_sqrt);
            value[i] -= lr * transformed;
        }
    }
}
