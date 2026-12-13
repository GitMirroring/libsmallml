/*
    Actor Critic of libsmallml.
    Copyright (C) 2026  axrien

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
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <span>
#include <ranges>
#include <stdexcept>
#include <vector>
#include "matrix.hpp"
#include "actor_critic.hpp"
#include "gru.hpp"
#include "linear.hpp"
#include "ops.hpp"
#include "rng.hpp"
#include <utility>
//! Actor Critic.
namespace libsmallml {
    /// ```tex
    /// \subsection{Actor Critic}
    /// The actor critic has an estimation of the value function, $V(s_t;\theta_v)$ and $\pi(a_t \mid s_t;\theta)$.
    /// Where the $\pi$ is the Actor and the Value function $V$ as the critic.
    ///
    /// $V(s)=\mathbb{E}[G_t\mid S_t=s].$ is the value function. And similarly we have the expected return $G_t$:
    /// $$G_t = R_{t+1} + \gamma R_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}.$$
    /// The discount $\gamma \in [0, 1]$ is the present value of future rewards, and $\gamma$ close to 0
    /// leads to myopic evaluation, $\gamma$ close to 1 leads to a further sighted evaluation.
    /// ```
    ActorCritic::ActorCritic(
        std::size_t d_input,
        std::size_t d_hidden,
        std::size_t actions,
        std::uint64_t seed
    )
        : ActorCritic(d_input, d_hidden, actions, Rng(seed)) {}

    ActorCritic::ActorCritic(
        std::size_t d_input,
        std::size_t d_hidden,
        std::size_t actions,
        Rng rng
    )
        : gru(std::in_place, d_input, d_hidden, true, rng),
        actor(Linear::kaiming_uniform(d_hidden, actions, true, rng)),
        critic(Linear::kaiming_uniform(d_hidden, 1, true, rng)) {}

    ActorCritic::ActorCritic(
        std::vector<Conv2d> convs,
        std::size_t actions,
        std::uint64_t seed
    )
        : ActorCritic(std::move(convs), actions, Rng(seed)) {}

    ActorCritic::ActorCritic(
        std::vector<Conv2d> convs,
        std::size_t actions,
        Rng rng
    )
        : convs(std::move(convs)),
        actor([&] {
            const auto& c = this->convs.at(this->convs.size() - 1).config;
            auto oh = (c.input_height + 2 * c.padding - c.kernel_size) / c.stride + 1;
            auto ow = (c.input_width + 2 * c.padding - c.kernel_size) / c.stride + 1;
            return Linear::kaiming_uniform(c.output_channels * oh * ow, actions, true, rng);
        }()),
        critic(Linear::kaiming_uniform(this->actor.weight.value.rows(), 1, true, rng)) {}

    /// Initial hidden state for GRU, used at begin of an episode.
    auto ActorCritic::hidden0() const -> Matrix<float> {
        return zeros(1, this->gru ? this->gru->d_hidden : 1);
    }

    /// Do one forward step at the actor critic.
    ///
    /// # Panics
    /// If input and hidden (the 2 parameters for this function) don't only have 1 row.
    auto ActorCritic::forward_step(
        const Matrix<float>& input,
        const Matrix<float>& hidden
    ) const -> StepOutput {
        if (input.rows() != 1 || hidden.rows() != 1) {
            throw std::runtime_error("actor critic forward step requires one row");
        }
        std::optional<GruCache> gru_cache;
        std::vector<Matrix<float>> conv_inputs;
        // Use lambda for optimizations. I hope compiler will inline it.
        auto features = [&]() -> Matrix<float> {
            if (this->gru) {
                auto [hiddeno, gru] = this->gru->forward_step(input, hidden);
                gru_cache.emplace(std::move(gru));
                return std::move(hiddeno);
            }
            auto features = input;
            conv_inputs.reserve(this->convs.size());
            for (const auto& conv : this->convs) {
                auto output = conv.forward(features);
                relu_inplace(output);
                conv_inputs.push_back(std::move(features));
                features = std::move(output);
            }
            return features;
        }();
        auto logits = this->actor.forward(features);
        auto value = this->critic.forward(features)[0, 0];
        auto hiddeno = this->gru ? features : this->hidden0();
        auto cache = StepCache {
            .gru = std::move(gru_cache),
            .hidden = std::move(features),
            .conv_inputs = std::move(conv_inputs),
        };
        return StepOutput {
            std::move(logits),
            value,
            std::move(hiddeno),
            std::move(cache),
        };
    }
    /// Do backpropagation through time.
    ///
    /// # Panics
    /// If the given things have different length.
    void ActorCritic::backward_seq(
        std::span<const StepCache> caches,
        std::span<const Matrix<float>> grad_logits,
        std::span<const float> grad_values,
        const std::vector<bool>& dones
    ) {
        if (caches.size() != grad_logits.size()
            || caches.size() != grad_values.size()
            || caches.size() != dones.size()) {
            throw std::runtime_error("seq grad length mismatch");
        }

        auto grad_hidden_next = this->hidden0();

        for (std::size_t t = caches.size(); t-- > 0;) {
            // Gradients cannot cross episodes, so we fill.
            if (dones[t]) {
                std::ranges::fill(grad_hidden_next.as_mut_slice(), 0.0);
            }
            auto grad_hidden = this->actor.backward(caches[t].hidden, grad_logits[t]);
            auto grad_value = Matrix<float>::from_iter(1, 1, std::array{grad_values[t]});
            auto grad_critic = this->critic.backward(caches[t].hidden, grad_value);
            add_inplace(grad_hidden, grad_critic);
            if (this->gru) {
                add_inplace(grad_hidden, grad_hidden_next);
                auto [_, grad_previous_hidden] =
                    this->gru->backward_step(caches[t].gru.value(), grad_hidden);
                grad_hidden_next = std::move(grad_previous_hidden);
            } else {
                const auto& inputs = caches[t].conv_inputs;
                if (inputs.size() != this->convs.size()) {
                    throw std::runtime_error("convolution cache length mismatch");
                }
                for (std::size_t i = this->convs.size(); i-- > 0;) {
                    const auto& output = i + 1 == inputs.size() ? caches[t].hidden : inputs[i + 1];
                    for (auto&& [grad, x] : std::views::zip(grad_hidden.as_mut_slice(), output.as_slice())) {
                        if (x <= 0.0f) {
                            grad = 0.0f;
                        }
                    }
                    grad_hidden = this->convs[i].backward(inputs[i], grad_hidden);
                }
            }
        }
    }
    /// Reset all gradients to zero.
    void ActorCritic::zero_grad() {
        if (this->gru) {
            this->gru->zero_grad();
        }
        for (auto& conv : this->convs) {
            conv.zero_grad();
        }
        this->actor.zero_grad();
        this->critic.zero_grad();
    }

    /// Do the Euclidean norm for gradients
    auto ActorCritic::grad_norm() -> float {
        auto sum = 0.0;
        this->fep([&](auto& p) {
            sum += squared_norm(p.grad);
        });
        return std::sqrt(sum);
    }

    /// Clip all gradient norms to a maximum value.
    auto ActorCritic::clip_grad_norm(float max_norm) -> float {
        auto norm = this->grad_norm();
        if (norm > max_norm) {
            auto scale = max_norm / norm;
            this->fep([&](auto& p) {
                for (auto& grad : p.grad.as_mut_slice()) {
                    grad *= scale;
                }
            });
        }
        return norm;
    }
    /// Wrapper for Adam Steps.
    void ActorCritic::adam_step(Adam& adam, float lr) {
        adam.begin_step();
        this->fep([&](auto& p) {
            adam.step(lr, p);
        });
    }
}
