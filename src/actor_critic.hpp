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

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <vector>
#include "adam.hpp"
#include "conv2d.hpp"
#include "gru.hpp"
#include "linear.hpp"
#include "matrix.hpp"
#include "rng.hpp"
//! Actor Critic.
namespace libsmallml {
    /// Cache for a Actor Critic Network step, because BPTT is needed.
    struct StepCache {
        /// GRU's Cache.
        std::optional<GruCache> gru;
        /// Updated GRU hidden state.
        Matrix<float> hidden;
        std::vector<Matrix<float>> conv_inputs;
    };

    /// Results for a actor-critic output.
    struct StepOutput {
        /// Unnormed action probs by the actor.
        Matrix<float> logits;
        /// Estimated expected discounted reward of the current state by the critic.
        float value;
        /// Updated GRU hidden state.
        Matrix<float> hidden;
        /// Cache for a Actor Critic Network step
        StepCache cache;
    };

    /// Actor Critic Network.
    struct ActorCritic {
        /// Gated Recurrent Unit.
        std::optional<Gru> gru;
        std::vector<Conv2d> convs;
        /// Actor.
        Linear actor;
        /// Critic.
        Linear critic;

        ActorCritic(
            std::size_t d_input,
            std::size_t d_hidden,
            std::size_t actions,
            std::uint64_t seed
        );

        ActorCritic(
            std::vector<Conv2d> convs,
            std::size_t actions,
            std::uint64_t seed
        );

        Matrix<float> hidden0() const;

        StepOutput forward_step(
            const Matrix<float>& input,
            const Matrix<float>& hidden
        ) const;

        void backward_seq(
            std::span<const StepCache> caches,
            std::span<const Matrix<float>> grad_logits,
            std::span<const float> grad_values,
            const std::vector<bool>& dones
        );

        void zero_grad();

        float grad_norm();

        float clip_grad_norm(float max_norm);

        void adam_step(Adam& adam, float lr);

    private:
        ActorCritic(
            std::size_t d_input,
            std::size_t d_hidden,
            std::size_t actions,
            Rng rng
        );

        ActorCritic(
            std::vector<Conv2d> convs,
            std::size_t actions,
            Rng rng
        );

        /// Mutable to each trainable parameter (here is meant by the network, not rust fn)
        template<class F>
        void fep(F&& f) {
            // for each `&mut Parameter`, ...
            if (this->gru) {
                f(this->gru->update_gate.input_transform.weight);
                if (this->gru->update_gate.input_transform.bias) {
                    auto& p = *this->gru->update_gate.input_transform.bias;
                    f(p);
                }
                f(this->gru->update_gate.hidden_transform.weight);
                if (this->gru->update_gate.hidden_transform.bias) {
                    auto& p = *this->gru->update_gate.hidden_transform.bias;
                    f(p);
                }
                f(this->gru->reset_gate.input_transform.weight);
                if (this->gru->reset_gate.input_transform.bias) {
                    auto& p = *this->gru->reset_gate.input_transform.bias;
                    f(p);
                }
                f(this->gru->reset_gate.hidden_transform.weight);
                if (this->gru->reset_gate.hidden_transform.bias) {
                    auto& p = *this->gru->reset_gate.hidden_transform.bias;
                    f(p);
                }
                f(this->gru->new_gate.input_transform.weight);
                if (this->gru->new_gate.input_transform.bias) {
                    auto& p = *this->gru->new_gate.input_transform.bias;
                    f(p);
                }
                f(this->gru->new_gate.hidden_transform.weight);
                if (this->gru->new_gate.hidden_transform.bias) {
                    auto& p = *this->gru->new_gate.hidden_transform.bias;
                    f(p);
                }
            }
            for (auto& conv : this->convs) {
                f(conv.weight);
                if (conv.bias) {
                    f(*conv.bias);
                }
            }
            f(this->actor.weight);
            if (this->actor.bias) {
                auto& p = *this->actor.bias;
                f(p);
            }
            f(this->critic.weight);
            if (this->critic.bias) {
                auto& p = *this->critic.bias;
                f(p);
            }
        }
    };
}
