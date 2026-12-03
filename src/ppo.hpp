/*
    Copyright (C) 2026 axrien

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
#include <span>
#include <utility>
#include <vector>
#include "matrix.hpp"
#include "adam.hpp"
namespace libsmallml {
    struct ActorCritic;
    struct Adam;
    class Rng;

    //! Proximal Policy Optimization.
    /// A single environment interaction during a rollout.
    struct RolloutStep {
        /// Observation.
        libsmallml::Matrix<float> observation;
        /// Action idx.
        std::size_t action;
        /// Log prob of the action during rollout.
        float old_log_prob;
        /// Reward.
        float reward;
        /// If the episode end after this step.
        bool done;
        /// Estimated value before this action
        float value;
    };

    /// Env interactions collected by policy.
    struct Rollout {
        /// Initial Recurrent Hidden state.
        libsmallml::Matrix<float> initial_hidden;
        /// Env interactions.
        std::vector<RolloutStep> steps;
        /// Value of obs after the final step.
        float last_value;
    };

    /// Configuration for Proximal Policy Optimization
    /// Default config.
    struct PPOConfig {
        /// Discount factor $\gamma$.
        float gamma = 0.99f;
        /// Generalized Advantage Estimation decay factor $\lambda$.
        float gae_lambda = 0.95f;
        /// $\epsilon$ used for PPO Clipping
        float clip_epsilon = 0.2f;
        /// Weight of the value function loss.
        float value_coef = 0.5f;
        /// Weight of the entropy bonus. This decide whether to have exploration or less.
        /// TODO: decay.
        float entropy_coef = 0.01f;
        /// Learning Rate.
        float learning_rate = 3e-4f;
        /// Maximum gradient norm for clipping of Gradients
        float max_grad_norm = 0.5f;
        /// Number of optimization epochs per rollout.
        std::size_t epochs = 4;
    };

    /// Training stats during a PPO update.
    struct PPOStats {
        /// Policy Loss.
        float policy_loss;
        /// Value Loss.
        float value_loss;
        /// Entropy of the action distribution.
        float entropy;
        /// Norm of the model grads.
        float grad_norm;
    };

    /// Output of act().
    struct ActionOutput {
        /// Action idx selected.
        std::size_t action;
        /// Log Prob of the sampled action.
        float log_prob;
        /// Estimated Value.
        float value;
        /// Recurrent Hidden State for next step.
        libsmallml::Matrix<float> hidden;
    };

    /// Sample an action and output the `ActionOutput`, so can action applied.
    ActionOutput act(
        ActorCritic& model,
        const libsmallml::Matrix<float>& observation,
        const libsmallml::Matrix<float>& hidden,
        Rng& rng
    );

    std::pair<std::vector<float>, std::vector<float>> gae(
        const Rollout& rollout,
        float gamma,
        float gae_lambda
    );

    void normalize(std::span<float> values);

    PPOStats update(
        ActorCritic& model,
        libsmallml::Adam& adam,
        const Rollout& rollout,
        const PPOConfig& config
    );
}
