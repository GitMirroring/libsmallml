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
#pragma once

#include <cstddef>
#include "param.hpp"
namespace libsmallml {
    /// Adam Optimizer.
    struct Adam {
        /// First $\beta$, which is $\beta_1$
        float beta_1;
        /// Second $\beta$, which is $\beta_2$
        float beta_2;
        /// Good default settings for the tested machine learning problems are $\alpha = 0.001$,
        /// $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$.
        float epsilon;
    private:
        /// Inner step tracker.
        std::size_t t;
        double second_unbias_sqrt;
        double combined_factor;
    public:
        // Since we now have general purpose, not only for PPO,
        // Using the default conf by the paper might be actually a good choice.
        Adam() : Adam(0.9f, 0.999f, 1e-8f) {}

        Adam(float beta_1, float beta_2, float epsilon);

        void begin_step();
        void step(float lr, Parameter& parameter) const;
    };
}
