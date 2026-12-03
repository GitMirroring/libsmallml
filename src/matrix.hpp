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
//! Matrix Implementation.
//! Note: This is a functional usage based rewrite of the rust code.
#pragma once
#include <cstddef>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libsmallml {
    /// A matrix Template.
    template<class T>
    class Matrix {
    public:
        /// Constructs a matrix.
        template<std::ranges::input_range R>
        static Matrix from_iter(
            std::size_t rows,
            std::size_t cols,
            R&& values
        ) {
            if (cols != 0 &&
                rows > std::numeric_limits<std::size_t>::max() / cols) {
                throw std::length_error("libsmallml::Matrix dimensions overflow");
            }

            if (rows == 0 || cols == 0) {
                throw std::invalid_argument("libsmallml::Matrix dimensions must be !=0");
            }

            const std::size_t count = rows * cols;

            std::vector<T> data;
            data.reserve(count);

            auto it = std::ranges::begin(values);
            auto end = std::ranges::end(values);

            for (std::size_t i = 0; i < count; ++i) {
                if (it == end) {
                    throw std::invalid_argument("Too few matrix elements");
                }

                data.emplace_back(*it);
                ++it;
            }

            return libsmallml::Matrix(rows, cols, std::move(data));
        }

        /// Return rows of a matrix.
        std::size_t rows() const {
            return rows_;
        }

        /// Return columns of a matrix.
        std::size_t cols() const {
            return cols_;
        }

        /// Storage access.
        std::span<const T> as_slice() const {
            return {data_.data(), data_.size()};
        }
        /// Storage access (mutable).
        std::span<T> as_mut_slice() {
            return {data_.data(), data_.size()};
        }

        /// Gives a mutable reference to the element at i j.
        T& operator[](std::size_t row, std::size_t col) {
            if (row >= rows_ || col >= cols_) {
                throw std::out_of_range("libsmallml::Matrix index out of bounds");
            }
            return data_[row * cols_ + col];
        }
        /// Gives a reference to the element at i j.
        const T& operator[](std::size_t row, std::size_t col) const {
            if (row >= rows_ || col >= cols_) {
                throw std::out_of_range("libsmallml::Matrix index out of bounds");
            }
            return data_[row * cols_ + col];
        }

    private:
        /// Rows.
        std::size_t rows_;
        /// Columns.
        std::size_t cols_;
        /// Data storage.
        std::vector<T> data_;

        Matrix(
            std::size_t rows,
            std::size_t cols,
            std::vector<T>&& data
        )
            : rows_(rows),
            cols_(cols),
            data_(std::move(data)) {}
    };
}
