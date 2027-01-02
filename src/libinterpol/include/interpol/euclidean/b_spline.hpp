/**
 * This file is part of https://github.com/adrelino/interpolation-methods
 *
 * Copyright (c) 2018 Adrian Haarbach <mail@adrian-haarbach.de>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */
#ifndef INTERPOL_B_SPLINE_HPP
#define INTERPOL_B_SPLINE_HPP

#include <Eigen/Dense>

namespace interpol {

namespace b_spline {

//important: do not use c++11 auto with Eigen expressions: https://eigen.tuxfamily.org/dox/TopicPitfalls.html

/**
 * Basis form
 */
const Eigen::Matrix4d C_basis = (Eigen::Matrix4d() << \
        -1/6.0,  3/6.0, -3/6.0, 1/6.0,
        3/6.0, -6/6.0,  3/6.0, 0/6.0,
        -3/6.0,  0/6.0,  3/6.0, 0/6.0,
        1/6.0,  4/6.0,  1/6.0, 0/6.0).finished();

/**
 * Cumulative form
 */
const Eigen::Matrix4d C_cumul = (Eigen::Matrix4d() << \
        6.0 / 6.0 , 0.0       , 0.0        , 0.0        ,
        5.0 / 6.0 , 3.0 / 6.0 , -3.0 / 6.0 , 1.0 / 6.0  ,
        1.0 / 6.0 , 3.0 / 6.0 , 3.0 / 6.0  , -2.0 / 6.0 ,
        0.0       , 0.0       , 0.0        ,  1.0 / 6.0).finished();

namespace detail {

// Column-major transposed basis matrix and exact dyadic/integer derivative
// matrices so Eigen emits column-wise SIMD packet operations without dead
// zero columns or repeated scalar divisions.
const Eigen::Matrix4d C_basis_T = C_basis.transpose();

// Columns correspond to [u^2, u, 1] for d/du ([u^3, u^2, u, 1] * C_basis)
const Eigen::Matrix<double, 4, 3> C_basis_dot_T = (Eigen::Matrix<double, 4, 3>() <<
        -0.5,  1.0, -0.5,
         1.5, -2.0,  0.0,
        -1.5,  1.0,  0.5,
         0.5,  0.0,  0.0).finished();

// Columns correspond to [u, 1] for d^2/du^2 ([u^3, u^2, u, 1] * C_basis)
const Eigen::Matrix<double, 4, 2> C_basis_dotdot_T = (Eigen::Matrix<double, 4, 2>() <<
        -1.0,  1.0,
         3.0, -2.0,
        -3.0,  1.0,
         1.0,  0.0).finished();

// Columns correspond to [1/dt, u/dt, u^2/dt] for d/dt (C_cumul * [1, u, u^2, u^3]^T)
const Eigen::Matrix<double, 4, 3> C_cumul_dot = (Eigen::Matrix<double, 4, 3>() <<
         0.0,  0.0,  0.0,
         0.5, -1.0,  0.5,
         0.5,  1.0, -1.0,
         0.0,  0.0,  0.5).finished();

// Columns correspond to [1/dt^2, u/dt^2] for d^2/dt^2 (C_cumul * [1, u, u^2, u^3]^T)
const Eigen::Matrix<double, 4, 2> C_cumul_dotdot = (Eigen::Matrix<double, 4, 2>() <<
         0.0,  0.0,
        -1.0,  1.0,
         1.0, -2.0,
         0.0,  1.0).finished();

} // ns detail

template<typename T>
inline Eigen::Matrix<T, 1, 4> spline_B_basis(double u) {
    const double u2 = u * u;
    return (detail::C_basis_T * Eigen::Vector4d(u2 * u, u2, u, 1.0)).transpose().cast<T>();
}

template<typename T>
inline Eigen::Matrix<T, 1, 4> spline_B_basis_dot(double u) {
    return (detail::C_basis_dot_T * Eigen::Vector3d(u * u, u, 1.0)).transpose().cast<T>();
}

template<typename T>
inline Eigen::Matrix<T, 1, 4> spline_B_basis_dotdot(double u) {
    return (detail::C_basis_dotdot_T * Eigen::Vector2d(u, 1.0)).transpose().cast<T>();
}

template<typename T>
inline Eigen::Matrix<T, 4, 1> spline_B(double u) {
    const double u2 = u * u;
    return (C_cumul * Eigen::Vector4d(1.0, u, u2, u2 * u)).cast<T>();
}

template<typename T>
inline Eigen::Matrix<T, 4, 1> spline_B_dot(double u, double dt) {
    const double inv_dt = 1.0 / dt;
    const double u_inv = u * inv_dt;
    return (detail::C_cumul_dot * Eigen::Vector3d(inv_dt, u_inv, u * u_inv)).cast<T>();
}

template<typename T>
inline Eigen::Matrix<T, 4, 1> spline_B_dotdot(double u, double dt) {
    const double inv_dt2 = 1.0 / (dt * dt);
    return (detail::C_cumul_dotdot * Eigen::Vector2d(inv_dt2, u * inv_dt2)).cast<T>();
}

} // ns b_spline

} // ns interpol

#endif //INTERPOL_B_SPLINE_HPP
