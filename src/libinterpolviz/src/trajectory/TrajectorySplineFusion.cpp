/**
 * This file is part of https://github.com/adrelino/interpolation-methods
 *
 * Copyright (c) 2018 Adrian Haarbach <mail@adrian-haarbach.de>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */
#include "TrajectorySplineFusion.h"
#include <iostream>

namespace interpol {

TrajectorySplineFusion::TrajectorySplineFusion(Poses3d& posess, bool posesAreWithPhantomPoses)
    : TrajectorySpline(posess, posesAreWithPhantomPoses)
{
    name = "SpFus";
    updateCache();
}

void TrajectorySplineFusion::updateCache() {
    const size_t n = basePoses.size();
    cachedSE3.clear();
    cachedOmega.clear();
    if (n == 0) {
        return;
    }
    cachedSE3.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        cachedSE3.push_back(basePoses[k].toSophusSE3());
    }
    if (n < 2) {
        return;
    }
    cachedOmega.reserve(n - 1);
    for (size_t k = 0; k + 1 < n; ++k) {
        cachedOmega.push_back((cachedSE3[k].inverse() * cachedSE3[k + 1]).log());
    }
}

void TrajectorySplineFusion::controlPosesUpdated(bool sampleAgain) {
    Trajectory::controlPosesUpdated(false);
    updateCache();
    if (sampleAgain) {
        regularSampledPoses = sampleRegular();
    }
}

Pose3d TrajectorySplineFusion::getPoseAt(uint64_t time) const{
    double u;
    int i;
    getBasePoseIndexAndSegmentScalar(time,i,u);
    if (i >= 1 && static_cast<size_t>(i + 1) < cachedOmega.size()) {
        const Eigen::Matrix<double, 4, 1> B = b_spline::spline_B<double>(u);
        const Sophus::SE3d A0 = Sophus::SE3d::exp(cachedOmega[i - 1] * B[1]);
        const Sophus::SE3d A1 = Sophus::SE3d::exp(cachedOmega[i] * B[2]);
        const Sophus::SE3d A2 = Sophus::SE3d::exp(cachedOmega[i + 1] * B[3]);
        const Sophus::SE3d Tz = cachedSE3[i - 1] * A0 * A1 * A2;
        return Pose3d(time, Tz.translation(), Tz.unit_quaternion());
    }
    return evaluate(u,basePoses[i-1],basePoses[i],basePoses[i+1],basePoses[i+2],time,deltaT);
}

} // ns interpol
