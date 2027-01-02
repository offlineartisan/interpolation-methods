/**
 * This file is part of https://github.com/adrelino/interpolation-methods
 *
 * Copyright (c) 2018 Adrian Haarbach <mail@adrian-haarbach.de>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */
#include "TrajectorySplineDualQuaternion.h"

namespace interpol {

TrajectorySplineDualQuaternion::TrajectorySplineDualQuaternion(Poses3d& posess, bool posesAreWithPhantomPoses, bool approx)
    : TrajectorySpline(posess, posesAreWithPhantomPoses), approx(approx)
{
    name = approx ? "DLFus" : "ScFus";
    updateCache();
}

void TrajectorySplineDualQuaternion::updateCache() {
    const size_t n = basePoses.size();
    cachedDH.clear();
    cachedOmega.clear();
    if (n == 0) {
        return;
    }
    cachedDH.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        cachedDH.push_back(basePoses[k].toDualQuat());
    }
    if (!approx && n >= 2) {
        cachedOmega.reserve(n - 1);
        for (size_t k = 0; k + 1 < n; ++k) {
            cachedOmega.push_back(logd(cachedDH[k].conjugate() * cachedDH[k + 1]));
        }
    }
}

void TrajectorySplineDualQuaternion::controlPosesUpdated(bool sampleAgain) {
    Trajectory::controlPosesUpdated(false);
    updateCache();
    if (sampleAgain) {
        regularSampledPoses = sampleRegular();
    }
}

Pose3d TrajectorySplineDualQuaternion::getPoseAt(uint64_t time) const{
    double u;
    int i;
    getBasePoseIndexAndSegmentScalar(time,i,u);
    if (approx) {
        if (i >= 1 && static_cast<size_t>(i + 2) < cachedDH.size()) {
            const Eigen::Matrix<double, 4, 1> B = b_spline::spline_B_basis<double>(u);
            const DH1d resultq = (cachedDH[i - 1] * B[0])
                               + (cachedDH[i] * B[1])
                               + (cachedDH[i + 1] * B[2])
                               + (cachedDH[i + 2] * B[3]);
            Pose3d result;
            result.time = time;
            result.fromDualQuat(resultq.normalized());
            return result;
        }
    } else {
        if (i >= 1 && static_cast<size_t>(i + 1) < cachedOmega.size()) {
            const Eigen::Matrix<double, 4, 1> B_tilde = b_spline::spline_B<double>(u);
            const DH1d resultq = cachedDH[i - 1]
                               * expd(cachedOmega[i - 1] * B_tilde[1])
                               * expd(cachedOmega[i] * B_tilde[2])
                               * expd(cachedOmega[i + 1] * B_tilde[3]);
            Pose3d result;
            result.time = time;
            result.fromDualQuat(resultq);
            return result;
        }
    }
    return evaluate(u,basePoses[i-1],basePoses[i],basePoses[i+1],basePoses[i+2],time,deltaT,approx);
}

} // ns interpol
