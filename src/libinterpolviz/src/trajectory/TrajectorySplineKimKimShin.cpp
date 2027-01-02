/**
 * This file is part of https://github.com/adrelino/interpolation-methods
 *
 * Copyright (c) 2018 Adrian Haarbach <mail@adrian-haarbach.de>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */
#include "TrajectorySplineKimKimShin.h"
#include "TrajectoryLinear.h"
#include <iostream>

namespace interpol {

TrajectorySplineKimKimShin::TrajectorySplineKimKimShin(Poses3d& posess, bool posesAreWithPhantomPosesFirstAndLast)
    : TrajectorySpline(posess,posesAreWithPhantomPosesFirstAndLast)
{
    name="CuBsp";
    updateCache();
}

void TrajectorySplineKimKimShin::updateCache() {
    const size_t n = basePoses.size();
    cachedOmega.clear();
    cachedDeltaPos.clear();
    if (n < 2) {
        return;
    }
    cachedOmega.reserve(n - 1);
    cachedDeltaPos.reserve(n - 1);
    for (size_t k = 0; k + 1 < n; ++k) {
        cachedOmega.push_back(logq(basePoses[k].orientation.conjugate() * basePoses[k + 1].orientation));
        cachedDeltaPos.push_back(basePoses[k + 1].position - basePoses[k].position);
    }
}

void TrajectorySplineKimKimShin::controlPosesUpdated(bool sampleAgain) {
    Trajectory::controlPosesUpdated(false);
    updateCache();
    if (sampleAgain) {
        regularSampledPoses = sampleRegular();
    }
}

Pose3d TrajectorySplineKimKimShin::getPoseAt(uint64_t time) const{
    int i;
    double u;
    getBasePoseIndexAndSegmentScalar(time,i,u);
    if (i >= 1 && static_cast<size_t>(i + 1) < cachedOmega.size()) {
        Pose3d result;
        result.time = time;
        const Eigen::Matrix<double, 4, 1> B_tilde = b_spline::spline_B<double>(u);
        result.orientation = basePoses[i - 1].orientation
                             * expq(B_tilde[1] * cachedOmega[i - 1])
                             * expq(B_tilde[2] * cachedOmega[i])
                             * expq(B_tilde[3] * cachedOmega[i + 1]);
        result.position = basePoses[i - 1].position * B_tilde[0]
                          + cachedDeltaPos[i - 1] * B_tilde[1]
                          + cachedDeltaPos[i] * B_tilde[2]
                          + cachedDeltaPos[i + 1] * B_tilde[3];
        return result;
    }
    return evaluate(u,basePoses[i-1],basePoses[i],basePoses[i+1],basePoses[i+2],time,deltaT);
}

Poses3d TrajectorySplineKimKimShin::getUniformKnots(Poses3d& posesOriginal, double taus, uint64_t timeOffset){
    uint64_t spacing = taus*1e9;
    TrajectoryLinear linear(posesOriginal);
    Poses3d uniformKnots = linear.sampleRegular(spacing); //still missing phantom knots
    return uniformKnots;
}

} // ns interpol
