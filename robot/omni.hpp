#pragma once
#include "kinematics.hpp"
#include <Eigen/Dense>

using WheelVector = Eigen::Vector3f;
using ChassisVector = Eigen::Vector3f;

class Omni : public Kinematics<ChassisVector, WheelVector>
{
public:
    ChassisVector forward(const WheelVector &wheels) const override;
    WheelVector inverse(const ChassisVector &twist) const override;
};