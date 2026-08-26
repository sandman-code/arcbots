#include "omni.hpp"
#include <Eigen/Dense>

ChassisVector Omni::forward(const WheelVector &wheels) const
{
    ChassisVector v(0, 0, 0);
    return v;
}

WheelVector Omni::inverse(const ChassisVector &twist) const
{
    WheelVector v(0, 0, 0);
    return v;
}