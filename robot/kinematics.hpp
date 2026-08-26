#pragma once
#include "core/math/types.hpp"

template <VectorLike TaskVector, VectorLike JointVector>

class Kinematics
{
private:
    int dof;

public:
    Kinematics(int dof);
    Kinematics();
    virtual ~Kinematics() = default;
    virtual TaskVector forward(const JointVector &q) const = 0;
    virtual JointVector inverse(const TaskVector &x) const = 0;
};
