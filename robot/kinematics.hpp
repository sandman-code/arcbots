#pragma once
#include "core/math/types.hpp"

template <typename T>


class Kinematics
{
private:
    int dimension;

public:
    Kinematics(/* args */);
    Kinematics();
    virtual T forward();
    virtual T inverse();
};
