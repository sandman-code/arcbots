#include <concepts>

template <typename T>
concept VectorLike = requires(T v, const T cv, std::size_t i) {
    typename T::value_type;
    { cv.size() } -> std::convertible_to<std::size_t>;
    { cv[i] } -> std::convertible_to<typename T::value_type>;
    { v[i] } -> std::same_as<typename T::value_type &>;
};

struct Pose2
{
    double x;
    double y;
    double theta;
};

struct Twist2
{
    double vx;
    double vy;
    double w;
};

struct Pose3
{
    double x;
    double y;
    double z;
    double cx;
    double cy;
    double cz;
};

struct Twist3
{
    double vx;
    double vy;
    double vz;
    double wx;
    double wy;
    double wz;
};
