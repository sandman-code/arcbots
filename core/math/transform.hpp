#include <Eigen/Dense>

Eigen::Matrix2d rot2d(double theta);
Eigen::Vector2d body2World(const Eigen::Vector2d &body_vector, double heading);
Eigen::Vector2d worldToBody(const Eigen::Vector2d &body_vector, double heading);
