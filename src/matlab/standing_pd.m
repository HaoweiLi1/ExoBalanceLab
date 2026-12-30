function [torque_nm, unit] = standing_pd(time_s, state, reset)
%STANDING_PD Fixed-foot OF feedback without assistance.
% state = [q; qdot; applied human torque]; q=theta-pi/2, units rad/rad/s/Nm.
arguments
    time_s (1,1) double {mustBeFinite, mustBeNonnegative}
    state (3,1) double {mustBeFinite}
    reset (1,1) logical = false
end
unit = 'Nm';
m = 60 * (1 - 2*0.0145);
l = 1.59 * 0.575;
kp = m * 9.81 * l;
inertia = m * l^2;
torque_nm = -1.8 * kp * state(1) - 0.8 * sqrt(inertia * kp) * state(2);
end
