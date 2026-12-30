function [torque, unit] = viscous(time_s, angle_rad, velocity_rad_s, reset)
% Damp each observed channel independently with 8 Nm s/rad.
torque = -8.0 * velocity_rad_s;
unit = 'Nm';
end
