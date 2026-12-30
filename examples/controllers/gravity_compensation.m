function [torque, unit] = gravity_compensation(time_s, angle_rad, velocity_rad_s, reset, observation)
% Profile-specific gravity compensation; one equivalent ankle or [left; right].
stiffness = observation.profile.stiffness_nm;
torque = max(-50, min(50, -stiffness * sin(angle_rad))) / numel(angle_rad);
unit = 'Nm';
end
