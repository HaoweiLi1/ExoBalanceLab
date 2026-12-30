function rate = author_bounded_rate(requested,torque,lower,upper,dt)
% Admissible human torque rate. dt=0 gives the continuous boundary condition;
% dt>0 also prevents a held rate crossing a boundary within one control step.
if nargin < 5, dt = 0; end
rate = requested+zeros(size(torque));
if dt > 0
    rate = min(max(rate,(lower-torque)/dt),(upper-torque)/dt);
else
    rate(torque<=lower) = max(rate(torque<=lower),0);
    rate(torque>=upper) = min(rate(torque>=upper),0);
end
end
