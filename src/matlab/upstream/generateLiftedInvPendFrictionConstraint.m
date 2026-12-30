function margin = generateLiftedInvPendFrictionConstraint(vs, shape, pendulum, mu)
% Missing author dependency: Coulomb foot friction, positive inside.
% Use the author's dynamics and physical ground reactions. The returned
% dimensionless force margin has the same sign as mu*Fz-abs(Fx).
[theta, velocity, torque] = ndgrid(vs{:});
dx = pendulum.dynamics(0,{theta,velocity,torque},0,[]);
if pendulum.scaling
    velocity = velocity/pendulum.vscale;
    acceleration = dx{2}/(pendulum.omega*pendulum.vscale);
else
    acceleration = dx{2};
end
q = theta-pi/2;
fx = pendulum.m*pendulum.l*(cos(q).*acceleration-sin(q).*velocity.^2);
fz = (pendulum.m+pendulum.mf)*pendulum.g ...
    -pendulum.m*pendulum.l*(sin(q).*acceleration+cos(q).*velocity.^2);
margin = reshape((mu*fz-abs(fx))/(pendulum.m*pendulum.g),shape(:)');
end
