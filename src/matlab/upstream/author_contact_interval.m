function interval = author_contact_interval(state,dt,p)
% Exact one-step contact-feasible torque interval under held-torque mechanics.
% At fixed next angle/speed, the five force/moment inequalities are affine in H.
assert(dt>0);
state=state(:);
scaled=p.dynamics(0,state.*[1;p.vscale;p.tauscale],0,[]);
acceleration=scaled(2)/(p.omega*p.vscale);
speed=state(2)+dt*acceleration/(1+dt*p.bFric/(p.m*p.l^2));
next=[state(1)+dt*speed;speed];
bounds=[max(p.torqueMin,state(3)+dt*p.uMin),min(p.torqueMax,state(3)+dt*p.uMax)];
margin=zeros(5,2);
for k=1:2
    x=[next;bounds(k)];
    dx=p.dynamics(0,x.*[1;p.vscale;p.tauscale],0,[]);
    a=dx(2)/(p.omega*p.vscale);
    q=next(1)-pi/2;
    total=p.m*p.l^2*a-p.m*p.g*p.l*sin(q)+p.bFric*speed;
    fx=p.m*p.l*(cos(q)*a-sin(q)*speed^2);
    fz=(p.m+p.mf)*p.g-p.m*p.l*(sin(q)*a+cos(q)*speed^2);
    moment=-total+p.bFric*speed+p.mf*p.g*p.c-p.b*fx;
    % The matched paper profiles use friction coefficient mu=1.
    margin(:,k)=[fz;moment+p.ank*fz;(p.lf-p.ank)*fz-moment;fz-fx;fz+fx];
end
interval=[0,1];
for k=1:5
    slope=margin(k,2)-margin(k,1);
    if slope>0, interval(1)=max(interval(1),-margin(k,1)/slope);
    elseif slope<0, interval(2)=min(interval(2),-margin(k,1)/slope);
    elseif margin(k,1)<0, interval=[1,0]; end
end
if interval(1)>interval(2)
    error('ExoBalance:ContactInfeasible','[ExoBalance:ContactInfeasible] No contact-feasible next torque.');
end
admissible=bounds(1)+interval*(bounds(2)-bounds(1));
% Preserve untouched actuator endpoints exactly (avoid subtract/add roundoff).
if interval(1)==0, admissible(1)=bounds(1); end
if interval(2)==1, admissible(2)=bounds(2); end
% Tighten contact-created endpoints against floating-point cancellation in the
% independent plants. The physical limits are never relaxed.
pad=min(sqrt(eps)*max(1,max(abs(bounds))),diff(admissible)/2);
if interval(1)>0, admissible(1)=admissible(1)+pad; end
if interval(2)<1, admissible(2)=admissible(2)-pad; end
interval=admissible;
end
