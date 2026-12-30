function [value,bound,s] = spatial_term(t,y,s)
% Only ENO3/GLF evaluation is accelerated. Coefficients come from the same
% staged DynSys, including its exact treatment of actuator limits on each face.
persistent bounds calls
if isempty(calls)
    calls=0;
    assert(strcmp(func2str(s.hamFunc),'genericHam') && strcmp(func2str(s.partialFunc),'genericPartial'));
    assert(strcmp(func2str(s.derivFunc),'upwindFirstENO3') && strcmp(func2str(s.dissFunc),'artificialDissipationGLF'));
    assert(isequal(s.grid.bdry,repmat({@addGhostExtrapolate},3,1)));
    g=s.grid; dyn=s.dynSys;
    f=dyn.dynamics(0,g.xs,0,[]);
    v=g.vs{2}; torque=g.vs{3};
    xs={0,0,torque};
    % The released optCtrl returns one scalar per bound; only the torque-boundary
    % repair makes the bounds depend on torque. The kernel takes one pair per node.
    low=dyn.optCtrl(0,xs,{0,0,1},'min')+zeros(size(torque));
    high=dyn.optCtrl(0,xs,{0,0,-1},'min')+zeros(size(torque));
    spatial_mex(fullfile(fileparts(which('spatial_mex')),'eno.ptx'),g.dx,v,f{2},low,high);
    base=max(abs(v))/g.dx(1)+max(abs(f{2}),[],'all')/g.dx(2);
    a=max(abs(high)); b=max(abs(low));
    bounds=1./(base+[a b max(a,b)]./g.dx(3));
end
[value,mask]=spatial_mex(y); bound=bounds(mask); calls=calls+1;
if calls==1 || calls==4
    [reference,refBound]=reference_spatial(t,y,s);
    maxErr=max(abs(reference-value));
    fprintf('Full-grid RHS comparison call %d: max error %.17g, CFL difference %.17g\n',calls,maxErr,bound-refBound);
    assert(maxErr<1e-9 && abs(refBound-bound)<1e-12,'Spatial parity failed.');
end
end
