function stage_author_dynamics(author_root,staged,options)
% Edit only the local copy of the dynamics and contact constraints.
copyfile(fullfile(author_root,'Dynamics','LiftedInvPendExo'),fullfile(staged,'@LiftedInvPendExo'));
copyfile(fullfile(author_root,'Dynamics','Constraints','*.m'),staged);
% At a torque limit, only inward rates are admissible.
if options.torque_boundary
    path = fullfile(staged,'@LiftedInvPendExo','optCtrl.m');
    code = fileread(path);
    code = regex_required(code,'end\s*$',sprintf([ ...
        'if ~isempty(xs)\n' ...
        'if iscell(xs), torque = xs{3}; else, torque = xs(3); end\n' ...
        'scale = 1; if obj.scaling, scale = obj.tauscale; end\n' ...
        'uOpt = author_bounded_rate(uOpt,torque,obj.torqueMin*scale,obj.torqueMax*scale);\n' ...
        'end\nend\n']));
    write_text(path,code);
end
% The source helper returns -cos(theta) before saturation.
if options.gc_sign
    path = fullfile(staged,'@LiftedInvPendExo','dynamics.m');
    write_text(path,replace_required(fileread(path),'+ obj.muGrav*m*g*l*saturatedCosVal', ...
        '- obj.muGrav*m*g*l*saturatedCosVal',2));
end
if options.gc_exact
    write_text(fullfile(staged,'saturatedCosVal.m'),sprintf([ ...
        'function value = saturatedCosVal(theta,m,l,motorLim,~)\n' ...
        'bound = motorLim/(m*9.8*l);\nvalue = -min(max(cos(theta),-bound),bound);\nend\n']));
end
if options.grf_sign
    path = fullfile(staged,'generateLiftedInvPendExoGRFConstraint.m');
    code = replace_required(fileread(path),'c_grf_ub_nom(x1,x2,x3) - exo_controller(x1,x2)', ...
        'c_grf_ub_nom(x1,x2,x3) + exo_controller(x1,x2)');
    write_text(path,replace_required(code,'c_grf_lb_nom(x1,x2,x3) + exo_controller(x1,x2)', ...
        'c_grf_lb_nom(x1,x2,x3) - exo_controller(x1,x2)'));
end
% Contact depends on net torque after joint damping.
if options.contact_damping
    for name = ["generateLiftedInvPendExoCoPConstraint.m","generateLiftedInvPendExoGRFConstraint.m"]
        path = fullfile(staged,name);
        code = fileread(path);
        if contains(name,'GRF')
            code = replace_required(code,'c_grf_ub_nom =',sprintf('damping = obj.bFric*tauscale/vscale;\nc_grf_ub_nom ='));
            code = replace_required(code,'x3 - (','(x3-damping*x2) - (');
            code = replace_required(code,'-x3 + (','-(x3-damping*x2) + (');
        else
            code = replace_required(code,'%% Looped version',sprintf('damping = obj.bFric*tauscale/vscale;\n%%%% Looped version'));
            code = replace_required(code,'-x3 + c_ub','-(x3-damping*x2) + c_ub',2);
            code = replace_required(code,'x3 - c_lb','(x3-damping*x2) - c_lb',2);
        end
        write_text(path,code);
    end
end
end

function write_text(path,value)
file = fopen(path,'w');
fprintf(file,'%s\n',value);
fclose(file);
end
