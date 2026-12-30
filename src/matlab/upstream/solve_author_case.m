function summary = solve_author_case(author_root, dependency_root, output_dir, options)
% Run a configured author entry; stream double-precision value slices to disk.
arguments
    author_root (1,1) string
    dependency_root (1,1) string
    output_dir (1,1) string
    options.profile (1,1) string = "OF"
    options.exo (1,1) string {mustBeMember(options.exo,["none","gc"])} = "none"
    options.direction (1,1) string {mustBeMember(options.direction,["forward","backward"])} = "forward"
    options.resolution (:,1) double = []
    options.duration_s (1,1) double = 1.4
    options.output_step_s (1,1) double = 0.01
    options.lower_velocity_padding (1,1) double {mustBeInteger,mustBeNonnegative} = 0
    options.lower_angle_padding (1,1) double {mustBeInteger,mustBeNonnegative} = 0
    options.velocity_grid_shift (1,1) double = 0
end
assert(~isfolder(output_dir),'Use a new output directory.');
mkdir(output_dir);
staged = fullfile(output_dir,'source');
mkdir(staged);
addpath(genpath(fullfile(dependency_root,'helperOC')));
addpath(genpath(fullfile(dependency_root,'ToolboxLS','ToolboxLS','Kernel')));
addpath(fullfile(author_root,'Dynamics','DynUtils'));
addpath(fullfile(author_root,'Models','ModelUtils'));
gc = options.exo == "gc";
stage_author_dynamics(author_root,staged,struct('torque_boundary',true, ...
    'gc_sign',gc,'gc_exact',gc,'grf_sign',gc,'contact_damping',true));
addpath(staged);
model_file = fullfile(author_root,'Models',options.profile+"_model.mat");
if options.exo == "none"
    entry = 'computeNominalBRS.m';
    label = 'noExo';
else
    entry = 'computeAnkleExoBRS.m';
    label = 'gcExo';
end
target_file = fullfile(author_root,'TargetSets','computedSets', ...
    "Params_"+options.profile+"_"+label+"_100_pctMT_100_pctRTD.mat");
copyfile(model_file,fullfile(output_dir,'source_model.mat'));
copyfile(target_file,fullfile(output_dir,'published_target.mat'));
loaded = load(target_file,'problemParams');
problemParams = loaded.problemParams;
% The published YF/GC full-strength file misspells this field (value remains 1).
if options.profile == "YF" && options.exo == "gc"
    assert(~isfield(problemParams,'alphaRTD') && problemParams.alphRTD == 1);
    problemParams.alphaRTD = problemParams.alphRTD;
    problemParams = rmfield(problemParams,'alphRTD');
end
target_note = "Unchanged published nominal target.";
if options.exo == "gc"
    % Published GC MAT files omit the centers. Recover them from the author's
    % generateExoTargetSets.m formulas, retaining every stored width/bound.
    md = load(model_file,'model');
    p = LiftedInvPendExo([pi/2;0;0],md.model,problemParams);
    theta = problemParams.thetaUb-0.03;
    problemParams.targetSets.ankleEq = [pi/2;0;0];
    problemParams.targetSets.toeEq = [theta;0;p.m*p.g*p.l*cos(theta)+p.motorLim];
    problemParams.targetSets.torqueAnkRange = 1;
    target_note = "GC centers reconstructed from the source generator. Effective target retains " + ...
        "the original entry's 1 Nm ankle half-width and 0.01 rad/s speed half-widths.";
end
problemParams.targetSets.thetaDotAnkRange = 0.01;
problemParams.targetSets.thetaDotToeRange = 0.01;
target_file = fullfile(output_dir,'source_target.mat');
save(target_file,'problemParams');
source = fileread(fullfile(author_root,entry));
source = regex_required(source,'(?m)^function[^\r\n]*', ...
    'function [g,data,tau2,dPend,TS] = author_case_entry(policy_path,started)');
source = regex_required(source,"(?m)^model = '[^']*'", "model = '"+model_file+"';");
source = regex_required(source,"(?m)^problemParams = '[^']*'", "problemParams = '"+target_file+"';");
source = replace_required(source,'-0.01*dPend.vscale; -','-TS.thetaDotAnkRange*dPend.vscale; -');
if options.exo == "none"
    source = replace_required(source,'0.01*dPend.vscale; TS.torqueAnkRange','TS.thetaDotAnkRange*dPend.vscale; TS.torqueAnkRange');
else
    source = replace_required(source,'-1*dPend.tauscale','-TS.torqueAnkRange*dPend.tauscale');
    source = replace_required(source,'0.01*dPend.vscale; 1*dPend.tauscale','TS.thetaDotAnkRange*dPend.vscale; TS.torqueAnkRange*dPend.tauscale');
end
source = replace_required(source,'-0.01*dPend.vscale; (TS.toeEq','-TS.thetaDotToeRange*dPend.vscale; (TS.toeEq');
source = replace_required(source,'0.01*dPend.vscale; (TS.toeEq','TS.thetaDotToeRange*dPend.vscale; (TS.toeEq');
if ~isempty(options.resolution)
    assert(numel(options.resolution)==3 && all(options.resolution>=3));
    source = regex_required(source,'(?m)^N = [^\r\n]*',sprintf('N = [%d;%d;%d];',options.resolution));
end
if options.direction == "forward"
    source = regex_required(source,'(?m)^grid_min = [^\r\n]*', ...
        'grid_min = [0.65;-0.02*dPend.vscale;dPend.torqueMin*dPend.tauscale];');
    source = regex_required(source,'(?m)^grid_max = [^\r\n]*', ...
        'grid_max = [1.8;2.85*dPend.vscale;dPend.torqueMax*dPend.tauscale];');
end
if options.lower_velocity_padding > 0 || options.lower_angle_padding > 0 || options.velocity_grid_shift ~= 0
    % Diagnostic domain extension: preserve every original node and spacing.
    padding = sprintf(['grid_min(2) = grid_min(2)+%.17g*dPend.vscale;\n' ...
        'grid_max(2) = grid_max(2)+%.17g*dPend.vscale;\n' ...
        'padding = [%d;%d;0];\n' ...
        'grid_min = grid_min-padding.*(grid_max-grid_min)./(N-1);\n' ...
        'N = N+padding;\n'],options.velocity_grid_shift,options.velocity_grid_shift, ...
        options.lower_angle_padding,options.lower_velocity_padding);
    source = replace_required(source,'g = createGrid(grid_min, grid_max, N);', ...
        [padding 'g = createGrid(grid_min, grid_max, N);']);
end
source = replace_required(source,'tMax = 1.4/dPend.omega;',sprintf('tMax = %.17g/dPend.omega;',options.duration_s));
source = replace_required(source,'dt = 0.7/dPend.omega;',sprintf('dt = %.17g/dPend.omega;',options.output_step_s));
source = regex_required(source,'(?m)^HJIextraArgs.visualize\.[^\r\n]*\r?\n','',8);
stream_setup = sprintf([ ...
    'HJIextraArgs.quiet = 1;\nHJIextraArgs.keepLast = true;\n' ...
    'author_policy_stream_init(policy_path,g,tau,dPend,data0,TS);\n' ...
    'HJIextraArgs.SDModFunc = @author_policy_stream;\n' ...
    'HJIextraArgs.SDModParams = struct(''path'',policy_path,''started'',started);']);
source = replace_required(source,'HJIextraArgs.quiet = 1;',stream_setup);
file = fopen(fullfile(staged,'author_case_entry.m'),'w');
fprintf(file,'%s',source);
fclose(file);
copyfile(fullfile(fileparts(mfilename('fullpath')),'private'),fullfile(staged,'private'));
for name = ["solve_author_case.m","author_bounded_rate.m","generateLiftedInvPendFrictionConstraint.m", ...
        "author_policy_stream.m","author_policy_stream_init.m"]
    copyfile(fullfile(fileparts(mfilename('fullpath')),name),fullfile(staged,name));
end
started = tic;
policy_path = fullfile(output_dir,'policy.mat');
% The optional CUDA operator caches the current grid and dynamics.
clear termLaxFriedrichs spatial_mex
[grid,value,tau,pendulum,target] = author_case_entry(policy_path,started);
author_policy_stream(struct(),numel(tau)+1,tau,value,[],struct('path',policy_path,'started',started));
summary.wall_s = toc(started);
summary.profile = options.profile;
summary.exo = options.exo;
summary.direction = options.direction;
summary.resolution = grid.N;
summary.lower_velocity_padding = options.lower_velocity_padding;
summary.lower_angle_padding = options.lower_angle_padding;
summary.velocity_grid_shift = options.velocity_grid_shift;
summary.duration_s = tau(end)*pendulum.omega;
summary.output_step_s = options.output_step_s;
summary.target = target;
summary.target_note = target_note;
summary.backend = "author "+entry+" / MATLAB helperOC";
summary.method = 'none';
summary.matlab_release = version('-release');
summary.time_slices = numel(tau);
summary.final_inside_nodes = nnz(value<=0);
summary.value_min = min(value,[],'all');
summary.value_max = max(value,[],'all');
summary.source_assistance = problemParams.exoParams;
assistance = "No assistance. ";
if options.exo == "gc"
    assistance = "Exact saturated GC (Eq.15) with corrected GC/GRF signs. ";
end
summary.assistance_note = assistance + "Contact bounds include source damping. Effective source-entry targets are shared by solve/export/replay. " + ...
    "Torque-face controls exclude outward rates; sampled feedback respects the same torque bounds.";
theta_rad = grid.vs{1};
velocity_rad_s = grid.vs{2}/pendulum.vscale;
projected_value = min(value,[],3);
save(fullfile(output_dir,'projection.mat'),'theta_rad','velocity_rad_s','projected_value','-v7');
file = fopen(fullfile(output_dir,'summary.json'),'w');
fprintf(file,'%s\n',jsonencode(summary,PrettyPrint=true));
fclose(file);
end
