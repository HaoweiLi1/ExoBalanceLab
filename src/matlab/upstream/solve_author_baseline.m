function summary = solve_author_baseline(author_root, dependency_root, output_dir, frozen_solve, options)
% Run the released entry with operational repairs and explicit one-factor changes.
% The target stays frozen unless an explicit diagnostic ankle-angle override is supplied.
arguments
    author_root (1,1) string
    dependency_root (1,1) string
    output_dir (1,1) string
    frozen_solve (1,1) string
    options.resolution (:,1) double = []
    options.output_step_s (1,1) double = 0.7
    options.forward_buffer_rad_s (:,1) double = []
    options.duration_s (:,1) double = []
    options.lower_velocity_padding (1,1) double = 0
    options.torque_boundary (1,1) logical = false
    options.gc_sign (1,1) logical = false
    options.gc_exact (1,1) logical = false
    options.grf_sign (1,1) logical = false
    options.contact_damping (1,1) logical = false
    options.theta_ankle_half_width (:,1) double = []
    options.torque_ankle_half_width (:,1) double = []
    options.target_method (1,1) string {mustBeMember(options.target_method,["none","minVWithV0"])} = "none"
end
assert(~isfolder(output_dir),'Use a new output directory.');
mkdir(output_dir);
staged = fullfile(output_dir,'source');
mkdir(staged);
original = jsondecode(fileread(fullfile(frozen_solve,'summary.json')));
addpath(genpath(fullfile(dependency_root,'helperOC')));
addpath(genpath(fullfile(dependency_root,'ToolboxLS','ToolboxLS','Kernel')));
addpath(fullfile(author_root,'Models','ModelUtils'));
copyfile(fullfile(author_root,'Dynamics','DynUtils','*.m'),staged);
for name = ["source_model.mat","source_target.mat"]
    copyfile(fullfile(frozen_solve,name),fullfile(output_dir,name));
end
% These frozen files contain the same selected source model, strength and target.
% GC absent centers and YF's alphaRTD typo were repaired before freezing them.
loaded = load(fullfile(output_dir,'source_target.mat'),'problemParams');
assert(isequaln(loaded.problemParams.targetSets,original.target));
if strcmp(original.exo,'pd')
    % The assisted entry overrides these generator widths in its rectangles.
    % Store the effective widths with the policy for feedback and replay.
    problemParams = loaded.problemParams;
    assert(problemParams.exoParams.muGrav == 0 && problemParams.exoParams.Kp > 0);
    problemParams.targetSets.torqueAnkRange = 1;
    problemParams.targetSets.thetaDotAnkRange = 0.01;
    problemParams.targetSets.thetaDotToeRange = 0.01;
    save(fullfile(output_dir,'source_target.mat'),'problemParams');
    original.target = problemParams.targetSets;
    original.source_assistance = problemParams.exoParams;
    original.target_note = "Released assisted-entry widths; original PD generator file in frozen_solve.";
end
if isempty(options.torque_ankle_half_width)
    options = rmfield(options,'torque_ankle_half_width');
end
if isempty(options.theta_ankle_half_width)
    options = rmfield(options,'theta_ankle_half_width');
end
if strcmp(original.exo,'gc') && isfield(options,'theta_ankle_half_width')
    width = options.theta_ankle_half_width;
    assert(isscalar(width) && isfinite(width) && width > 0 && ~isfield(options,'torque_ankle_half_width'));
    assert(width < original.target.thetaAnkRange,'This diagnostic only narrows the ankle angle.');
    problemParams = loaded.problemParams;
    problemParams.targetSets.thetaAnkRange = width;
    save(fullfile(output_dir,'source_target.mat'),'problemParams');
    original.target = problemParams.targetSets;
    original.target_note = "Diagnostic: only ankle angle half-width changed; original source target retained in frozen_solve.";
elseif isfield(options,'theta_ankle_half_width') || isfield(options,'torque_ankle_half_width')
    % Target-set diagnostic of the unassisted entry, whose ankle box reads both half-widths
    % from targetSets (the GC entry fixes its torque half-width at 1 Nm in code).
    assert(strcmp(original.exo,'none'));
    problemParams = loaded.problemParams;
    changed = strings(0);
    if isfield(options,'theta_ankle_half_width')
        width = options.theta_ankle_half_width;
        assert(isscalar(width) && isfinite(width) && width > 0);
        problemParams.targetSets.thetaAnkRange = width;
        changed(end+1) = "ankle angle";
    end
    if isfield(options,'torque_ankle_half_width')
        width = options.torque_ankle_half_width;
        assert(isscalar(width) && isfinite(width) && width > 0);
        problemParams.targetSets.torqueAnkRange = width;
        changed(end+1) = "ankle torque";
    end
    save(fullfile(output_dir,'source_target.mat'),'problemParams');
    original.target = problemParams.targetSets;
    original.target_note = "Diagnostic: only the " + join(changed," and ") + ...
        " half-width changed; original source target retained in frozen_solve.";
end
stage_author_dynamics(author_root,staged,options);
entry = 'computeNominalBRS.m';
assert(ismember(string(original.exo),["none","gc","pd"]),'Unknown source device.');
assisted = ~strcmp(original.exo,'none');
if assisted, entry = 'computeAnkleExoBRS.m'; end
code = fileread(fullfile(author_root,entry));
method = options.target_method;
if method == "none"
    options = rmfield(options,'target_method');
else
    call = "HJIPDE_solve(data0, tau, schemeData, 'none', HJIextraArgs)";
    code = replace_required(code,call,replace(call,"'none'","'minVWithV0'"));
    code = char(code);
end
code = regex_required(code,'(?m)^function[^\r\n]*', ...
    'function [g,data,tau2,dPend,TS] = author_baseline_entry(policy_path,started)');
code = regex_required(code,"(?m)^model = '[^']*'", "model = '"+fullfile(output_dir,'source_model.mat')+"';");
code = regex_required(code,"(?m)^problemParams = '[^']*'", "problemParams = '"+fullfile(output_dir,'source_target.mat')+"';");
if strcmp(original.direction,'forward')
    code = regex_required(code,'(?m)^grid_min = [^\r\n]*', ...
        'grid_min = [0.65;-0.02*dPend.vscale;dPend.torqueMin*dPend.tauscale];');
    code = regex_required(code,'(?m)^grid_max = [^\r\n]*', ...
        'grid_max = [1.8;2.85*dPend.vscale;dPend.torqueMax*dPend.tauscale];');
end
if isempty(options.forward_buffer_rad_s)
    options = rmfield(options,'forward_buffer_rad_s');
else
    buffer = options.forward_buffer_rad_s;
    assert(strcmp(original.direction,'forward') && isscalar(buffer) && isfinite(buffer) && buffer >= 0);
    assert(options.lower_velocity_padding == 0,'Specify the velocity boundary directly or in grid nodes.');
    code = replace_required(code,'grid_min = [0.65;-0.02*dPend.vscale;', ...
        sprintf('grid_min = [0.65;-%.17g*dPend.vscale;',buffer));
end
if isempty(options.duration_s)
    options = rmfield(options,'duration_s');
else
    duration = options.duration_s;
    assert(isscalar(duration) && isfinite(duration) && duration > 0 && options.output_step_s > 0);
    intervals = round(duration/options.output_step_s);
    assert(intervals > 0 && abs(intervals*options.output_step_s - duration) < 1e-12);
    code = replace_required(code,'tMax = 1.4/dPend.omega;',sprintf('tMax = %.17g/dPend.omega;',duration));
    code = replace_required(code,'tau = t0:dt:tMax;',sprintf('tau = linspace(t0,tMax,%d);',intervals+1));
    original.duration_s = duration;
    original.time_slices = intervals+1;
end
if ~isempty(options.resolution)
    code = regex_required(code,'(?m)^N = [^\r\n]*',sprintf('N = [%d;%d;%d];',options.resolution));
end
if options.lower_velocity_padding > 0
    padding = sprintf(['padding = [0;%d;0];\n' ...
        'grid_min = grid_min-padding.*(grid_max-grid_min)./(N-1);\nN = N+padding;\n'], ...
        options.lower_velocity_padding);
    code = replace_required(code,'g = createGrid(grid_min, grid_max, N);', ...
        [padding 'g = createGrid(grid_min, grid_max, N);']);
end
code = replace_required(code,'dt = 0.7/dPend.omega;',sprintf('dt = %.17g/dPend.omega;',options.output_step_s));
code = regex_required(code,'(?m)^HJIextraArgs.visualize\.[^\r\n]*\r?\n','',8);
stream_setup = sprintf(['HJIextraArgs.quiet = 1;\nHJIextraArgs.keepLast = true;\n' ...
    'author_policy_stream_init(policy_path,g,tau,dPend,data0,TS);\n' ...
    'HJIextraArgs.SDModFunc = @author_policy_stream;\n' ...
    'HJIextraArgs.SDModParams = struct(''path'',policy_path,''started'',started);']);
code = replace_required(code,'HJIextraArgs.quiet = 1;',stream_setup);
write_text(fullfile(staged,'author_baseline_entry.m'),code);
copyfile(fullfile(fileparts(mfilename('fullpath')),'private'),fullfile(staged,'private'));
for name = ["solve_author_baseline.m","author_bounded_rate.m", ...
        "generateLiftedInvPendFrictionConstraint.m","author_policy_stream.m"]
    copyfile(fullfile(fileparts(mfilename('fullpath')),name),fullfile(staged,name));
end
stream = fileread(fullfile(fileparts(mfilename('fullpath')),'author_policy_stream_init.m'));
stream = replace_required(stream,"contract.assistance_law = 'paper-gc-exact-v2';", ...
    "contract.assistance_law = 'author-baseline-diagnostic';");
stream = replace_required(stream,"contract.torque_boundary = 'admissible-rate-v1';", ...
    "contract.torque_boundary = 'author-original';");
if options.torque_boundary
    stream = replace_required(stream,"contract.torque_boundary = 'author-original';", ...
        "contract.torque_boundary = 'admissible-rate-v1';");
end
write_text(fullfile(staged,'author_policy_stream_init.m'),stream);
addpath(staged);
summary = original;
summary.method = method;
summary.baseline_options = options;
summary.frozen_solve = frozen_solve;
summary.backend = "Released author entry / only recorded baseline changes";
summary.output_step_s = options.output_step_s;
summary.resolution = options.resolution;
if isempty(summary.resolution)
    summary.resolution = [225;225;275];
    if assisted, summary.resolution = [225;225;225]; end
end
summary.resolution(2) = summary.resolution(2)+options.lower_velocity_padding;
summary.lower_velocity_padding = options.lower_velocity_padding;
summary.lower_angle_padding = 0;
summary.velocity_grid_shift = 0;
summary.assistance_note = "See baseline_options; no implicit corrected GC or torque boundary.";
summary.state = "running";
write_text(fullfile(output_dir,'baseline_config.json'),jsonencode(summary,PrettyPrint=true));
started = tic;
policy_path = fullfile(output_dir,'policy.mat');
% The optional CUDA operator caches the current grid and dynamics.
clear termLaxFriedrichs spatial_mex
[grid,value,tau,pendulum,target] = author_baseline_entry(policy_path,started);
author_policy_stream(struct(),numel(tau)+1,tau,value,[],struct('path',policy_path,'started',started));
summary.state = "completed";
summary.wall_s = toc(started);
summary.resolution = grid.N;
summary.lower_velocity_padding = options.lower_velocity_padding;
summary.lower_angle_padding = 0;
summary.velocity_grid_shift = 0;
summary.duration_s = tau(end)*pendulum.omega;
summary.time_slices = numel(tau);
summary.target = target;
summary.final_inside_nodes = nnz(value<=0);
summary.value_min = min(value,[],'all');
summary.value_max = max(value,[],'all');
write_text(fullfile(output_dir,'summary.json'),jsonencode(summary,PrettyPrint=true));
end

function write_text(path,value)
file = fopen(path,'w');
fprintf(file,'%s\n',value);
fclose(file);
end
